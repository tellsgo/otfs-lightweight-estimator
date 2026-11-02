"""P2: cheaper LMMSE anchors.  The joint anchor maps all 16 windows (960 values) to the full grid of all
16 links (131072 values), 126 M complex weights per SNR.  Structured alternatives:

  pair    : one shared map per Tx-Rx link, window (60) -> grid of that link (8192); statistics pooled over links
  rx      : per transmit antenna, the 4 receive windows (240) -> the 4 receive grids (32768); pooled over Tx
  tx      : per receive antenna, the 4 transmit windows (240) -> the 4 link grids (32768); pooled over Rx
  tx_top<q>: tx with only the q fraction of output bins (largest mean power) kept
  top<q>  : joint map, only the q fraction of output bins with the largest mean channel power is kept,
            the remaining bins are set to zero

  python p2_anchor_struct.py --out RES.json --nets name=ckpt,... --snrs 10,20
"""
import os
import argparse
import json
import math
import zlib

import torch

from otfs5.anchor import AnchorBank
from otfs5.baselines import window_vectors
from otfs5.diffusion import regress
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db

PATHS = '__OTFS_ROOT__/paths'


def solve(Ryy, Rhy, ridge=1e-6):
    Ryy = Ryy + ridge * torch.trace(Ryy).real / Ryy.shape[0] * torch.eye(Ryy.shape[0], device=Ryy.device, dtype=Ryy.dtype)
    return torch.linalg.solve(Ryy.T, Rhy.to(torch.complex128).T).T.to(torch.complex64)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--nets', default='')
    p.add_argument('--snrs', default='10,20')
    p.add_argument('--tops', default='0.01,0.02,0.05,0.1,0.25')
    p.add_argument('--n', type=int, default=512)
    p.add_argument('--n_stat', type=int, default=16384)
    p.add_argument('--splits', default='test,unseen')
    a = p.parse_args()
    dev = os.environ.get('OTFS_DEV', 'cuda')
    link = Link(layout=get_layout('std'))
    anc = AnchorBank(link, 'std')
    nets = {k: load_net(v) for k, v in (s.split('=') for s in a.nets.split(',') if s)}
    tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=dev), link)
    scens = {sp: Scenario(PathBank(PATHS, TRAIN_CITIES if sp == 'test' else UNSEEN_CITIES,
                                   'test' if sp == 'test' else 'all', device=dev), link) for sp in a.splits.split(',')}
    tops = [float(q) for q in a.tops.split(',')]
    res = dict(results={})
    for snr in [float(s) for s in a.snrs.split(',')]:
        g = torch.Generator(device=dev); g.manual_seed(7)
        Rp = [0, 0]; Rr = [0, 0]; Rt = [0, 0]; P = 0; n = 0
        for _ in range(a.n_stat // 64):
            d = tr.draw(64, g, snr=snr)
            y = window_vectors(link, d['Hls'])                    # [B, nr, nt, W]
            H = d['H'].flatten(-2)                                # [B, nr, nt, F]
            yp, hp = y.reshape(-1, y.shape[-1]), H.reshape(-1, H.shape[-1])
            Rp[0] = Rp[0] + (yp.T @ yp.conj()).to(torch.complex128); Rp[1] = Rp[1] + hp.T @ yp.conj()
            yr = y.permute(0, 2, 1, 3).reshape(-1, y.shape[1] * y.shape[-1])      # per Tx: [B*nt, nr*W]
            hr = H.permute(0, 2, 1, 3).reshape(-1, H.shape[1] * H.shape[-1])
            Rr[0] = Rr[0] + (yr.T @ yr.conj()).to(torch.complex128); Rr[1] = Rr[1] + hr.T @ yr.conj()
            yt, ht = y.reshape(-1, y.shape[2] * y.shape[-1]), H.reshape(-1, H.shape[2] * H.shape[-1])   # per Rx
            Rt[0] = Rt[0] + (yt.T @ yt.conj()).to(torch.complex128); Rt[1] = Rt[1] + ht.T @ yt.conj()
            P = P + d['H'].abs().pow(2).sum(0).flatten(); n += 64
        Wp = solve(Rp[0] / (n * 16), Rp[1] / (n * 16)); Wrx = solve(Rr[0] / (n * 4), Rr[1] / (n * 4))
        Wtx = solve(Rt[0] / (n * 4), Rt[1] / (n * 4))
        del Rp, Rr, Rt
        Ptx = P.view(4, -1).mean(0); otx = Ptx.argsort(descending=True)
        Wr, Wi = anc.W[snr]; Wj = torch.complex(Wr.float(), Wi.float())
        order = P.argsort(descending=True)
        out = res['results'].setdefault(f'snr{snr:g}', {})
        out['weights'] = dict(joint=Wj.numel(), pair=Wp.numel(), rx=Wrx.numel(), tx=Wtx.numel(),
                              **{f'tx_top{q:g}': int(q * Wtx.shape[0]) * Wtx.shape[1] for q in tops},
                              **{f'top{q:g}': int(q * Wj.shape[0]) * Wj.shape[1] for q in tops})
        out['power_fraction'] = {f'top{q:g}': (P[order[:int(q * P.numel())]].sum() / P.sum()).item() for q in tops}

        def anchors(d):
            y = window_vectors(link, d['Hls'])
            B, nr, nt, W = y.shape
            A = {'joint': (y.flatten(1) @ Wj.T).view(d['Hls'].shape)}
            A['pair'] = (y.reshape(-1, W) @ Wp.T).view(d['Hls'].shape)
            A['rx'] = (y.permute(0, 2, 1, 3).reshape(B * nt, -1) @ Wrx.T).view(B, nt, nr, *d['Hls'].shape[-2:]).transpose(1, 2)
            A['tx'] = (y.reshape(B * nr, -1) @ Wtx.T).view(d['Hls'].shape)
            for q in tops:
                keep = otx[:int(q * Wtx.shape[0])]
                h = torch.zeros(B * nr, Wtx.shape[0], dtype=y.dtype, device=y.device)
                h[:, keep] = y.reshape(B * nr, -1) @ Wtx[keep].T
                A[f'tx_top{q:g}'] = h.view(d['Hls'].shape)
            for q in tops:
                keep = order[:int(q * Wj.shape[0])]
                h = torch.zeros(B, Wj.shape[0], dtype=y.dtype, device=y.device)
                h[:, keep] = y.flatten(1) @ Wj[keep].T
                A[f'top{q:g}'] = h.view(d['Hls'].shape)
            return A

        for sp, scen in scens.items():
            errs = {}
            for b in range(a.n // 64):
                g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((sp, snr, b)).encode()) % (2**31))
                d = scen.draw(64, g, snr=snr)
                for kind, Ha in anchors(d).items():
                    errs.setdefault(f'{kind}/anchor', []).append(nmse_db(Ha, d['H'])[1])
                    for k, (net, sc, _) in nets.items():
                        errs.setdefault(f'{kind}/{k}', []).append(nmse_db(regress(net, Ha, d['snr_db'], sc), d['H'])[1])
            out[sp] = {m: 10 * math.log10(torch.cat(e).mean().item()) for m, e in errs.items()}
            print(f'snr{snr:g}', sp, {m: round(v, 2) for m, v in out[sp].items()}, flush=True)
        print('weights', out['weights'], 'power', out['power_fraction'], flush=True)
        del Wj, Wp, Wrx, Wtx; torch.cuda.empty_cache()
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
