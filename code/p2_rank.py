"""P2: reduced-rank LMMSE anchor.  W (full grid x window) is replaced by a rank-r factorisation
W_r = A_r B_r with A_r (n_out x r), B_r (r x n_in), and the networks run unchanged on the rank-r anchor.

  plain     : truncated SVD of W
  whitened  : reduced-rank Wiener filter, truncated SVD of W C_yy^{1/2}, then times C_yy^{-1/2}
              (C_yy estimated from training frames; this minimises E||h - W_r y||^2 over rank-r W_r)

  python p2_rank.py --out RES.json --nets name=ckpt,... --snrs 10,20 --ranks 16,32,64,128,256,960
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


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--nets', default='')
    p.add_argument('--snrs', default='10,20')
    p.add_argument('--ranks', default='16,32,64,128,256,512,960')
    p.add_argument('--n', type=int, default=512)
    p.add_argument('--n_cov', type=int, default=8192)
    p.add_argument('--splits', default='test,unseen')
    a = p.parse_args()
    dev = os.environ.get('OTFS_DEV', 'cuda')
    link = Link(layout=get_layout('std'))
    anc = AnchorBank(link, 'std')
    nets = {k: load_net(v) for k, v in (s.split('=') for s in a.nets.split(',') if s)}
    tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=dev), link)
    scens = {sp: Scenario(PathBank(PATHS, TRAIN_CITIES if sp == 'test' else UNSEEN_CITIES,
                                   'test' if sp == 'test' else 'all', device=dev), link) for sp in a.splits.split(',')}
    ranks = [int(r) for r in a.ranks.split(',')]
    res = dict(ranks=ranks, results={})
    for snr in [float(s) for s in a.snrs.split(',')]:
        Wr, Wi = anc.W[snr]
        W = torch.complex(Wr.float(), Wi.float())                      # [n_out, n_in]
        # training-frame covariance of the window vector
        g = torch.Generator(device=dev); g.manual_seed(777)
        C = 0
        for _ in range(a.n_cov // 64):
            d = tr.draw(64, g, snr=snr)
            y = window_vectors(link, d['Hls']).flatten(1)
            C = C + y.T @ y.conj()          # E[y y^H] for column vectors y
        C = C / a.n_cov
        ev, Q = torch.linalg.eigh(C)
        ev = ev.clamp_min(ev.max() * 1e-9)
        Ch, Cih = (Q * ev.sqrt()) @ Q.T.conj(), (Q * ev.rsqrt()) @ Q.T.conj()
        fac = {}
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        fac['plain'] = (U, S, Vh, None)
        U2, S2, V2h = torch.linalg.svd(W @ Ch, full_matrices=False)
        fac['whitened'] = (U2, S2, V2h, Cih)
        out = res['results'].setdefault(f'snr{snr:g}', {})
        out['sv_energy'] = {k: (f[1] ** 2).cumsum(0).div((f[1] ** 2).sum()).tolist() for k, f in fac.items()}
        for kind, (U, S, Vh, post) in fac.items():
            for r in ranks:
                A = U[:, :r] * S[:r]
                B = Vh[:r] if post is None else Vh[:r] @ post
                for sp, scen in scens.items():
                    errs = {m: [] for m in ['anchor'] + list(nets)}
                    for b in range(a.n // 64):
                        g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((sp, snr, b)).encode()) % (2**31))
                        d = scen.draw(64, g, snr=snr)
                        y = window_vectors(link, d['Hls']).flatten(1)
                        Ha = ((y @ B.T) @ A.T).view(d['Hls'].shape)
                        errs['anchor'].append(nmse_db(Ha, d['H'])[1])
                        for k, (net, sc, _) in nets.items():
                            errs[k].append(nmse_db(regress(net, Ha, d['snr_db'], sc), d['H'])[1])
                    key = f'{kind}_r{r}_{sp}'
                    out[key] = {m: 10 * math.log10(torch.cat(e).mean().item()) for m, e in errs.items()}
                    print(f'snr{snr:g}', key, {m: round(v, 2) for m, v in out[key].items()}, flush=True)
        del W, U, S, Vh, U2, S2, V2h; torch.cuda.empty_cache()
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
