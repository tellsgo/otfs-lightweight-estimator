"""Table IX: the C=16 network on the masked Kronecker anchor (rho = 0.25, single precision, runs_v22/kron_mc16) against
the same network on the masked shared per-receive-antenna anchor (runs_v22/rx_mc16) and against the full design
(joint anchor + C=32, runs_v22/regA_std), on one draw of 1,024 frames per point (64 per batch, GPU generator), with a
paired 95% frame bootstrap of the Kronecker minus per-receive-antenna differences (2,000 resamples).
  python p2_kron_net.py --out ../results/v22/p2_kron_net.json
"""
import argparse
import json
import math
import os
import sys
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from otfs5.anchor import make_anchor                            # noqa: E402
from otfs5.diffusion import regress                             # noqa: E402
from otfs5.evaluate import load_net                             # noqa: E402
from otfs5.layouts import get_layout                            # noqa: E402
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario   # noqa: E402
from p2_second_stage_eval import boot                           # noqa: E402

ROOT = '__OTFS_ROOT__'


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--net', default='runs_v22/kron_mc16/best.pt'); p.add_argument('--root', default=ROOT)
    p.add_argument('--out', required=True); p.add_argument('--snrs', default='10,20'); p.add_argument('--n', type=int, default=1024)
    a = p.parse_args()
    dev = 'cuda'
    link = Link(layout=get_layout('std'))
    P = os.path.join(a.root, 'paths')
    scen = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link),
            'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link)}
    new, nsc, _ = load_net(os.path.join(a.root, a.net), dev)
    ak = make_anchor('kron0.25', link, 'std'); ar = make_anchor('rx0.25', link, 'std'); aj = make_anchor('lmmse', link, 'std')
    rnet, rsc, _ = load_net(os.path.join(a.root, 'runs_v22/' + os.environ.get('P2_RX16', 'rx_mc16') + '/best.pt'), dev)
    jnet, jsc, _ = load_net(os.path.join(a.root, 'runs_v22/regA_std/best.pt'), dev)
    est = {'kron_anchor': lambda d: ak(d['Hls'], d['snr_db']), 'rx_anchor': lambda d: ar(d['Hls'], d['snr_db'])}
    est['kron_c16'] = lambda d: regress(new, est['kron_anchor'](d), d['snr_db'], nsc)
    est['rx_c16'] = lambda d: regress(rnet, est['rx_anchor'](d), d['snr_db'], rsc)
    est['joint_c32'] = lambda d: regress(jnet, aj(d['Hls'], d['snr_db']), d['snr_db'], jsc)
    pairs = [('kron_anchor', 'rx_anchor'), ('kron_c16', 'rx_c16')]
    res = dict(what='kron', net=a.net, n=a.n, gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    for snr in [float(s) for s in a.snrs.split(',')]:
        for sp, sc in scen.items():
            e = {k: [] for k in est}
            for b in range(a.n // 64):
                g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr(('p2m_gpu', sp, snr, b)).encode()) % (2**31))
                d = sc.draw(64, g, snr=snr)
                hh = d['H'].flatten(1); nn = hh.abs().pow(2).sum(1)
                for k, f in est.items():
                    e[k].append(((f(d).flatten(1) - hh).abs().pow(2).sum(1) / nn).cpu())
            e = {k: torch.cat(v).double() for k, v in e.items()}
            R = res[f'snr{snr:g}_{sp}'] = {k: 10 * math.log10(v.mean().item()) for k, v in e.items()}
            R['diff_db'] = {f'{x}-{y}': boot(e[x], e[y]) for x, y in pairs}
            print(snr, sp, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items()}, flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
