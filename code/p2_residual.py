"""Table I and Section III-B: structure of the residual after the joint LMMSE anchor (stage 1) and after the C=32
regression network (stage 2), with residual_test.py.  CPU only (frames drawn with CPU generators).

  python p2_residual.py --out ../results/v22/p2_residual.json
Inputs under --root (default: this package): paths/, lmmse_v22/std_v30-500_n16384_ue1_bs1.047_snr<+X.X>.pt (the joint
anchors, built by otfs5.evaluate) and runs_v22/{regA_std,reg_mc16}/best.pt.
"""
import argparse
import json
import math
import os
import sys
import time
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = '__OTFS_ROOT__'
from otfs5.baselines import window_vectors                     # noqa: E402
from otfs5.diffusion import regress                            # noqa: E402
from otfs5.evaluate import load_net                            # noqa: E402
from otfs5.layouts import get_layout                           # noqa: E402
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario   # noqa: E402
from residual_test import analyze                              # noqa: E402


def frames(scen, tag, snr, n, bs=64):
    for b in range(n // bs):
        g = torch.Generator(); g.manual_seed(zlib.crc32(repr(('p2m_resid', tag, snr, b)).encode()) % (2**31))
        yield scen.draw(bs, g, snr=snr)


@torch.no_grad()
def collect(scen, tag, snr, n, link, W, nets, keep):
    """y [n,960], per-frame |H|^2, and the residuals named in `keep` ('a' = H - anchor, or a network name), flattened.
    Per-frame error energies of every residual are always returned (memory: only `keep` is stored in full)."""
    Y, E, R, en = [], [], {k: [] for k in keep}, {k: [] for k in ['a', *nets]}
    for d in frames(scen, tag, snr, n):
        y = window_vectors(link, d['Hls']).flatten(1)
        a = (y @ W.T).view(d['H'].shape)
        Y.append(y); E.append(d['H'].flatten(1).abs().pow(2).sum(1))
        res = {'a': (d['H'] - a).flatten(1)}
        for k, (net, sc) in nets.items():
            res[k] = (d['H'] - regress(net, a, d['snr_db'], sc)).flatten(1)
        for k, v in res.items():
            en[k].append(v.abs().pow(2).sum(1).double())
            if k in R:
                R[k].append(v)
        del res
    return torch.cat(Y), torch.cat(E), {k: torch.cat(v) for k, v in R.items()}, {k: torch.cat(v) for k, v in en.items()}


def load_anchor(root, snr):
    f = os.path.join(root, f'lmmse_v22/std_v30-500_n16384_ue1_bs1.047_snr{snr:+.1f}.pt')
    if not os.path.exists(f):
        raise SystemExit(f'{f} is missing: build the joint anchors first (bash run_all.sh eval builds them in its first step)')
    return torch.load(f, map_location='cpu', weights_only=True).to(torch.complex64)


def ndb(en, e):
    return 10 * math.log10((en / e).mean().item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=ROOT)
    p.add_argument('--out', required=True)
    p.add_argument('--snrs', default='0,10,20')
    p.add_argument('--stage2', default='20')
    p.add_argument('--ntr', type=int, default=3072)
    p.add_argument('--nte', type=int, default=1024)
    p.add_argument('--threads', type=int, default=14)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    link = Link(layout=get_layout('std'))
    P = os.path.join(a.root, 'paths')
    scen = {'train': Scenario(PathBank(P, TRAIN_CITIES, 'train', device='cpu'), link),
            'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device='cpu'), link),
            'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device='cpu'), link)}
    n32, s32, _ = load_net(os.path.join(a.root, 'runs_v22/regA_std/best.pt'), 'cpu')
    n16, s16, _ = load_net(os.path.join(a.root, 'runs_v22/reg_mc16/best.pt'), 'cpu')
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    grid = (16, 64, 128)
    st2 = [float(s) for s in a.stage2.split(',') if s]
    snrs = [float(s) for s in a.snrs.split(',')]
    for snr in snrs:                                      # stage 1: residual of the joint anchor
        if f'stage1_snr{snr:g}' in res:
            continue
        t0 = time.time()
        W = load_anchor(a.root, snr)
        y_tr, _, R, _ = collect(scen['train'], 'train', snr, a.ntr, link, W, {}, ['a'])
        r_tr = R['a']; del R
        print(f'[s1 {snr:g}] train collected {time.time() - t0:.0f}s', flush=True)
        R1 = {}
        for sp in ('test', 'unseen'):
            y, e, R, en = collect(scen[sp], sp, snr, a.nte, link, W, {'c32': (n32, s32)}, ['a'])
            R1[sp] = dict(nmse_anchor_db=ndb(en['a'], e), nmse_c32_db=ndb(en['c32'], e))
            # tier 3: the C=32 output predicts r = H - A by f = net(A) - A, so |r - f|^2 = |H - net(A)|^2
            R1[sp].update(analyze(r_tr, y_tr, R['a'], y, grid=grid, p_te_err=en['c32'],
                                  log=lambda *m: print(f'[s1 {snr:g} {sp}]', *m, flush=True)))
            del R
        res[f'stage1_snr{snr:g}'] = R1
        json.dump(res, open(a.out, 'w'), indent=1)
        del y_tr, r_tr, W
        print(f'[s1 {snr:g}] done {time.time() - t0:.0f}s', flush=True)
    for snr in [float(s) for s in a.stage2.split(',') if s]:      # stage 2: residual of the C=32 regression network
        if f'stage2_snr{snr:g}' in res:
            continue
        t0 = time.time()
        W = load_anchor(a.root, snr)
        y_tr, _, R, _ = collect(scen['train'], 'train', snr, a.ntr, link, W, {'c32': (n32, s32)}, ['c32'])
        r_tr = R['c32']; del R
        print(f'[s2 {snr:g}] train collected {time.time() - t0:.0f}s', flush=True)
        R2 = {}
        for sp in ('test', 'unseen'):
            y, e, R, en = collect(scen[sp], sp, snr, a.nte, link, W, {'c32': (n32, s32), 'c16': (n16, s16)}, ['c32'])
            R2[sp] = dict(nmse_anchor_db=ndb(en['a'], e), nmse_c16_db=ndb(en['c16'], e), nmse_c32_db=ndb(en['c32'], e),
                          # capacity check: the C=32 correction as a predictor of the C=16 residual
                          r2_c32_on_c16_residual=1 - en['c32'].sum().item() / en['c16'].sum().item())
            R2[sp].update(analyze(r_tr, y_tr, R['c32'], y, grid=grid,
                                  log=lambda *m: print(f'[s2 {snr:g} {sp}]', *m, flush=True)))
            del R
        res[f'stage2_snr{snr:g}'] = R2
        json.dump(res, open(a.out, 'w'), indent=1)
        del y_tr, r_tr, W
        print(f'[s2 {snr:g}] done {time.time() - t0:.0f}s', flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
