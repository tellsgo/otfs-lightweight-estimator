"""Section III-B: the second networks against the single networks, paired on one draw of frames in one run.
Estimators: joint anchor, C=32 alone (regA_std), C=16 alone (reg_mc16), A = C=32 on the C=16 output (series_c16_c32),
B = C=16 output + C=32 correction seen from the joint anchor (boost_c16_c32).  1,024 frames per point, 64 per batch,
paired 95% frame bootstrap (2,000 resamples).  r2_on_c16 is the share of the C=16 residual energy removed.
  python p2_second_stage_eval.py --out ../results/v21/p2_second_stage.json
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

ROOT = '__OTFS_ROOT__'


def boot(a, b, B=2000):
    """10 log10 of the ratio of frame-averaged errors, a against b, with a paired 95% frame bootstrap interval."""
    g = torch.Generator().manual_seed(0); n = len(a); s = []
    for _ in range(B):
        i = torch.randint(0, n, (n,), generator=g); s.append(10 * math.log10(a[i].mean().item() / b[i].mean().item()))
    s = torch.tensor(s)
    return [10 * math.log10(a.mean().item() / b.mean().item()), s.quantile(0.025).item(), s.quantile(0.975).item()]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--a', default='runs_v21/series_c16_c32/best.pt'); p.add_argument('--b', default='runs_v21/boost_c16_c32/best.pt')
    p.add_argument('--c32', default='runs_v21/regA_std/best.pt'); p.add_argument('--c16', default='runs_v21/reg_mc16/best.pt')
    p.add_argument('--root', default=ROOT)
    p.add_argument('--out', required=True); p.add_argument('--snrs', default='0,10,20'); p.add_argument('--n', type=int, default=1024)
    a = p.parse_args()
    dev = 'cuda'
    link = Link(layout=get_layout('std')); P = os.path.join(a.root, 'paths')
    scen = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link),
            'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link)}
    aj = make_anchor('lmmse', link, 'std')
    N = {k: load_net(v if os.path.isabs(v) else os.path.join(a.root, v), dev) for k, v in
         dict(c32=a.c32, c16=a.c16, A=a.a, **({'B': a.b} if a.b else {})).items()}

    def R(k, x, s):
        n, sc, _ = N[k]
        return regress(n, x, s, sc)

    def ests(d):
        A = aj(d['Hls'], d['snr_db']); s = d['snr_db']
        H16 = R('c16', A, s)
        e = dict(anchor=A, c32=R('c32', A, s), c16=H16, A=R('A', H16, s))
        if 'B' in N:
            e['B'] = H16 + R('B', A, s) - A
        return e
    pairs = [('A', 'c32'), ('A', 'c16'), ('c32', 'c16')] + ([('B', 'c32'), ('B', 'c16'), ('A', 'B')] if 'B' in N else [])
    res = dict(n=a.n, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, nets={k: v for k, v in vars(a).items() if k in ('a', 'b', 'c32', 'c16')})
    for snr in [float(s) for s in a.snrs.split(',')]:
        for sp, sc in scen.items():
            E = {}
            for b in range(a.n // 64):
                g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr(('p2m_gpu', sp, snr, b)).encode()) % (2**31))
                d = sc.draw(64, g, snr=snr)
                hh = d['H'].flatten(1); nn = hh.abs().pow(2).sum(1)
                for k, x in ests(d).items():
                    E.setdefault(k, []).append(((x.flatten(1) - hh).abs().pow(2).sum(1) / nn).cpu())
            E = {k: torch.cat(v).double() for k, v in E.items()}
            r = res[f'snr{snr:g}_{sp}'] = {k: 10 * math.log10(v.mean().item()) for k, v in E.items()}
            r['diff_db'] = {f'{x}-{y}': boot(E[x], E[y]) for x, y in pairs}
            r['r2_on_c16'] = {k: 1 - E[k].mean().item() / E['c16'].mean().item() for k in ('A', 'B', 'c32') if k in E}
            print(snr, sp, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, {k: [round(x, 3) for x in v] for k, v in r['diff_db'].items()}, flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
