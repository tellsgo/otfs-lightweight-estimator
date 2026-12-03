"""P2: does the per-receive-antenna anchor win because it pools four times more samples per statistic?
Joint and per-Rx LMMSE anchors at one SNR built from n training frames, evaluated on the fixed test frames.

  python p2_ndraws.py --out RES.json --snr 20 --ns 4096,16384,65536
"""
import os
import argparse
import json
import math
import zlib

import torch

from otfs5.anchor import RxAnchorBank
from otfs5.baselines import LMMSE
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db

PATHS = '__OTFS_ROOT__/paths'


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--snr', type=float, default=20.0)
    p.add_argument('--ns', default='4096,16384,65536')
    p.add_argument('--n', type=int, default=512)
    a = p.parse_args()
    dev = os.environ.get('OTFS_DEV', 'cuda')
    link = Link(layout=get_layout('std'))
    tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=dev), link)
    scens = {'test': Scenario(PathBank(PATHS, TRAIN_CITIES, 'test', device=dev), link),
             'unseen': Scenario(PathBank(PATHS, UNSEEN_CITIES, 'all', device=dev), link)}
    res = {}
    for n in [int(x) for x in a.ns.split(',')]:
        J = LMMSE(tr, a.snr, n_draws=n)
        X = RxAnchorBank(link, 'std', snrs=(a.snr,), n_draws=n, root='__OTFS_ROOT__/lmmse_v22/p2_ndraws')
        for sp, scen in scens.items():
            ej, ex = [], []
            for b in range(a.n // 64):
                g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((sp, a.snr, b)).encode()) % (2**31))
                d = scen.draw(64, g, snr=a.snr)
                ej.append(nmse_db(J(d['Hls']), d['H'])[1]); ex.append(nmse_db(X(d['Hls'], d['snr_db']), d['H'])[1])
            res[f'n{n}_{sp}'] = dict(joint=10 * math.log10(torch.cat(ej).mean().item()), rx=10 * math.log10(torch.cat(ex).mean().item()))
            print(f'n{n}', sp, {k: round(v, 2) for k, v in res[f"n{n}_{sp}"].items()}, flush=True)
        del J, X; torch.cuda.empty_cache()
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
