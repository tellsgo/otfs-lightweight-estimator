"""Table VI, Kronecker rows: the masked Kronecker anchor (rho = 0.25, factors in half precision), alone and with the
C=16 network trained on it (runs_v22/kron_mc16), paired with the masked per-receive-antenna rows on exactly the frames
of otfs5.evaluate (seeds crc32((split, 'snr', snr, None, b)), 1,024 frames), networks in bfloat16 on the GPU, with a
paired frame bootstrap of the difference (2,000 resamples, ratio of frame-averaged linear NMSE).
  python p2_kron_op.py --out ../results/v22/p2_kron_op.json
"""
import argparse
import json
import math
import os
import zlib

import torch

from otfs5.anchor import make_anchor
from otfs5.diffusion import regress
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario

PATHS = '__OTFS_ROOT__/paths'
RUNS = '__OTFS_ROOT__/runs_v22'


def boot(a, b, B=2000):
    g = torch.Generator().manual_seed(0); n = len(a); s = []
    for _ in range(B):
        i = torch.randint(0, n, (n,), generator=g); s.append(10 * math.log10(a[i].mean().item() / b[i].mean().item()))
    s = torch.tensor(s)
    return [10 * math.log10(a.mean().item() / b.mean().item()), s.quantile(0.025).item(), s.quantile(0.975).item()]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=1024)
    a = p.parse_args()
    dev = 'cuda'
    link = Link(layout=get_layout('std'))
    snrs = (10.0, 20.0)
    anc = {'rx': make_anchor('rx0.25', link, 'std', snrs=snrs), 'kron': make_anchor('kron0.25h', link, 'std', snrs=snrs)}
    nets = {'rx': load_net(f'{RUNS}/{os.environ.get("P2_RX16", "rx_mc16")}/best.pt', dev), 'kron': load_net(f'{RUNS}/kron_mc16/best.pt', dev)}
    res = dict(n=a.n, anchors='half precision')
    for split in ('test', 'unseen'):
        cities = TRAIN_CITIES if split == 'test' else UNSEEN_CITIES
        scen = Scenario(PathBank(PATHS, cities, 'test' if split == 'test' else 'all', device=dev), link)
        for snr in snrs:
            e = {k: [] for k in ('rx', 'kron', 'rx_anchor', 'kron_anchor')}
            for b in range(a.n // 64):
                g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((split, 'snr', snr, None, b)).encode()) % (2**31))
                d = scen.draw(64, g, speed=None, snr=snr)
                hh = d['H'].flatten(1); nn = hh.abs().pow(2).sum(1)
                for k in ('rx', 'kron'):
                    A = anc[k](d['Hls'], d['snr_db'])
                    net, sc, _ = nets[k]
                    e[k + '_anchor'].append(((A.flatten(1) - hh).abs().pow(2).sum(1) / nn).cpu())
                    e[k].append(((regress(net, A, d['snr_db'], sc).flatten(1) - hh).abs().pow(2).sum(1) / nn).cpu())
            e = {k: torch.cat(v).double() for k, v in e.items()}
            o = res[f'{split}_snr{snr:g}'] = {f'{k}_nmse_db': 10 * math.log10(v.mean().item()) for k, v in e.items()}
            o['kron_minus_rx_db'] = boot(e['kron'], e['rx']); o['kron_anchor_minus_rx_anchor_db'] = boot(e['kron_anchor'], e['rx_anchor'])
            print(split, snr, {k: (round(v, 4) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in o.items()}, flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
