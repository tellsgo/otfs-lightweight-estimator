"""Section III-B: where the learnable structure of the anchor residual sits (energy outside the pilot windows, by
thirds of the frames) and whether the heavy tail after the network is carried by a few frames.  CPU only, the frames
of p2_residual.py.
  python p2_resid_followup.py --out ../results/v21/p2_resid_followup.json
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = '__OTFS_ROOT__'
from otfs5.baselines import window_vectors                     # noqa: E402
from otfs5.diffusion import regress                            # noqa: E402
from otfs5.evaluate import load_net                            # noqa: E402
from otfs5.layouts import get_layout                           # noqa: E402
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario   # noqa: E402
from p2_residual import frames, load_anchor                    # noqa: E402
from residual_test import kurtosis                             # noqa: E402


def boot(fn, n, B=2000):
    g = torch.Generator().manual_seed(0)
    s = torch.tensor([float(fn(torch.randint(0, n, (n,), generator=g))) for _ in range(B)])
    return [s.quantile(0.025).item(), s.quantile(0.975).item()]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=ROOT); p.add_argument('--out', required=True)
    p.add_argument('--snrs', default='20,10'); p.add_argument('--nte', type=int, default=1024)
    p.add_argument('--threads', type=int, default=14)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    link = Link(layout=get_layout('std'))
    P = os.path.join(a.root, 'paths')
    scen = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device='cpu'), link),
            'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device='cpu'), link)}
    net, sc, _ = load_net(os.path.join(a.root, 'runs_v21/regA_std/best.pt'), 'cpu')
    wm = link.window_mask('cpu')                                   # [nt, N, M], link (r, t) uses window t
    res = {}
    for snr in [float(s) for s in a.snrs.split(',')]:
        W = load_anchor(a.root, snr)
        for sp, sce in scen.items():
            fo, r1, e2, v, E2 = [], [], [], [], []
            for d in frames(sce, sp, snr, a.nte):
                H = d['H']
                y = window_vectors(link, d['Hls']).flatten(1)
                A = (y @ W.T).view(H.shape)
                e = H - regress(net, A, d['snr_db'], sc)
                p_ = H.abs().pow(2)
                fo.append((p_ * (~wm)[None, None]).sum((1, 2, 3, 4)) / p_.sum((1, 2, 3, 4)))
                r1.append((H - A).abs().pow(2).sum((1, 2, 3, 4)).double()); e2.append(e.abs().pow(2).sum((1, 2, 3, 4)).double())
                v.append(d['speed']); E2.append(e.flatten(1))
            fo, r1, e2, v, E2 = torch.cat(fo), torch.cat(r1), torch.cat(e2), torch.cat(v), torch.cat(E2)
            n = len(fo)
            q = fo.quantile(torch.tensor([1 / 3, 2 / 3]))
            grp = (fo > q[0]).long() + (fo > q[1]).long()
            R = {}
            for gidx in range(3):
                m = (grp == gidx).nonzero()[:, 0]
                r2 = lambda i, m=m: 1 - e2[m[i]].sum() / r1[m[i]].sum()
                R[f'tercile{gidx}'] = dict(f_out_range=[fo[m].min().item(), fo[m].max().item()], n=len(m),
                                           r2=float(r2(torch.arange(len(m)))), r2_ci=boot(r2, len(m)))
            hi, lo = (grp == 2).nonzero()[:, 0], (grp == 0).nonzero()[:, 0]

            R['gap_high_minus_low'] = ((1 - e2[hi].sum() / r1[hi].sum()) - (1 - e2[lo].sum() / r1[lo].sum())).item()
            g = torch.Generator().manual_seed(1)
            gs = []
            for _ in range(2000):
                ih = hi[torch.randint(0, len(hi), (len(hi),), generator=g)]; il = lo[torch.randint(0, len(lo), (len(lo),), generator=g)]
                gs.append(((1 - e2[ih].sum() / r1[ih].sum()) - (1 - e2[il].sum() / r1[il].sum())).item())
            gs = torch.tensor(gs); R['gap_ci'] = [gs.quantile(0.025).item(), gs.quantile(0.975).item()]
            R['corr_fout_r2frame'] = torch.corrcoef(torch.stack([fo.double(), 1 - e2 / r1]))[0, 1].item()
            # Q2: heavy tail of the network residual after dropping the frames with the largest residual energy
            order = e2.argsort(descending=True)
            K = {}
            for frac in (0.0, 0.01, 0.05, 0.10):
                keep = order[int(round(frac * n)):]
                k = kurtosis(E2[keep])
                drop = order[:int(round(frac * n))]
                K[f'drop{frac:g}'] = dict(raw=k['raw']['pooled'], raw_ci=k['raw']['pooled_ci'], frame_rms=k['frame_rms']['pooled'],
                                          frame_rms_ci=k['frame_rms']['pooled_ci'],
                                          energy_share_dropped=(e2[drop].sum() / e2.sum()).item() if len(drop) else 0.0,
                                          f_out_dropped_mean=fo[drop].mean().item() if len(drop) else None,
                                          speed_dropped_mean=v[drop].mean().item() if len(drop) else None)
            R['kurtosis_after_drop'] = K
            R['f_out_mean'] = fo.mean().item(); R['speed_mean'] = v.mean().item()
            res[f'snr{snr:g}_{sp}'] = R
            print(snr, sp, {k: (v_ if not isinstance(v_, dict) else {kk: vv for kk, vv in v_.items() if kk in ('r2', 'r2_ci', 'f_out_range', 'raw', 'frame_rms', 'energy_share_dropped', 'f_out_dropped_mean', 'speed_dropped_mean')}) for k, v_ in R.items()}, flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
            del E2


if __name__ == '__main__':
    main()
