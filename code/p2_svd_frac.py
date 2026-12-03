"""Section II-C: fraction of channel energy in the first singular mode of the 4x4 channel at each bin of the 2-D DFT
of the grid (the rank-one statistic), averaged over 512 training-city frames at 20 dB.  CPU.
  python p2_svd_frac.py --out ../results/v22/p2_svd_frac.json
"""
import argparse, json, os, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, Link, PathBank, Scenario

def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', default='__OTFS_ROOT__'); p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args(); torch.set_num_threads(a.threads)
    link = Link(layout=get_layout('std'))
    sc = Scenario(PathBank(os.path.join(a.root, 'paths'), TRAIN_CITIES, 'train', device='cpu'), link, (30., 500.))
    g = torch.Generator().manual_seed(5); fr = []
    for b in range(8):
        H = sc.draw(64, g, snr=20.0)['H']; B = H.shape[0]
        X = torch.fft.fft2(H).reshape(B, 4, 4, -1).permute(0, 3, 1, 2)    # [B, bins, nr, nt]
        s = torch.linalg.svdvals(X)
        fr.append((s[..., 0] ** 2).sum(1) / (s ** 2).sum((1, 2)))          # energy share of the first mode, per frame
    fr = torch.cat(fr)
    res = dict(frames=len(fr), mean_fraction=fr.mean().item(), median_fraction=fr.median().item())
    print(res); json.dump(res, open(a.out, 'w'), indent=1)

if __name__ == '__main__':
    main()
