"""Split the 6.9-fold drop of the effective dimension (joint -> shared per-receive-antenna anchor) into
block structure (joint -> four separate per-antenna maps, no pooling) and sharing (separate -> one shared map),
and give 95% frame-bootstrap intervals for every effective dimension.  CPU only.

Same frame stream, seeds and solver as p2_fs_sweep.py (imported), so at n = 131072 the joint and shared maps are the
paper's population proxies and d_eff,J and d_eff,R must reproduce results/v22/p2_fs_snr20.json.
  python p2_deff_split.py --snr 20 --n 131072 --ndeff 4096 --out ../results/v22/p2_deff_split_snr20.json   (CPU, about 10 min with 16 threads)
d_eff,S (separate maps) = sum_r E[||e_r||^2 y_r^H R_r^-1 y_r] / sum_r E||e_r||^2, Proposition 2 applied to each antenna.
"""
import argparse, json, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p2_fs_sweep as fs
from otfs5.baselines import window_vectors
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, Link, PathBank, Scenario
NR, NT, F = fs.NR, fs.NT, fs.F

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=fs.ROOT); p.add_argument('--out', required=True)
    p.add_argument('--snr', type=float, default=20.0); p.add_argument('--n', type=int, default=131072)
    p.add_argument('--ndeff', type=int, default=4096); p.add_argument('--threads', type=int, default=16)
    p.add_argument('--boot', type=int, default=2000)
    a = p.parse_args(); torch.set_num_threads(a.threads)
    fs.LINK = LINK = Link(layout=get_layout('std'))
    tr = Scenario(PathBank(os.path.join(a.root, 'paths'), TRAIN_CITIES, 'train', device='cpu'), LINK)
    c64, c128 = torch.complex64, torch.complex128
    t0 = time.time(); n = 0
    Jyy = torch.zeros(960, 960, dtype=c128); Jhy = torch.zeros(NR * NT * F, 960, dtype=c64)
    Sy = torch.zeros(NR, 240, 240, dtype=c128); Sh = torch.zeros(NR, NT * F, 240, dtype=c64)
    for i, d in enumerate(fs.frames(tr, 'train', a.snr, 0, a.n // 64)):      # identical stream to the sweep
        y = window_vectors(LINK, d['Hls']); H = d['H']; B = H.shape[0]
        yj, hj = y.flatten(1), H.flatten(1)
        Jyy += (yj.T @ yj.conj()).to(c128); Jhy.addmm_(hj.T, yj.conj())
        yr, hr = y.reshape(B, NR, 240), H.reshape(B, NR, NT * F)
        for r in range(NR):
            Sy[r] += (yr[:, r].T @ yr[:, r].conj()).to(c128); Sh[r].addmm_(hr[:, r].T, yr[:, r].conj())
        n += B
        if i % 256 == 0: print('frames', n, f'{time.time() - t0:.0f}s', flush=True)
    iJ = fs.ridge_inv(Jyy / n); WJ = (Jhy / n) @ iJ.to(c64); del Jhy
    Ryy = Sy.sum(0) / (NR * n); iR = fs.ridge_inv(Ryy); WR = (Sh.sum(0) / (NR * n)) @ iR.to(c64)
    iS = [fs.ridge_inv(Sy[r] / n) for r in range(NR)]; WS = [(Sh[r] / n) @ iS[r].to(c64) for r in range(NR)]
    del Sh
    print('maps solved', f'{time.time() - t0:.0f}s', flush=True)
    # per-frame contributions on separate training-city frames (same tag and seeds as the sweep)
    rows = {k: [] for k in ('J_eq', 'J_e', 'R_num', 'R_e', 'S_eq', 'S_e')}
    iJ64, iR64 = iJ.to(c64), iR.to(c64); iS64 = [x.to(c64) for x in iS]
    for d in fs.frames(tr, 'deff', a.snr, 0, a.ndeff // 64):
        y = window_vectors(LINK, d['Hls']); B = y.shape[0]
        yj = y.flatten(1); ej = d['H'].flatten(1) - yj @ WJ.T
        q = ((yj.conj() @ iJ64) * yj).sum(1).real; ee = ej.abs().pow(2).sum(1)
        rows['J_eq'].append((ee * q).double()); rows['J_e'].append(ee.double())
        yr = y.reshape(B, NR, 240); hr = d['H'].reshape(B, NR, NT * F)
        er = hr - yr @ WR.T
        A_ = yr.conj() @ iR64 @ yr.transpose(1, 2); Bm = er.conj() @ er.transpose(1, 2)
        rows['R_num'].append(torch.einsum('bij,bji->b', A_, Bm).real.double()); rows['R_e'].append(er.abs().pow(2).sum((1, 2)).double())
        seq = torch.zeros(B, dtype=torch.float64); se = torch.zeros(B, dtype=torch.float64)
        for r in range(NR):
            es = hr[:, r] - yr[:, r] @ WS[r].T
            qs = ((yr[:, r].conj() @ iS64[r]) * yr[:, r]).sum(1).real; e2 = es.abs().pow(2).sum(1)
            seq += (e2 * qs).double(); se += e2.double()
        rows['S_eq'].append(seq); rows['S_e'].append(se)
    R = {k: torch.cat(v) for k, v in rows.items()}
    est = lambda R: dict(joint=(R['J_eq'].sum() / R['J_e'].sum()).item(), shared=(R['R_num'].sum() / (NR * R['R_e'].sum())).item(),
                         separate=(R['S_eq'].sum() / R['S_e'].sum()).item())
    pt = est(R)
    g = torch.Generator().manual_seed(0); m = len(R['J_e']); bs = {k: [] for k in pt}
    for _ in range(a.boot):
        idx = torch.randint(0, m, (m,), generator=g)
        for k, v in est({kk: vv[idx] for kk, vv in R.items()}).items(): bs[k].append(v)
    ci = lambda v: [torch.tensor(v).quantile(0.025).item(), torch.tensor(v).quantile(0.975).item()]
    ratio = lambda num, den: [num[i] / den[i] for i in range(a.boot)]
    res = dict(snr=a.snr, n=a.n, ndeff=a.ndeff, boot=a.boot, deff=pt, ci={k: ci(v) for k, v in bs.items()},
               factor=dict(total=pt['joint'] / pt['shared'], block=pt['joint'] / pt['separate'], sharing=pt['separate'] / pt['shared']),
               factor_ci=dict(total=ci(ratio(bs['joint'], bs['shared'])), block=ci(ratio(bs['joint'], bs['separate'])),
                              sharing=ci(ratio(bs['separate'], bs['shared']))),
               reference=dict(d_joint=960, d_rx=240, independent_shared=60))
    print(json.dumps(res, indent=1), f'{time.time() - t0:.0f}s', flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)

if __name__ == '__main__':
    main()
