"""P2 round 2: what the per-receive-antenna anchor gains from sharing, beyond block structure, sample count and ridge.
All maps are regularised linear estimators from uncentred second moments of training frames (as the anchors of the paper).
  joint            : all 16 windows (960) -> all 16 grids, ridge swept, and Ledoit-Wolf shrinkage of the input moment
  rxblk_shared     : one map per receive antenna (240 -> 32768), the same map for the 4 antennas, moments pooled over them
  rxblk_shared_q   : as rxblk_shared with a quarter of the frames (sample count of one unshared block)
  rxblk_sep        : one map per receive antenna, each from its own antenna's moments (4x the storage)
  link_sep         : one map per Tx-Rx link (60 -> 8192), each from its own link's moments (block diagonal, 16x pair)
Ridge (relative to the mean diagonal of the input moment) is chosen per family on validation frames, then frozen.
  python p2_factor.py OUT.json"""
import os
import json, math, sys, zlib, torch
from otfs5.baselines import window_vectors
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db
dev = os.environ.get('OTFS_DEV', 'cuda'); PATHS = '__OTFS_ROOT__/paths'; OUT = sys.argv[1]
RIDGES = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
NSTAT = 16384; NVAL = 256; NTEST = 512
link = Link(layout=get_layout('std'))
tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=dev), link)
va = Scenario(PathBank(PATHS, TRAIN_CITIES, 'val', device=dev), link)
scens = {'test': Scenario(PathBank(PATHS, TRAIN_CITIES, 'test', device=dev), link),
         'unseen': Scenario(PathBank(PATHS, UNSEEN_CITIES, 'all', device=dev), link)}

def solve(Ryy, Rhy, ridge):
    """W = Rhy (Ryy + ridge mean-diag I)^-1; the inverse in double precision, the product in single (GPU memory)."""
    I = torch.eye(Ryy.shape[-1], device=Ryy.device, dtype=Ryy.dtype)
    R = Ryy + ridge * (torch.diagonal(Ryy, dim1=-2, dim2=-1).real.mean(-1)[..., None, None]) * I
    return Rhy.to(torch.complex64) @ torch.linalg.inv(R).to(torch.complex64)

def lw(S, sum4, n):
    """Ledoit-Wolf shrinkage of an uncentred second moment towards mu I (complex), from n samples with sum of |y|^4."""
    p = S.shape[0]; mu = torch.trace(S).real / p; I = torch.eye(p, device=dev, dtype=S.dtype)
    delta = (S - mu * I).abs().pow(2).sum().item()
    beta = max(0.0, (sum4 / n - S.abs().pow(2).sum().item()) / n)
    a = min(beta, delta) / delta
    return (1 - a) * S + a * mu * I, a

res = {}
with torch.no_grad():
    for snr in (10.0, 20.0):
        g = torch.Generator(device=dev); g.manual_seed(7)
        J = [0, 0]; sum4 = 0.0; Rs = [0, 0]; Rq = [0, 0]; Rsep = [0, 0]; Lsep = [0, 0]; n = 0
        for b in range(NSTAT // 64):
            d = tr.draw(64, g, snr=snr)
            y = window_vectors(link, d['Hls']); H = d['H'].flatten(-2)           # [B,nr,nt,W], [B,nr,nt,F]
            B, nr, nt, W = y.shape
            yj, hj = y.flatten(1), H.flatten(1)
            J[0] = J[0] + (yj.T @ yj.conj()).to(torch.complex128); J[1] = J[1] + hj.T @ yj.conj()   # J[1] in single precision (1 GB)
            sum4 += yj.abs().pow(2).sum(1).pow(2).double().sum().item()
            yr, hr = y.reshape(B, nr, nt * W), H.reshape(B, nr, -1)                    # per Rx block
            Cyy = torch.einsum('bri,brj->rij', yr, yr.conj()).to(torch.complex128); Chy = torch.einsum('bri,brj->rij', hr, yr.conj()).to(torch.complex128)
            Rsep[0] = Rsep[0] + Cyy; Rsep[1] = Rsep[1] + Chy
            Rs[0] = Rs[0] + Cyy.sum(0); Rs[1] = Rs[1] + Chy.sum(0)
            if b < NSTAT // 256:
                Rq[0] = Rq[0] + Cyy.sum(0); Rq[1] = Rq[1] + Chy.sum(0)
            Lsep[0] = Lsep[0] + torch.einsum('brti,brtj->rtij', y, y.conj()).to(torch.complex128)
            Lsep[1] = Lsep[1] + torch.einsum('brti,brtj->rtij', H, y.conj()).to(torch.complex128)
            n += B
        J = [x / n for x in J]; Rs = [x / (4 * n) for x in Rs]; Rq = [x / n for x in Rq]; Rsep = [x / n for x in Rsep]; Lsep = [x / n for x in Lsep]
        Slw, alw = lw(J[0], sum4, n)
        fam = {'joint': lambda r: solve(J[0], J[1], r), 'rxblk_shared': lambda r: solve(Rs[0], Rs[1], r),
               'rxblk_shared_q': lambda r: solve(Rq[0], Rq[1], r), 'rxblk_sep': lambda r: solve(Rsep[0], Rsep[1], r),
               'link_sep': lambda r: solve(Lsep[0], Lsep[1], r)}
        def apply(name, Wm, d):
            y = window_vectors(link, d['Hls']); B, nr, nt, W = y.shape; sh = d['Hls'].shape
            if name.startswith('joint'):
                return (y.flatten(1) @ Wm.T).view(sh)
            if name.startswith('rxblk_shared'):
                return (y.reshape(B * nr, -1) @ Wm.T).view(sh)
            if name == 'rxblk_sep':
                return torch.einsum('bri,rfi->brf', y.reshape(B, nr, -1), Wm).view(sh)
            return torch.einsum('brti,rtfi->brtf', y, Wm).view(sh)
        def score(scen, key, nfr, maps):
            e = {k: [] for k in maps}
            for b in range(nfr // 64):
                gg = torch.Generator(device=dev); gg.manual_seed(zlib.crc32(repr((key, snr, b)).encode()) % (2**31))
                d = scen.draw(64, gg, snr=snr)
                for k, (nm, Wm) in maps.items():
                    e[k].append(nmse_db(apply(nm, Wm, d), d['H'])[1])
            return {k: torch.cat(v) for k, v in e.items()}
        out = res.setdefault(f'snr{snr:g}', {'lw_alpha': alw, 'val': {}, 'ridge': {}, 'weights': {}})
        best = {}
        for f, mk in fam.items():
            vals = {}
            for r in RIDGES:
                Wm = mk(r); vals[r] = 10 * math.log10(score(va, 'val', NVAL, {f: (f, Wm)})[f].mean().item()); del Wm
            out['val'][f] = {f'{r:g}': v for r, v in vals.items()}
            rb = min(RIDGES, key=lambda r: vals[r]); out['ridge'][f] = rb; best[f] = (f, mk(rb))
            print(f'snr{snr:g}', f, 'val', {f'{r:g}': round(v, 2) for r, v in vals.items()}, 'ridge', rb, flush=True)
            torch.cuda.empty_cache()
        best['joint_r1e-6'] = ('joint', fam['joint'](1e-6))
        best['joint_lw'] = ('joint', solve(Slw, J[1], 0.0))
        out['weights'] = {k: v[1].numel() for k, v in best.items()}
        for sp, scen in scens.items():
            e = score(scen, sp, NTEST, best)
            ref = e['rxblk_shared']
            def ci(a, b):
                gb = torch.Generator().manual_seed(0); N = len(a); s = []
                for _ in range(2000):
                    i = torch.randint(0, N, (N,), generator=gb); s.append(10 * math.log10(a[i].mean().item() / b[i].mean().item()))
                s = torch.tensor(s); return [10 * math.log10(a.mean().item() / b.mean().item()), s.quantile(0.025).item(), s.quantile(0.975).item()]
            out[sp] = {'nmse_db': {k: 10 * math.log10(v.mean().item()) for k, v in e.items()},
                       'vs_rxblk_shared_db': {k: ci(v.cpu(), ref.cpu()) for k, v in e.items() if k != 'rxblk_shared'}}
            print(f'snr{snr:g}', sp, {k: round(v, 2) for k, v in out[sp]['nmse_db'].items()}, flush=True)
            print('   ', {k: [round(x, 2) for x in v] for k, v in out[sp]['vs_rxblk_shared_db'].items()}, flush=True)
        del best, J, Slw; torch.cuda.empty_cache()
        json.dump(res, open(OUT, 'w'), indent=1)
