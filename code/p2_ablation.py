"""P2 rebuttal: separate block structure, pooling and regularization of the per-receive-antenna anchor.
  joint        : joint anchor, ridge only (n frames)
  joint_lw     : joint anchor with Ledoit-Wolf shrinkage of R_yy (n frames)
  rx_sep       : per receive antenna, four separate maps, each from n frames of its own antenna (no pooling)
  rx_pool_n4   : one map pooled over the four antennas from n/4 frames (as many observation pairs per map as rx_sep)
  rx_pool      : one map pooled over the four antennas from n frames
Anchors alone, NMSE on 512 test and unseen frames at 10 and 20 dB.  n = 16384."""
import os
import json, math, zlib, torch
from otfs5.baselines import window_vectors
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db
dev = os.environ.get('OTFS_DEV', 'cuda'); P = '__OTFS_ROOT__/paths'; n = 16384
link = Link(layout=get_layout('std'))
tr = Scenario(PathBank(P, TRAIN_CITIES, 'train', device=dev), link)
scens = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link), 'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link)}

def solve(Ryy, Rhy, ridge=1e-6):
    Ryy = Ryy + ridge * torch.trace(Ryy).real / Ryy.shape[0] * torch.eye(Ryy.shape[0], device=dev, dtype=Ryy.dtype)
    return torch.linalg.solve(Ryy.T, Rhy.to(torch.complex128).T).T.to(torch.complex64)

res = {}
for snr in (10.0, 20.0):
    g = torch.Generator(device=dev); g.manual_seed(7)
    J = [0, 0, 0.0]; Rs = [[0, 0] for _ in range(4)]; Rp4 = [0, 0]; Rp = [0, 0]; cnt = 0
    for b in range(n // 64):
        d = tr.draw(64, g, snr=snr)
        y = window_vectors(link, d['Hls']); H = d['H'].flatten(-2)          # [B,nr,nt,W], [B,nr,nt,F]
        yj, hj = y.flatten(1), H.flatten(1)
        J[0] = J[0] + (yj.T @ yj.conj()).to(torch.complex128); J[1] = J[1] + hj.T @ yj.conj()
        J[2] += yj.abs().pow(2).sum(1).pow(2).sum().item()                   # sum_k ||y_k||^4 for Ledoit-Wolf
        for r in range(4):
            yr, hr = y[:, r].flatten(1), H[:, r].flatten(1)
            Rs[r][0] = Rs[r][0] + (yr.T @ yr.conj()).to(torch.complex128); Rs[r][1] = Rs[r][1] + hr.T @ yr.conj()
            Rp[0] = Rp[0] + (yr.T @ yr.conj()).to(torch.complex128); Rp[1] = Rp[1] + hr.T @ yr.conj()
            if b < n // 256:
                Rp4[0] = Rp4[0] + (yr.T @ yr.conj()).to(torch.complex128); Rp4[1] = Rp4[1] + hr.T @ yr.conj()
        cnt += 64
    S = J[0] / cnt; D = S.shape[0]; mu = torch.trace(S).real / D
    beta2 = (J[2] / cnt - (S.abs() ** 2).sum().item()) / cnt                 # (1/n^2) sum_k ||y_k y_k^H - S||_F^2
    delta2 = ((S - mu * torch.eye(D, device=dev)).abs() ** 2).sum().item()
    lam = min(beta2, delta2) / delta2
    W = {'joint': solve(S, J[1] / cnt), 'joint_lw': solve((1 - lam) * S + lam * mu * torch.eye(D, device=dev), J[1] / cnt, ridge=0.0),
         'rx_sep': [solve(Rs[r][0] / cnt, Rs[r][1] / cnt) for r in range(4)],
         'rx_pool_n4': solve(Rp4[0] / (cnt // 4 * 4), Rp4[1] / (cnt // 4 * 4)), 'rx_pool': solve(Rp[0] / (cnt * 4), Rp[1] / (cnt * 4))}
    del J, Rs, Rp4, Rp; torch.cuda.empty_cache()
    out = res.setdefault(f'snr{snr:g}', {'lw_lambda': lam})
    for sp, scen in scens.items():
        e = {k: [] for k in W}
        for b in range(8):
            gg = torch.Generator(device=dev); gg.manual_seed(zlib.crc32(repr((sp, snr, b)).encode()) % (2**31))
            d = scen.draw(64, gg, snr=snr); y = window_vectors(link, d['Hls']); B = y.shape[0]
            e['joint'].append(nmse_db((y.flatten(1) @ W['joint'].T).view(d['H'].shape), d['H'])[1])
            e['joint_lw'].append(nmse_db((y.flatten(1) @ W['joint_lw'].T).view(d['H'].shape), d['H'])[1])
            Hs = torch.stack([y[:, r].flatten(1) @ W['rx_sep'][r].T for r in range(4)], 1).view(d['H'].shape)
            e['rx_sep'].append(nmse_db(Hs, d['H'])[1])
            for k in ('rx_pool_n4', 'rx_pool'):
                e[k].append(nmse_db((y.flatten(2) @ W[k].T).view(d['H'].shape), d['H'])[1])
        out[sp] = {k: 10 * math.log10(torch.cat(v).mean().item()) for k, v in e.items()}
        print(f'snr{snr:g}', sp, 'lambda %.3g' % lam, {k: round(v, 2) for k, v in out[sp].items()}, flush=True)
    del W; torch.cuda.empty_cache()
json.dump(res, open('__OTFS_ROOT__/results/v21/p2_ablation.json', 'w'), indent=1)
