"""Section IV, Fig. 1 and Table II: anchor NMSE against the number n of training frames.  CPU only.

One nested stream of training frames feeds four estimators, solved at every n in --ns and scored on fixed test and
unseen frames (single precision, ridge 1e-6 of the mean input power, as in the paper):
  joint      W = R_hy R_yy^-1 over all 16 windows (960 -> 131072)
  rx         one map shared by the 4 receive antennas, moments pooled over them (240 -> 32768), and rho = 0.25
  kron       R_h ~ S0 (x) D0 / tr(S0) (16 links x DD grid), R_hy = R_h A^H, empirical R_yy, and rho = 0.25
  kron_d     as kron with the modelled R_yy = A R_h A^H + diag(interference), fully structured
  kron_z     as kron with R_yy = A R_h A^H + R_zz, R_zz the empirical moment of z = y - A h (consistent), and rho = 0.25
A is the known pilot-window operator: window t of receive antenna r reads sum_t' h_rt'[dk, 4(t - t') + dl].
At the largest n the effective dimensions of Propositions 3 and 4 are computed on separate training-city frames.
  python p2_fs_sweep.py --snr 20 --ns 1024,2048,4096,8192,16384,32768,65536,131072 --out ../results/v21/p2_fs_snr20.json
Only paths/ under --root (default: this package) is used.  The statistics are estimated from the frames themselves.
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
from otfs5.layouts import get_layout                           # noqa: E402
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario   # noqa: E402

NR = NT = 4; N, M = 64, 128; F = N * M; KMAX, LMAX = 7, 3
DK = torch.arange(-KMAX, KMAX + 1)                      # window Doppler offsets (window_vectors order: dk major)
DL = torch.arange(0, LMAX + 1)
LJ = torch.arange(-12, 16)                               # delays reached by leakage: 4 delta + dl, delta in -3..3
J = ((DK[:, None] % N) * M + (LJ[None, :] % M)).flatten()          # 420 DD bins, index (dk + 7) * 28 + (L + 12)


def jcol(delta):
    """Columns of J that window bin w = (dk, dl) reads for a pilot offset delta = t - t'."""
    return ((DK[:, None] + KMAX) * 28 + (4 * delta + DL[None, :] + 12)).flatten()     # [60]


def frames(scen, tag, snr, b0, b1, bs=64):
    for b in range(b0, b1):
        g = torch.Generator(); g.manual_seed(zlib.crc32(repr(('p2m_fs', tag, snr, b)).encode()) % (2**31))
        yield scen.draw(bs, g, snr=snr)


def apply_A(H):
    """H [B,nr,nt,N,M] -> noise-free window observations [B,nr,nt,60] of the pilots alone."""
    Hf = H.flatten(-2)[..., J]                                          # [B,nr,nt,420]
    out = torch.zeros(*H.shape[:3], 60, dtype=H.dtype)
    for t in range(NT):
        for tp in range(NT):
            out[:, :, t] += Hf[:, :, tp][..., jcol(t - tp)]
    return out


def ridge_inv(R, ridge=1e-6):
    d = R.shape[0]
    return torch.linalg.inv(R + ridge * torch.trace(R).real / d * torch.eye(d, dtype=R.dtype))


class Acc:
    """Uncentred moments, accumulated in place (complex64 for the large cross-moments, as the paper's anchors)."""
    def __init__(self):
        c64, c128 = torch.complex64, torch.complex128
        self.n = 0
        self.Jyy = torch.zeros(960, 960, dtype=c128); self.Jhy = torch.zeros(NR * NT * F, 960, dtype=c64)
        self.Ryy = torch.zeros(240, 240, dtype=c128); self.Rhy = torch.zeros(NT * F, 240, dtype=c64)
        self.S = torch.zeros(16, 16, dtype=c128); self.D = torch.zeros(F, 420, dtype=c64)
        self.Z = torch.zeros(960, 960, dtype=c128)      # interference moment of z = y - A h (data and noise)
        self.P = torch.zeros(NT * F, dtype=torch.float64); self.Pb = torch.zeros(F, dtype=torch.float64)

    def add(self, d):
        y = window_vectors(LINK, d['Hls'])                               # [B,nr,nt,60]
        H = d['H']; B = H.shape[0]
        yj, hj = y.flatten(1), H.flatten(1)
        yr, hr = y.reshape(B * NR, 240), H.reshape(B * NR, NT * F)
        hl = H.reshape(B * 16, F)
        self.Jyy += (yj.T @ yj.conj()).to(torch.complex128); self.Jhy.addmm_(hj.T, yj.conj())
        self.Ryy += (yr.T @ yr.conj()).to(torch.complex128); self.Rhy.addmm_(hr.T, yr.conj())
        self.S += torch.einsum('bif,bjf->ij', H.reshape(B, 16, F), H.reshape(B, 16, F).conj()).to(torch.complex128)
        self.D.addmm_(hl.T, hl[:, J].conj())
        z = (y - apply_A(H)).reshape(B, 960)
        self.Z += (z.T @ z.conj()).to(torch.complex128)
        self.P += hr.abs().pow(2).sum(0).double(); self.Pb += hl.abs().pow(2).sum(0).double(); self.n += B

    def storage(self, rho=0.25):
        return {'joint': 16 * F * 960, 'rx': NT * F * 240, 'rx_r0.25': int(rho * NT * F) * 240,
                'kron': F * 420 + 960 * 960 + 256, 'kron_r0.25': int(rho * F) * 420 + 960 * 960 + 256,
                'kron_d': F * 420 + 960 * 960 + 256, 'kron_z': F * 420 + 960 * 960 + 256,
                'kron_z_r0.25': int(rho * F) * 420 + 960 * 960 + 256}

    def solve(self, rho=0.25):
        """Yields (name, W, kept output rows or None) one estimator at a time (memory)."""
        n = self.n; c64 = torch.complex64
        Jyy, Ryy = self.Jyy / n, self.Ryy / (NR * n)
        self.iJ, self.iR = ridge_inv(Jyy), ridge_inv(Ryy)
        W = (self.Jhy / n) @ self.iJ.to(c64)
        yield 'joint', W, None
        del W
        W = (self.Rhy / (NR * n)) @ self.iR.to(c64)
        yield 'rx', W, None
        yield 'rx_r0.25', W, self.P.argsort(descending=True)[:int(rho * NT * F)].sort().values
        del W
        # Kronecker: R_hy[(i,a),(r,t,w)] = sum_t' S[i, r t'] D[a, j(w, t - t')] / tr(S)
        S, D = (self.S / n).to(c64), self.D / (16 * n)
        c = torch.trace(S).real / 16          # S0 (x) D_avg = tr(S0) / 16 * (S (x) D) when D is averaged over the 16 links
        Rk = torch.zeros(16, F, NR, NT, 60, dtype=c64)
        for r in range(NR):
            for t in range(NT):
                for tp in range(NT):
                    Rk[:, :, r, t] += S[:, r * NT + tp][:, None, None] * D[:, jcol(t - tp)][None]
        Rk = (Rk / c).reshape(16 * F, 960)
        W = Rk @ self.iJ.to(c64)
        yield 'kron', W, None
        kb = self.Pb.argsort(descending=True)[:int(rho * F)].sort().values
        yield 'kron_r0.25', W, (torch.arange(16)[:, None] * F + kb[None]).flatten()
        del W
        # fully structured: A R_h A^H from the rows of Rk, diagonal interference from the empirical moment
        Rk5 = Rk.reshape(NR, NT, F, 960)
        Ay = torch.zeros(NR, NT, 60, 960, dtype=torch.complex128)
        for t in range(NT):
            for tp in range(NT):
                Ay[:, t] += Rk5[:, tp][:, J][:, jcol(t - tp)].to(torch.complex128)
        Ay = Ay.reshape(960, 960)
        Ay = (Ay + Ay.conj().T) / 2
        z = (torch.diagonal(Jyy) - torch.diagonal(Ay)).real.clamp_min(0)
        W = Rk @ ridge_inv(Ay + torch.diag(z).to(Ay.dtype)).to(c64)
        yield 'kron_d', W, None
        del W
        # Kronecker channel moment with the empirical interference moment: R_yy = A R_h A^H + R_zz
        W = Rk @ ridge_inv(Ay + self.Z / n).to(c64)
        del Rk, Rk5
        yield 'kron_z', W, None
        yield 'kron_z_r0.25', W, (torch.arange(16)[:, None] * F + kb[None]).flatten()


def score(W, keep, kind, y, H):
    """Per-frame normalized error of one anchor on frames y [B,nr,nt,60], H [B,...]."""
    B = H.shape[0]
    if kind.startswith('rx'):
        h = (y.reshape(B * NR, 240) @ W.T)
        if keep is not None:
            m = torch.zeros(h.shape[1], dtype=torch.bool); m[keep] = True; h = h * m
        h = h.reshape(B, -1)
    else:
        h = y.flatten(1) @ W.T
        if keep is not None:
            m = torch.zeros(h.shape[1], dtype=torch.bool); m[keep] = True; h = h * m
    hh = H.flatten(1)
    return (h - hh).abs().pow(2).sum(1) / hh.abs().pow(2).sum(1)


def boot_db(a, b, B=2000):
    g = torch.Generator().manual_seed(0); n = len(a); s = []
    for _ in range(B):
        i = torch.randint(0, n, (n,), generator=g); s.append(10 * math.log10(a[i].mean().item() / b[i].mean().item()))
    s = torch.tensor(s)
    return [10 * math.log10(a.mean().item() / b.mean().item()), s.quantile(0.025).item(), s.quantile(0.975).item()]


def main():
    global LINK
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=ROOT); p.add_argument('--out', required=True)
    p.add_argument('--snr', type=float, default=20.0)
    p.add_argument('--ns', default='1024,2048,4096,8192,16384,32768,65536,131072,262144')
    p.add_argument('--nte', type=int, default=512); p.add_argument('--ndeff', type=int, default=4096)
    p.add_argument('--threads', type=int, default=14)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    LINK = Link(layout=get_layout('std'))
    P_ = os.path.join(a.root, 'paths')
    tr = Scenario(PathBank(P_, TRAIN_CITIES, 'train', device='cpu'), LINK)
    te = {'test': Scenario(PathBank(P_, TRAIN_CITIES, 'test', device='cpu'), LINK),
          'unseen': Scenario(PathBank(P_, UNSEEN_CITIES, 'all', device='cpu'), LINK)}
    t0 = time.time()
    ev = {}
    for sp, sc in te.items():
        ys, Hs = [], []
        for d in frames(sc, sp, a.snr, 0, a.nte // 64):
            ys.append(window_vectors(LINK, d['Hls'])); Hs.append(d['H'])
        ev[sp] = (torch.cat(ys), torch.cat(Hs))
    # check of A: (i) exact on pilot-only, noise-free frames; (ii) y - A h is uncorrelated with h on 1024 frames
    d = next(frames(tr, 'acheck', a.snr, 0, 1))
    Xp = torch.zeros(64, NT, N, M, dtype=torch.complex64)
    for t in range(NT):
        Xp[:, t, LINK.layout.kp % N, (LINK.layout.lp + t * LINK.layout.dl) % M] = math.sqrt(LINK.layout.Ep)
    Yp = torch.fft.ifft2(torch.einsum('brtkl,btkl->brkl', torch.fft.fft2(d['H']), torch.fft.fft2(Xp)))
    yp = window_vectors(LINK, LINK.ls(Yp))
    exact = ((yp - apply_A(d['H'])).abs().pow(2).sum() / yp.abs().pow(2).sum()).item()
    Czh = Cyh = 0; zp = yp2 = 0.0
    for d in frames(tr, 'acheck', a.snr, 0, 16):
        y = window_vectors(LINK, d['Hls']); z = (y - apply_A(d['H'])).reshape(64, -1)
        hJ = d['H'].flatten(-2)[..., J].reshape(64, -1)
        Czh = Czh + z.T @ hJ.conj(); Cyh = Cyh + y.reshape(64, -1).T @ hJ.conj()
        zp += z.abs().pow(2).mean().item(); yp2 += y.abs().pow(2).mean().item()
    res = dict(snr=a.snr, nte=a.nte, acheck=dict(pilot_only_rel_err=exact, z_over_y_power=zp / yp2,
                                                 cross_rel_1024=(Czh.norm() / Cyh.norm()).item(),
                                                 noise_var_per_bin=10 ** (-a.snr / 10) / LINK.layout.Ep, z_var_per_bin=zp / 16), n={})
    print('A check', res['acheck'], f'{time.time() - t0:.0f}s', flush=True)
    acc = Acc(); ns = [int(x) for x in a.ns.split(',')]; b = 0
    keepW = {}
    for n in ns:
        for d in frames(tr, 'train', a.snr, b, n // 64):
            acc.add(d)
        b = n // 64
        R = res['n'][str(n)] = dict(storage=acc.storage())
        e = {sp: {} for sp in ev}
        for k, W, kp in acc.solve():
            for sp, (y, H) in ev.items():
                e[sp][k] = torch.cat([score(W, kp, k, y[i:i + 128], H[i:i + 128]) for i in range(0, len(H), 128)])
            if n == ns[-1] and k in ('joint', 'rx'):
                keepW[k] = W          # the W_inf proxy for the effective dimensions
            del W
        for sp in ev:
            R[sp] = {k: 10 * math.log10(v.mean().item()) for k, v in e[sp].items()}
            R[sp + '_vs_rx'] = {k: boot_db(v, e[sp]['rx']) for k, v in e[sp].items() if k != 'rx'}
            R[sp + '_vs_joint'] = {k: boot_db(v, e[sp]['joint']) for k, v in e[sp].items() if k != 'joint'}
            R[sp + '_kron_z_r_vs_rx_r'] = boot_db(e[sp]['kron_z_r0.25'], e[sp]['rx_r0.25'])
        print(n, {sp: {k: round(v, 3) for k, v in R[sp].items()} for sp in ev}, f'{time.time() - t0:.0f}s', flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)
    iJ, iR = acc.iJ, acc.iR
    Ws = {k: (v, None) for k, v in keepW.items()}
    # effective dimensions at the largest n (W_inf proxy) on separate training-city frames
    WJ, WR = Ws['joint'][0], Ws['rx'][0]
    iJ64, iR64 = iJ.to(torch.complex64), iR.to(torch.complex64)
    sJ = dict(eq=0.0, e=0.0); sR = dict(num=0.0, e=0.0)
    for d in frames(tr, 'deff', a.snr, 0, a.ndeff // 64):
        y = window_vectors(LINK, d['Hls']); B = y.shape[0]
        yj = y.flatten(1); ej = d['H'].flatten(1) - yj @ WJ.T
        q = ((yj.conj() @ iJ64) * yj).sum(1).real                      # y^H R^-1 y
        ee = ej.abs().pow(2).sum(1)
        sJ['eq'] += (ee * q).sum().item(); sJ['e'] += ee.sum().item()
        yr = y.reshape(B, NR, 240); er = d['H'].reshape(B, NR, NT * F) - yr @ WR.T
        A_ = yr.conj() @ iR64 @ yr.transpose(1, 2)                     # [B,r,r'] = y_r^H R^-1 y_r'
        Bm = er.conj() @ er.transpose(1, 2)                            # [B,r',r] = e_r'^H e_r
        sR['num'] += torch.einsum('bij,bji->', A_, Bm).real.item(); sR['e'] += er.abs().pow(2).sum().item()
    res['deff'] = dict(joint=sJ['eq'] / sJ['e'], rx=sR['num'] / (NR * sR['e']), d_joint=960, d_rx=240, n_inf_proxy=ns[-1],
                       nframes=a.ndeff)
    print('deff', res['deff'], f'{time.time() - t0:.0f}s', flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
