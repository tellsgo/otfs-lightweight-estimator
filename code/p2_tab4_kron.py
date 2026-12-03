"""Table II, Kronecker anchor row: the consistent Kronecker LMMSE anchor against the shared per-receive-antenna anchor,
anchors alone, on the 512 frames of p2_anchor_struct.py (same training stream: generator seed 7, 16,384 frames per
SNR, same evaluation seeds), single precision, 10 and 20 dB, test cities and New York.

The Kronecker anchor models the channel second moment as separable between the 16 links and the delay-Doppler bins,
R_h ~ S (x) D, so R_hy = R_h A^H with A the known pilot-window operator (window t of receive antenna r reads
sum_t' h_rt'[k, 4(t - t') + l]), and R_yy = A R_h A^H + R_zz with R_zz the sample moment of the data leakage and noise
z = y - A h.  It is applied in factored form: v = R_yy^-1 y, gather A^H v onto the 420 bins of every link, mix the
links with S, multiply by the 420 columns of D.  Weights per SNR: 8,192 x 420 + 960 x 960 + 16 x 16 complex.

  python p2_tab4_kron.py --out ../results/v22/p2_kron_tab4.json
"""
import argparse
import json
import math
import os
import zlib

import torch

from otfs5.baselines import window_vectors
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario

PATHS = '__OTFS_ROOT__/paths'
CACHE = '__OTFS_ROOT__/lmmse_v22/p2_kron'
NR = NT = 4; N, M = 64, 128; F = N * M; KMAX, LMAX = 7, 3
DK = torch.arange(-KMAX, KMAX + 1); DL = torch.arange(0, LMAX + 1); LJ = torch.arange(-12, 16)
J = ((DK[:, None] % N) * M + (LJ[None, :] % M)).flatten()       # window bins and their shifts by up to 3 pilot spacings


def jcol(delta):
    """Columns of J that window bin (k, l) reads for a pilot offset delta = t - t'."""
    return ((DK[:, None] + KMAX) * 28 + (4 * delta + DL[None, :] + 12)).flatten()


def solve(Ryy, Rhy, ridge=1e-6):                                # as in p2_anchor_struct.py
    Ryy = Ryy + ridge * torch.trace(Ryy).real / Ryy.shape[0] * torch.eye(Ryy.shape[0], device=Ryy.device, dtype=Ryy.dtype)
    return torch.linalg.solve(Ryy.T, Rhy.to(torch.complex128).T).T.to(torch.complex64)


class Kron:
    def __init__(self, scen, link, snr, n_stat, dev, ridge=1e-6):
        self.link, self.Jd = link, J.to(dev)
        self.cols = [jcol(d).to(dev) for d in range(-3, 4)]
        f = f'{CACHE}/kron_std_n{n_stat}_snr{snr:+.1f}.pt'
        if not os.path.exists(f):
            os.makedirs(CACHE, exist_ok=True)
            g = torch.Generator(device=dev); g.manual_seed(7)
            c128 = torch.complex128
            S = torch.zeros(16, 16, dtype=c128, device=dev); D = torch.zeros(F, 420, dtype=torch.complex64, device=dev)
            Z = torch.zeros(960, 960, dtype=c128, device=dev); n = 0
            for _ in range(n_stat // 64):
                d = scen.draw(64, g, snr=snr)
                H = d['H']; B = H.shape[0]
                hl = H.reshape(B * 16, F)
                S += torch.einsum('bif,bjf->ij', H.reshape(B, 16, F), H.reshape(B, 16, F).conj()).to(c128)
                D.addmm_(hl.T, hl[:, self.Jd].conj())
                z = (window_vectors(link, d['Hls']) - self.apply_A(H)).reshape(B, 960)
                Z += (z.T @ z.conj()).to(c128); n += B
            S, D, Z = S / n, (D / (16 * n)).to(c128), Z / n
            c = torch.trace(S).real / 16                                  # S (x) D scaled to the trace of R_h
            DJ = D[self.Jd]
            Ay = torch.zeros(NR, NT, 60, NR, NT, 60, dtype=c128, device=dev)   # A R_h A^H
            for t in range(NT):
                for t1 in range(NT):
                    for t2 in range(NT):
                        for t3 in range(NT):
                            blk = DJ[self.cols[t - t1 + 3]][:, self.cols[t2 - t3 + 3]]
                            Ay[:, t, :, :, t2, :] += S.reshape(NR, NT, NR, NT)[:, t1, :, t3][:, None, :, None] * blk[None, :, None, :]
            Ay = Ay.reshape(960, 960) / c
            R = (Ay + Ay.conj().T) / 2 + Z
            R = R + ridge * torch.trace(R).real / 960 * torch.eye(960, dtype=c128, device=dev)
            torch.save(dict(S=(S / c).to(torch.complex64).cpu(), D=D.to(torch.complex64).cpu(),
                            Rinv=torch.linalg.inv(R).to(torch.complex64).cpu()), f)
        z = torch.load(f, map_location=dev)
        self.S, self.D, self.Rinv = z['S'], z['D'], z['Rinv']

    def apply_A(self, H):
        Hf = H.flatten(-2)[..., self.Jd]
        out = torch.zeros(*H.shape[:3], 60, dtype=H.dtype, device=H.device)
        for t in range(NT):
            for tp in range(NT):
                out[:, :, t] += Hf[:, :, tp][..., self.cols[t - tp + 3]]
        return out

    def __call__(self, Hls):
        v = (window_vectors(self.link, Hls).flatten(1) @ self.Rinv.T).reshape(-1, NR, NT, 60)
        u = torch.zeros(v.shape[0], NR, NT, 420, dtype=v.dtype, device=v.device)
        for t in range(NT):
            for tp in range(NT):
                u[:, :, tp].index_add_(2, self.cols[t - tp + 3], v[:, :, t])
        return torch.einsum('il,blj->bij', self.S, u.reshape(-1, 16, 420)) @ self.D.T      # [B, 16, F]


def boot(a, b, B=2000):
    g = torch.Generator().manual_seed(0); n = len(a); s = []
    for _ in range(B):
        i = torch.randint(0, n, (n,), generator=g); s.append(10 * math.log10(a[i].mean().item() / b[i].mean().item()))
    s = torch.tensor(s)
    return [10 * math.log10(a.mean().item() / b.mean().item()), s.quantile(0.025).item(), s.quantile(0.975).item()]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=512); p.add_argument('--n_stat', type=int, default=16384)
    a = p.parse_args()
    dev = os.environ.get('OTFS_DEV', 'cuda')
    link = Link(layout=get_layout('std'))
    tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=dev), link)
    scens = {'test': Scenario(PathBank(PATHS, TRAIN_CITIES, 'test', device=dev), link),
             'unseen': Scenario(PathBank(PATHS, UNSEEN_CITIES, 'all', device=dev), link)}
    res = dict(n=a.n, n_stat=a.n_stat, weights_per_snr=dict(rx=NT * F * NT * 60, kron=F * 420 + 960 * 960 + 256))
    for snr in (10.0, 20.0):
        g = torch.Generator(device=dev); g.manual_seed(7)
        Rt = [0, 0]; n = 0
        for _ in range(a.n_stat // 64):                              # shared per-receive-antenna statistics
            d = tr.draw(64, g, snr=snr)
            y = window_vectors(link, d['Hls']); H = d['H'].flatten(-2)
            yt, ht = y.reshape(-1, y.shape[2] * y.shape[-1]), H.reshape(-1, H.shape[2] * H.shape[-1])
            Rt[0] = Rt[0] + (yt.T @ yt.conj()).to(torch.complex128); Rt[1] = Rt[1] + ht.T @ yt.conj(); n += 64
        Wrx = solve(Rt[0] / (n * 4), Rt[1] / (n * 4)); del Rt
        kron = Kron(tr, link, snr, a.n_stat, dev)
        for sp, scen in scens.items():
            e = {'rx': [], 'kron': []}
            for b in range(a.n // 64):
                g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((sp, snr, b)).encode()) % (2**31))
                d = scen.draw(64, g, snr=snr)
                y = window_vectors(link, d['Hls']); B = y.shape[0]
                hh = d['H'].flatten(1); nn = hh.abs().pow(2).sum(1)
                e['rx'].append(((y.reshape(B * NR, -1) @ Wrx.T).reshape(B, -1) - hh).abs().pow(2).sum(1).div(nn).cpu())
                e['kron'].append((kron(d['Hls']).reshape(B, -1) - hh).abs().pow(2).sum(1).div(nn).cpu())
            e = {k: torch.cat(v).double() for k, v in e.items()}
            res[f'snr{snr:g}_{sp}'] = dict(rx_nmse_db=10 * math.log10(e['rx'].mean().item()),
                                           kron_nmse_db=10 * math.log10(e['kron'].mean().item()),
                                           kron_minus_rx_db=boot(e['kron'], e['rx']))
            print(f'snr{snr:g}', sp, {k: v for k, v in res[f"snr{snr:g}_{sp}"].items()}, flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
