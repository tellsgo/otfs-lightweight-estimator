"""Consistent Kronecker LMMSE anchor.  The channel second moment is modelled as separable between the 16 links and
the delay-Doppler bins, R_h ~ S (x) D, so R_hy = R_h A^H with A the known pilot-window operator (window t of receive
antenna r reads sum_t' h_rt'[k, 4(t - t') + l]), and R_yy = A R_h A^H + R_zz with R_zz the sample moment of the data
leakage and noise z = y - A h.  Applied in factored form: v = R_yy^-1 y, gather A^H v onto 420 bins of every link, mix
the links with S, multiply by the kept rows of the 420 columns of D.
Weights per SNR: keep * 8,192 x 420 + 960 x 960 + 16 x 16 complex.  Statistics as RxAnchorBank: generator seed 7."""
import os

import torch

from .anchor import SNR_GRID
from .baselines import window_vectors
from .sim import TRAIN_CITIES, PathBank, Scenario

NR = NT = 4; N, M = 64, 128; F = N * M; KMAX, LMAX = 7, 3
DK = torch.arange(-KMAX, KMAX + 1); DL = torch.arange(0, LMAX + 1); LJ = torch.arange(-12, 16)
J = ((DK[:, None] % N) * M + (LJ[None, :] % M)).flatten()       # window bins and their shifts by up to 3 pilot spacings


def jcol(delta):
    """Columns of J that window bin (k, l) reads for a pilot offset delta = t - t'."""
    return ((DK[:, None] + KMAX) * 28 + (4 * delta + DL[None, :] + 12)).flatten()


class KronAnchorBank:
    def __init__(self, link, keep=1.0, snrs=SNR_GRID, root='__OTFS_ROOT__/lmmse_v21/kron', paths='__OTFS_ROOT__/paths',
                 device=os.environ.get('OTFS_DEV', 'cuda'), n_draws=int(os.environ.get('OTFS_ANCHOR_DRAWS', 16384)),
                 speed_range=(30.0, 500.0), ridge=1e-6, half=False):
        os.makedirs(root, exist_ok=True)
        self.link, self.snrs = link, tuple(float(s) for s in snrs)
        self.Jd = J.to(device); self.cols = [jcol(d).to(device) for d in range(-3, 4)]
        self.st = {}
        scen = None
        for s in self.snrs:
            f = f'{root}/kron_std_v{speed_range[0]:g}-{speed_range[1]:g}_n{n_draws}_snr{s:+.1f}.pt'
            if not os.path.exists(f):
                if scen is None:
                    scen = Scenario(PathBank(paths, TRAIN_CITIES, 'train', device=device), link, tuple(speed_range))
                self._fit(scen, s, n_draws, device, ridge, f)
            z = torch.load(f, map_location=device)
            if half:                       # stored in half precision, as the anchors of the tables
                q = lambda x: torch.complex(x.real.half().float(), x.imag.half().float())
                z = dict(z, S=q(z['S']), D=q(z['D']), Rinv=q(z['Rinv']))
            self.st[s] = z
        Pb = self.st[self.snrs[0]]['Pb']
        self.kb = Pb.argsort(descending=True)[:int(round(keep * F))].sort().values.to(device)

    def _apply_A(self, H):
        Hf = H.flatten(-2)[..., self.Jd]
        out = torch.zeros(*H.shape[:3], 60, dtype=H.dtype, device=H.device)
        for t in range(NT):
            for tp in range(NT):
                out[:, :, t] += Hf[:, :, tp][..., self.cols[t - tp + 3]]
        return out

    def _fit(self, scen, s, n_draws, device, ridge, f):
        g = torch.Generator(device=device); g.manual_seed(7)
        c128 = torch.complex128
        S = torch.zeros(16, 16, dtype=c128, device=device); D = torch.zeros(F, 420, dtype=torch.complex64, device=device)
        Z = torch.zeros(960, 960, dtype=c128, device=device); Pb = torch.zeros(F, dtype=torch.float64, device=device)
        n = 0
        for _ in range(n_draws // 64):
            d = scen.draw(64, g, snr=s)
            H = d['H']; B = H.shape[0]
            hl = H.reshape(B * 16, F)
            S += torch.einsum('bif,bjf->ij', H.reshape(B, 16, F), H.reshape(B, 16, F).conj()).to(c128)
            D.addmm_(hl.T, hl[:, self.Jd].conj())
            z = (window_vectors(self.link, d['Hls']) - self._apply_A(H)).reshape(B, 960)
            Z += (z.T @ z.conj()).to(c128)
            Pb += hl.abs().pow(2).sum(0).double(); n += B
        S, D, Z = S / n, (D / (16 * n)).to(c128), Z / n
        c = torch.trace(S).real / 16                                  # S (x) D scaled to the trace of R_h
        DJ = D[self.Jd]
        Ay = torch.zeros(NR, NT, 60, NR, NT, 60, dtype=c128, device=device)       # A R_h A^H
        for t in range(NT):
            for t1 in range(NT):
                for t2 in range(NT):
                    for t3 in range(NT):
                        blk = DJ[self.cols[t - t1 + 3]][:, self.cols[t2 - t3 + 3]]
                        Ay[:, t, :, :, t2, :] += S.reshape(NR, NT, NR, NT)[:, t1, :, t3][:, None, :, None] * blk[None, :, None, :]
        Ay = Ay.reshape(960, 960) / c
        R = (Ay + Ay.conj().T) / 2 + Z
        R = R + ridge * torch.trace(R).real / 960 * torch.eye(960, dtype=c128, device=device)
        torch.save(dict(S=(S / c).to(torch.complex64).cpu(), D=D.to(torch.complex64).cpu(),
                        Rinv=torch.linalg.inv(R).to(torch.complex64).cpu(), Pb=Pb.cpu(), n=n), f + '.tmp')
        os.replace(f + '.tmp', f)

    def nearest(self, snr_db):
        g = torch.tensor(self.snrs, device=snr_db.device)
        return g[(snr_db[:, None] - g[None]).abs().argmin(1)]

    def __call__(self, Hls, snr_db):
        y = window_vectors(self.link, Hls).flatten(1)
        out = torch.zeros(y.shape[0], 16, F, dtype=Hls.dtype, device=Hls.device)
        key = self.nearest(snr_db)
        for s in self.snrs:
            m = key == s
            if not m.any():
                continue
            st = self.st[s]
            v = (y[m] @ st['Rinv'].T).reshape(-1, NR, NT, 60)
            u = torch.zeros(v.shape[0], NR, NT, 420, dtype=v.dtype, device=v.device)
            for t in range(NT):
                for tp in range(NT):
                    u[:, :, tp].index_add_(2, self.cols[t - tp + 3], v[:, :, t])
            mix = torch.einsum('il,blj->bij', st['S'], u.reshape(-1, 16, 420))
            tmp = torch.zeros(mix.shape[0], 16, F, dtype=mix.dtype, device=mix.device)
            tmp[:, :, self.kb] = mix @ st['D'][self.kb].T
            out[m] = tmp
        return out.view(Hls.shape)
