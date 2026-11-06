"""Residual structure test of Section III (Table I of the paper).

Question: after the strongest classical estimator (the anchor), is the residual r = H - H_anchor near white
Gaussian (do not learn), or does it carry structure that a learner can predict from the input?

Three measurements on held-out frames, one verdict:
  1. kurtosis   excess kurtosis of Re/Im per bin (standardized per bin), per-bin distribution and pooled with a
                frame bootstrap 95% CI; also after dividing every frame by its residual RMS (removes the scale
                mixture across frames) and in PCA-whitened coordinates (beyond the second order the anchor uses).
  2. whiteness  spectral flatness (geometric / arithmetic mean) of the 2D DFT power of the residual grid, and of the
                per-component variances on held-out frames after whitening with the training PCA.
  3. R^2        held-out R^2 = 1 - sum|r - r_hat|^2 / sum|r|^2 of three predictors of r from the input x:
                tier 1 linear (complex ridge to the full residual, plus widely linear ridge to the PCA coefficients),
                tier 2 small MLP (two hidden layers to the PCA coefficients), tier 3 an isomorphic network whose
                prediction p_te is supplied by the caller (CPU inference of a trained checkpoint).
Verdict (coordination rule): near white Gaussian if the pooled kurtosis CI contains 0 and the best nonlinear R^2 is
at most the linear R^2 + 0.02, otherwise structured.

Input (CLI): one .pt or .npz file with
  r_tr [n_tr, D] complex   training residuals (fit tiers 1-2 and the PCA)
  x_tr [n_tr, P] complex or real   training inputs (pilot-window observations, SNR, ...)
  r_te [n_te, D] complex, x_te [n_te, P]   held-out frames (all reported numbers)
  p_te [n_te, D] complex   optional tier-3 prediction of r_te (or p_te_err [n_te], the per-frame |r_te - p_te|^2)
  grid  optional tuple, e.g. (16, 64, 128): r reshaped to [n, *grid], DFT over the last two axes
  python residual_test.py IN.pt OUT.json [--K 512] [--seed 0] [--threads 14]
Library: analyze(r_tr, x_tr, r_te, x_te, p_te=None, grid=None, **kw) -> dict.
"""
import argparse
import json
import math

import numpy as np
import torch


def _c(x):
    x = torch.as_tensor(x)
    return x if x.is_complex() else x.to(torch.complex64)


def _real(x):
    x = torch.as_tensor(x)
    return torch.cat([x.real, x.imag], -1).float() if x.is_complex() else x.float()


def _boot(stat, n, B=2000, seed=0):
    """stat(idx) over B frame resamples -> [2.5%, 97.5%]."""
    g = torch.Generator().manual_seed(seed)
    s = torch.tensor([float(stat(torch.randint(0, n, (n,), generator=g))) for _ in range(B)])
    return [s.quantile(0.025).item(), s.quantile(0.975).item()]


# ---------------------------------------------------------------- 1. kurtosis
def kurtosis(r, energy_frac=0.9, max_bins=8192, seed=0):
    """r [n, D] complex. Bins holding `energy_frac` of the residual energy (subsampled to max_bins)."""
    p = r.abs().pow(2).mean(0)
    order = p.argsort(descending=True)
    k = int((p[order].cumsum(0) / p.sum() < energy_frac).sum()) + 1
    act = order[:k]
    if k > max_bins:
        act = act[torch.randperm(k, generator=torch.Generator().manual_seed(seed))[:max_bins]]
    out = dict(active_bins=k, active_bins_used=len(act))
    for tag, z0 in (('raw', r[:, act]), ('frame_rms', (r / r.abs().pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-30))[:, act])):
        z = torch.cat([z0.real, z0.imag], 1).double()                      # [n, 2k]
        z = (z - z.mean(0)) / z.std(0).clamp_min(1e-30)
        n = z.shape[0]
        bc = 6.0 / (n + 1)                   # standardizing with the sample mean/std biases Gaussian kurtosis by -6/(n+1)
        per_bin = (z.pow(4).mean(0) - 3.0) + bc                              # excess kurtosis per bin (Re and Im)
        m2, m4 = z.pow(2).mean(1), z.pow(4).mean(1)                          # per-frame sums for the pooled statistic
        pooled = lambda i: (m4[i].mean() / m2[i].mean() ** 2 - 3.0).item() + bc
        se = math.sqrt(24.0 / n)
        out[tag] = dict(pooled=pooled(torch.arange(n)), pooled_ci=_boot(pooled, n, seed=seed),
                        per_bin_median=per_bin.median().item(),
                        per_bin_q05_q95=[per_bin.quantile(0.05).item(), per_bin.quantile(0.95).item()],
                        frac_bins_above_2se=(per_bin > 2 * se).float().mean().item(),
                        frac_bins_below_m2se=(per_bin < -2 * se).float().mean().item())
    return out


# ---------------------------------------------------------------- 2. whiteness
def flatness(v):
    v = v.double().clamp_min(1e-300)
    return (v.log().mean().exp() / v.mean()).item()


def dd_flatness(r, grid, chunk=128):
    P = 0
    for i in range(0, r.shape[0], chunk):                                    # chunked over frames (memory)
        P = P + torch.fft.fft2(r[i:i + chunk].reshape(-1, *grid)).abs().pow(2).sum(0)
    P = P.reshape(-1, *P.shape[-2:]).mean(0)                                 # mean over leading axes (links)
    return flatness(P.flatten())


# ---------------------------------------------------------------- PCA
def pca(r, K, iters=3, seed=0):
    """Top-K principal directions U [D, K] (orthonormal) of the uncentred second moment of r [n, D]."""
    g = torch.Generator().manual_seed(seed)
    n, D = r.shape
    K = min(K, n, D)
    Om = torch.randn(D, K + 16, generator=g, dtype=torch.float32).to(r.dtype)
    Q = torch.linalg.qr(r.conj().T @ (r @ Om))[0]
    for _ in range(iters - 1):
        Q = torch.linalg.qr(r.conj().T @ (r @ Q))[0]
    B = r @ Q                                                                # [n, K+16]
    _, s, Vh = torch.linalg.svd(B, full_matrices=False)
    U = Q @ Vh.conj().T[:, :K]
    return U, (s[:K] ** 2 / n)


# ---------------------------------------------------------------- 3. predictors
def ridge_select(X, Y, Xv, Yv, lams):
    """Complex or real ridge with intercept column already in X. Returns (W, lam, val error)."""
    C = X.conj().T @ X
    b = X.conj().T @ Y
    md = torch.diagonal(C).real.mean()
    I = torch.eye(C.shape[0], dtype=C.dtype)
    best = None
    for lam in lams:
        W = torch.linalg.solve(C + lam * md * I, b)
        e = (Yv - Xv @ W).abs().pow(2).sum().item()
        if best is None or e < best[2]:
            best = (W, lam, e)
    return best


def full_linear(r_tr, x_tr, r_te, x_te, val_frac=0.1, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e6)):
    """Complex ridge x -> r over the whole residual (intercept included). Per-frame held-out errors."""
    one = lambda x: torch.cat([_c(x), torch.ones(x.shape[0], 1, dtype=torch.complex64)], 1).to(torch.complex128)
    X, Xt = one(x_tr), one(x_te)
    nv = max(1, int(val_frac * X.shape[0]))
    I = torch.eye(X.shape[1], dtype=X.dtype)
    Ca = X[:-nv].conj().T @ X[:-nv]
    As = [torch.linalg.inv(Ca + lam * torch.diagonal(Ca).real.mean() * I).to(torch.complex64) for lam in lams]
    Xa, Xv = X[:-nv].to(torch.complex64), X[-nv:].to(torch.complex64)
    ev = [0.0] * len(lams)
    for j in range(0, r_tr.shape[1], 16384):            # select the ridge on validation frames, chunked over outputs
        B = Xa.conj().T @ r_tr[:-nv, j:j + 16384]
        for i, A in enumerate(As):
            ev[i] += (r_tr[-nv:, j:j + 16384] - Xv @ (A @ B)).abs().pow(2).sum().item()
    lam = lams[int(np.argmin(ev))]
    C = X.conj().T @ X
    A = torch.linalg.inv(C + lam * torch.diagonal(C).real.mean() * I).to(torch.complex64)
    X, Xt = X.to(torch.complex64), Xt.to(torch.complex64)
    err = torch.zeros(x_te.shape[0], dtype=torch.float64)
    for j in range(0, r_tr.shape[1], 16384):
        W = A @ (X.conj().T @ r_tr[:, j:j + 16384])
        err += (r_te[:, j:j + 16384] - Xt @ W).abs().pow(2).sum(1).double()
    best = (lam,)
    return err, best[0]


def mlp_fit(Xtr, Ytr, Xte, hidden=512, epochs=300, lr=1e-3, bs=256, val_frac=0.1, patience=20, seed=0, wd=1e-4):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-8)
    ys = Ytr.std().clamp_min(1e-12)
    Xn, Xten, Yn = (Xtr - mu) / sd, (Xte - mu) / sd, Ytr / ys
    nv = max(1, int(val_frac * Xn.shape[0]))
    Xa, Ya, Xv, Yv = Xn[:-nv], Yn[:-nv], Xn[-nv:], Yn[-nv:]
    net = torch.nn.Sequential(torch.nn.Linear(Xn.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                              torch.nn.ReLU(), torch.nn.Linear(hidden, Yn.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    best, state, bad = float('inf'), None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(Xa.shape[0])
        for i in range(0, Xa.shape[0], bs):
            j = perm[i:i + bs]
            loss = (net(Xa[j]) - Ya[j]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = (net(Xv) - Yv).pow(2).mean().item()
        if v < best - 1e-6:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        return net(Xten) * ys, dict(epochs=ep + 1, val_mse_norm=best)


def r2_and_ci(err, tot, ref_err=None, seed=0):
    n = len(err)
    r2 = 1 - err.sum().item() / tot.sum().item()
    o = dict(r2=r2, ci=_boot(lambda i: 1 - err[i].sum() / tot[i].sum(), n, seed=seed))
    if ref_err is not None:      # R^2 gain over the reference predictor, with paired CI
        o['gain_over_linear'] = (ref_err.sum().item() - err.sum().item()) / tot.sum().item()
        o['gain_ci'] = _boot(lambda i: (ref_err[i].sum() - err[i].sum()) / tot[i].sum(), n, seed=seed)
    return o


def analyze(r_tr, x_tr, r_te, x_te, p_te=None, grid=None, K=512, seed=0, mlp=True, full_lin=True, log=print, p_te_err=None):
    r_tr, r_te = _c(r_tr), _c(r_te)
    n_te = r_te.shape[0]
    tot = r_te.abs().pow(2).sum(1).double()
    res = dict(n_tr=r_tr.shape[0], n_te=n_te, D=r_tr.shape[1], P=torch.as_tensor(x_tr).shape[1])
    res['kurtosis'] = kurtosis(r_te, seed=seed); log('kurtosis', {k: v for k, v in res['kurtosis'].items()})
    U, lam = pca(r_tr, K, seed=seed)
    c_tr, c_te = r_tr @ U, r_te @ U        # rows of r are frames, U holds right singular vectors: r ~ c U^H
    cap = (c_te.abs().pow(2).sum(1).double().sum() / tot.sum()).item()
    zt = c_te / lam.sqrt()                                           # whitened with the training PCA
    zr = torch.cat([zt.real, zt.imag], 1).double()
    zr = zr / zr.std(0)
    res['whiteness'] = dict(dd_flatness=dd_flatness(r_te, grid) if grid is not None else None,
                            pca_energy_captured_te=cap, pca_K=U.shape[1],
                            whitened_var_flatness_te=flatness(zt.abs().pow(2).mean(0)),
                            eig_flatness_tr=flatness(lam))
    q = zr.pow(2).mean(1)                                            # per-frame mean of squared whitened coords
    bc = 6.0 / (n_te + 1)
    res['kurtosis']['whitened'] = dict(pooled=(zr.pow(4).mean() - 3).item() + bc,
                                       pooled_ci=_boot(lambda i: (zr[i].pow(4).mean() / zr[i].pow(2).mean() ** 2 - 3).item() + bc, n_te, seed=seed),
                                       frame_energy_ratio=(q.pow(2).mean() / q.mean() ** 2).item(),
                                       frame_energy_ratio_gauss=1 + 1 / zt.shape[1])
    log('whiteness', res['whiteness'], 'whitened kurt', res['kurtosis']['whitened'])
    base_te = tot - c_te.abs().pow(2).sum(1).double()                # error floor of any PCA-space predictor
    pred = {}
    if full_lin:
        e, lamb = full_linear(r_tr, x_tr, r_te, x_te)
        pred['linear_full'] = dict(err=e, ridge=lamb)
    Xtr, Xte = _real(x_tr), _real(x_te)
    Ytr = torch.cat([c_tr.real, c_tr.imag], 1).float()
    one = lambda X: torch.cat([X, torch.ones(X.shape[0], 1)], 1).double()
    nv = max(1, int(0.1 * Xtr.shape[0]))
    W, lamb, _ = ridge_select(one(Xtr[:-nv]), Ytr[:-nv].double(), one(Xtr[-nv:]), Ytr[-nv:].double(), (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e6))
    C = one(Xtr).T @ one(Xtr)
    W = torch.linalg.solve(C + lamb * torch.diagonal(C).mean() * torch.eye(C.shape[0], dtype=C.dtype), one(Xtr).T @ Ytr.double())
    Yh = (one(Xte) @ W).float()
    k = c_te.shape[1]
    ch = torch.complex(Yh[:, :k], Yh[:, k:])
    pred['linear_pca_widely'] = dict(err=base_te + (c_te - ch).abs().pow(2).sum(1).double(), ridge=lamb)
    if mlp:
        Yh, info = mlp_fit(Xtr, Ytr, Xte, seed=seed)
        ch = torch.complex(Yh[:, :k], Yh[:, k:])
        pred['mlp_pca'] = dict(err=base_te + (c_te - ch).abs().pow(2).sum(1).double(), **info)
    if p_te is not None:
        pred['isomorphic_net'] = dict(err=(r_te - _c(p_te)).abs().pow(2).sum(1).double())
    elif p_te_err is not None:        # per-frame |r - p|^2 supplied directly (saves holding p_te in memory)
        pred['isomorphic_net'] = dict(err=torch.as_tensor(p_te_err).double())
    ref = pred['linear_full']['err'] if 'linear_full' in pred else pred['linear_pca_widely']['err']
    res['r2'] = {}
    for nm, d in pred.items():
        o = r2_and_ci(d['err'], tot, None if nm.startswith('linear') else ref, seed=seed)
        o.update({k2: v for k2, v in d.items() if k2 != 'err'})
        res['r2'][nm] = o
        log('R2', nm, {k2: v for k2, v in o.items()})
    res['r2']['pca_oracle'] = dict(r2=cap, note='upper bound of any predictor of the K PCA coefficients')
    # the zero predictor is the infinite-ridge member of the linear class, so the linear reference is at least 0
    lin = max([0.0] + [v['r2'] for n_, v in res['r2'].items() if n_.startswith('linear')])
    nonlin = max([v['r2'] for n_, v in res['r2'].items() if n_ in ('mlp_pca', 'isomorphic_net')] or [float('-inf')])
    pred_ok = nonlin <= lin + 0.02
    ci = res['kurtosis']['raw']['pooled_ci']
    gauss = ci[0] <= 0.0 <= ci[1]
    res['verdict'] = dict(kurtosis_ci_contains_0=gauss, r2_linear=lin, r2_best_nonlinear=nonlin,
                          nonlinear_gain=nonlin - lin, unpredictable=pred_ok,
                          label='near white Gaussian: do not learn' if (gauss and pred_ok) else
                          ('non-Gaussian but unpredictable by the tested predictors' if pred_ok else 'structured'))
    log('verdict', res['verdict'])
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('inp'); p.add_argument('out')
    p.add_argument('--K', type=int, default=512); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=14); p.add_argument('--no_mlp', action='store_true')
    p.add_argument('--no_full_linear', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    z = torch.load(a.inp) if a.inp.endswith('.pt') else {k: torch.as_tensor(v) for k, v in np.load(a.inp).items()}
    grid = tuple(int(g) for g in z['grid']) if 'grid' in z else None
    res = analyze(z['r_tr'], z['x_tr'], z['r_te'], z['x_te'], z.get('p_te'), grid, K=a.K, seed=a.seed,
                  mlp=not a.no_mlp, full_lin=not a.no_full_linear, p_te_err=z.get('p_te_err'))
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
