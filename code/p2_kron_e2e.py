"""End-to-end CPU latency of every estimator of the operating-point table, the two Kronecker rows included, re-measured
in one run so that the whole column shares one condition, measured as p2_e2e.py measures it: one frame, anchor product and placement on
the grid, network and final sum, random anchor weights of the right size, median of 60 timed calls after 5 warm-up calls, best of 1, 4 and
10 threads, single precision.  The networks have random weights of the C=32/16/8 architectures (time does not depend
on them).
  python p2_kron_e2e.py ../results/v22/p2_kron_e2e_cpu.json
"""
import json
import os
import statistics
import sys
import time

import torch

from otfs5.diffusion import build_unet, net_call

N, M, W, F = 64, 128, 60, 64 * 128
torch.manual_seed(0)
DK = torch.arange(-7, 8); DL = torch.arange(0, 4)
jcol = lambda d: ((DK[:, None] + 7) * 28 + (4 * d + DL[None, :] + 12)).flatten()
IDX = [jcol(d) for d in range(-3, 4)]


def anchor_rx(keep=0.25):
    n_out = int(keep * 4 * F); idx = torch.randperm(4 * F)[:n_out]
    Wr, Wi = torch.randn(n_out, 4 * W), torch.randn(n_out, 4 * W)
    y = (torch.randn(4, 4 * W), torch.randn(4, 4 * W))

    def f():
        re = torch.zeros(4, 4 * F); im = torch.zeros(4, 4 * F)
        re[:, idx] = (y[0] @ Wr.T) - (y[1] @ Wi.T); im[:, idx] = (y[1] @ Wr.T) + (y[0] @ Wi.T)
        return re.reshape(4, 4, N, M), im.reshape(4, 4, N, M)
    return f


def anchor_kron(keep=0.25):
    kb = torch.randperm(F)[:int(keep * F)]
    c = lambda *s: torch.randn(*s, dtype=torch.complex64)
    Ri, S, D, y = c(960, 960), c(16, 16), c(len(kb), 420), c(960)

    def f():
        v = (Ri @ y).reshape(4, 4, W)
        u = torch.zeros(4, 4, 420, dtype=torch.complex64)
        for t in range(4):
            for tp in range(4):
                u[:, tp].index_add_(1, IDX[t - tp + 3], v[:, t])
        h = torch.zeros(16, F, dtype=torch.complex64)
        h[:, kb] = (S @ u.reshape(16, 420)) @ D.T
        return h.real.reshape(4, 4, N, M), h.imag.reshape(4, 4, N, M)
    return f


def anchor_joint():
    Wr, Wi = torch.randn(16 * F, 16 * W), torch.randn(16 * F, 16 * W)
    y = (torch.randn(16 * W), torch.randn(16 * W))

    def f():
        return (Wr @ y[0] - Wi @ y[1]).reshape(4, 4, N, M), (Wr @ y[1] + Wi @ y[0]).reshape(4, 4, N, M)
    return f


@torch.no_grad()
def main():
    nets = {c: build_unet(c, (1, 2, 4), ()).eval() for c in (32, 16, 8)}
    t = torch.zeros(1, dtype=torch.long); s = torch.full((1,), 10.0)
    import os as _os
    res = dict(machine='Apple M5 laptop, PyTorch ' + torch.__version__ + ', one run', torch=torch.__version__, loadavg_before=_os.getloadavg())
    aj, ar, ak = anchor_joint(), anchor_rx(), anchor_kron()
    for name, fa, c in [('joint+C32', aj, 32), ('joint+C16', aj, 16), ('joint+C8', aj, 8), ('rx0.25', ar, None),
                        ('rx0.25+C16', ar, 16), ('rx0.25+C8', ar, 8), ('kron0.25', ak, None), ('kron0.25+C16', ak, 16)]:
        net = nets.get(c); use = c is not None
        def f():
            re, im = fa()
            x = torch.cat([re, im], 0)[None]                       # [1, 8, 4, N, M]
            if use:
                x = x + net_call(net, x, t, s)
            return x
        out = {}
        for th in (1, 4, 10):
            torch.set_num_threads(th)
            for _ in range(5):
                f()
            ts = []
            for _ in range(60):
                t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
            out[str(th)] = 1e3 * statistics.median(ts)
        out['best_ms'] = min(out[k] for k in ('1', '4', '10'))
        res[name] = out
        print(name, {k: round(v, 2) for k, v in out.items()}, flush=True)
    res['loadavg_after'] = _os.getloadavg()
    json.dump(res, open(sys.argv[1], 'w'), indent=1)


if __name__ == '__main__':
    main()
