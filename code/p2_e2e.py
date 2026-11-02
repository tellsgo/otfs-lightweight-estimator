"""P2: end-to-end CPU latency of complete estimators (anchor product, placement on the grid, network, anchor + residual), one frame.
Anchor weights are random of the right shape (timing only); networks are the trained checkpoints."""
import json, statistics, sys, time, torch
from p2_latency import load_cfg, build
from otfs5.diffusion import net_call
N, M, W = 64, 128, 60
def anchor_joint():
    Wr, Wi = torch.randn(16 * N * M, 16 * W), torch.randn(16 * N * M, 16 * W)
    def f(y):                                         # y [16W] complex as two real vectors
        return Wr @ y[0] - Wi @ y[1], Wr @ y[1] + Wi @ y[0]
    return f, (torch.randn(16 * W), torch.randn(16 * W))
def anchor_rx(keep=0.25):
    n_out = int(keep * 4 * N * M); idx = torch.randperm(4 * N * M)[:n_out]
    Wr, Wi = torch.randn(n_out, 4 * W), torch.randn(n_out, 4 * W)
    def f(y):                                         # y: 4 receive antennas x [4W]
        re = torch.zeros(4, 4 * N * M); im = torch.zeros(4, 4 * N * M)
        re[:, idx] = (y[0] @ Wr.T) - (y[1] @ Wi.T); im[:, idx] = (y[1] @ Wr.T) + (y[0] @ Wi.T)
        return re, im
    return f, (torch.randn(4, 4 * W), torch.randn(4, 4 * W))
@torch.no_grad()
def main():
    ck = dict(a.split('=') for a in sys.argv[2].split(','))
    nets = {}
    for k, p in ck.items():
        cfg, sd = load_cfg(p); n = build(cfg); n.load_state_dict(sd); nets[k] = n.eval()
    anchors = {'joint': anchor_joint(), 'rx0.25': anchor_rx(0.25)}
    t = torch.zeros(1, dtype=torch.long); s = torch.full((1,), 10.0); res = {}
    for an, net in [('joint', 'mc32'), ('joint', 'mc16'), ('joint', 'mc8'), ('rx0.25', 'mc16'), ('rx0.25', 'mc8'), ('rx0.25', None)]:
        fa, y = anchors[an]
        def f():
            re, im = fa(y)
            x = torch.cat([re.reshape(4, 4, N, M), im.reshape(4, 4, N, M)], 0)[None]   # [1,8,4,N,M]
            if net: x = x + net_call(nets[net], x, t, s)          # final estimate = anchor + residual
            return x
        out = {}
        for th in (1, 4, 10):
            torch.set_num_threads(th)
            for _ in range(5): f()
            ts = []
            for _ in range(60):
                t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
            out[f'ms_th{th}'] = 1e3 * statistics.median(ts)
        out['ms_best'] = min(out.values()); res[f'{an}+{net}'] = out
        print(an, net, {k: round(v, 2) for k, v in out.items()}, flush=True)
    json.dump(res, open(sys.argv[1], 'w'), indent=1)
main()
