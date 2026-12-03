"""Does end-to-end CPU latency depend on the network weights?  Times the masked Kronecker estimator with the C=16
network under trained and random weights of the same architecture, alternating them so that drift of the machine
does not bias the comparison: 5 rounds, each 5 warm-up calls and the median of 60 timed calls, at 1, 4 and 10 threads.
  python p2_weight_timing_check.py ../runs_v22/kron_mc16/best.pt ../results/v22/p2_weight_timing_check.json
"""
import json
import os
import statistics
import sys
import time

import torch

from otfs5.diffusion import build_unet, net_call
from p2_kron_e2e import anchor_kron


@torch.no_grad()
def main():
    ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
    trained = build_unet(16, (1, 2, 4), ()); trained.load_state_dict(ck['ema']); trained.eval()
    rand = build_unet(16, (1, 2, 4), ()).eval()
    t = torch.zeros(1, dtype=torch.long); s = torch.full((1,), 10.0)
    fa = anchor_kron()
    re, im = fa(); x0 = torch.cat([re, im], 0)[None]
    x0 = x0 / x0.std()                                           # the network input is scaled by the residual scale in use

    def timed(net):
        for _ in range(5):
            net_call(net, x0, t, s)
        ts = []
        for _ in range(60):
            t0 = time.perf_counter(); r, i = fa(); x = torch.cat([r, i], 0)[None]; x = x + net_call(net, x0, t, s); ts.append(time.perf_counter() - t0)
        return 1e3 * statistics.median(ts)
    res = dict(torch=torch.__version__, checkpoint=os.path.basename(sys.argv[1]), step=ck.get('step'), loadavg_before=os.getloadavg(), rounds={})
    for th in (1, 4, 10):
        torch.set_num_threads(th)
        a, b = [], []
        for _ in range(5):
            a.append(timed(trained)); b.append(timed(rand))
        res['rounds'][str(th)] = dict(trained=a, random=b, median_trained=statistics.median(a), median_random=statistics.median(b),
                                      ratio=statistics.median(a) / statistics.median(b))
        print(th, 'trained', round(statistics.median(a), 2), 'random', round(statistics.median(b), 2), 'ratio', round(res['rounds'][str(th)]['ratio'], 4), [round(x, 1) for x in a], [round(x, 1) for x in b], flush=True)
    res['best_trained'] = min(res['rounds'][k]['median_trained'] for k in res['rounds'])
    res['best_random'] = min(res['rounds'][k]['median_random'] for k in res['rounds'])
    res['best_ratio'] = res['best_trained'] / res['best_random']
    res['loadavg_after'] = os.getloadavg()
    json.dump(res, open(sys.argv[2], 'w'), indent=1)
    print('best', res['best_trained'], res['best_random'], res['best_ratio'], 'load', res['loadavg_before'], res['loadavg_after'])


if __name__ == '__main__':
    main()
