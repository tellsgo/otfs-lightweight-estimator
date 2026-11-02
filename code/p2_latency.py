"""P2: parameters, FLOPs and latency of the refinement networks and of the LMMSE anchor.

  python p2_latency.py --out RES.json --nets name=ckpt[,name=ckpt] --device cpu|cuda [--threads 1,4] [--batch 1,64]

The anchor cost is one complex matrix-vector product per frame, W is (N_t N_r N M) x (N_t N_r |window|).
Timing: median over --reps runs after --warm warm-up runs, per frame (time / batch).
"""
import argparse
import json
import statistics
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from otfs5.diffusion import build_unet, net_call


def load_cfg(path):
    s = torch.load(path, map_location='cpu', weights_only=False)
    return s['config'], s['ema']


def build(cfg):
    cm = tuple(int(x) for x in cfg['channel_mult'].split(','))
    att = tuple(int(x) for x in cfg['attention'].split(',')) if cfg['attention'] else ()
    return build_unet(cfg['model_channels'], cm, att, num_res_blocks=cfg.get('num_res_blocks', 2))


def timeit(fn, dev, warm, reps):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        if dev == 'cuda': torch.cuda.synchronize()
        t0 = time.perf_counter(); fn()
        if dev == 'cuda': torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--nets', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', default='1')
    p.add_argument('--batch', default='1')
    p.add_argument('--warm', type=int, default=5)
    p.add_argument('--reps', type=int, default=30)
    p.add_argument('--window', type=int, default=60, help='pilot window bins per Tx-Rx pair, (2kmax+1)(lmax+1)')
    a = p.parse_args()
    dev = a.device
    res = dict(device=dev, cpu=torch.__config__.parallel_info().splitlines()[0] if dev == 'cpu' else torch.cuda.get_device_name(),
               nets={}, anchor={})
    # LMMSE anchors: joint = one (16*64*128) x (16*window) complex product per frame;
    # rx<keep> = per receive antenna (4 per frame) a (keep*4*64*128) x (4*window) product
    threads = [int(x) for x in a.threads.split(',')] if dev == 'cpu' else [0]
    batches = [int(x) for x in a.batch.split(',')]
    for name, n_out, n_in, per in (('joint', 16 * 64 * 128, 16 * a.window, 1), ('rx1', 4 * 64 * 128, 4 * a.window, 4),
                                   ('rx0.25', 64 * 128, 4 * a.window, 4)):
        r = res['anchor'][name] = dict(weights_complex=n_out * n_in, real_flops=8 * n_out * n_in * per)
        for th in threads:
            if dev == 'cpu': torch.set_num_threads(th)
            for B in batches:
                Wr = torch.randn(n_out, n_in, device=dev, dtype=torch.float16 if dev == 'cuda' else torch.float32)
                Wi = torch.randn_like(Wr)
                yr, yi = torch.randn(n_in, B * per, device=dev, dtype=Wr.dtype), torch.randn(n_in, B * per, device=dev, dtype=Wr.dtype)
                f = lambda: (Wr @ yr - Wi @ yi, Wr @ yi + Wi @ yr)
                r[f'ms_th{th}_b{B}'] = 1e3 * timeit(f, dev, a.warm, a.reps) / B
                del Wr, Wi
    for spec in a.nets.split(','):
        name, path = spec.split('=')
        cfg, sd = load_cfg(path)
        net = build(cfg); net.load_state_dict(sd); net.eval().to(dev)
        x = torch.randn(1, 8, 4, 64, 128, device=dev)
        t = torch.zeros(1, dtype=torch.long, device=dev); s = torch.full((1,), 10.0, device=dev)
        fc = FlopCounterMode(display=False)
        with fc:
            net_call(net, x, t, s)
        r = dict(params=sum(q.numel() for q in net.parameters()), flops=fc.get_total_flops(),
                 model_channels=cfg['model_channels'], mode=cfg['mode'])
        for th in threads:
            if dev == 'cpu': torch.set_num_threads(th)
            for B in batches:
                xb = torch.randn(B, 8, 4, 64, 128, device=dev)
                tb = torch.zeros(B, dtype=torch.long, device=dev); sb = torch.full((B,), 10.0, device=dev)
                if dev == 'cuda':
                    def f():
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            net_call(net, xb, tb, sb)
                else:
                    f = lambda: net_call(net, xb, tb, sb)
                r[f'ms_th{th}_b{B}'] = 1e3 * timeit(f, dev, a.warm, a.reps) / B
        res['nets'][name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    print('anchor', res['anchor'], flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
