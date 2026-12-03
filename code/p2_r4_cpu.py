"""P2 round 4 (CPU): sensitivity of the two training-free baselines on 512 frames drawn on the CPU with the seed rule of Table II
(a separate set: the frames of Table II are drawn on the GPU, so the same seeds give different frames).  Threshold estimator
with c = 2, 3, 4 noise standard deviations; guard-region SOMP with at most 4, 8 or 12 paths (stopping factor 1.2) and with
stopping factor 1.0 or 1.5 (8 paths).
  python p2_r4_cpu.py OUT.json"""
import json, math, os, sys, zlib, torch
from otfs5.baselines import GSOMP, threshold_estimator
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db
dev = os.environ.get('OTFS_DEV', 'cuda'); torch.set_num_threads(int(os.environ.get('OTFS_THREADS', '16')))
P = '__OTFS_ROOT__/paths'; OUT = sys.argv[1]
link = Link(layout=get_layout('std'))
scens = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link), 'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link)}
somp = {f'somp_p{p}_t{t:g}': GSOMP(link, max_paths=p, thr=t, device=dev) for p, t in ((4, 1.2), (8, 1.2), (12, 1.2), (8, 1.0), (8, 1.5))}
res = {}
with torch.no_grad():
    for snr in (10.0, 20.0):
        for sp, scen in scens.items():
            e = {}
            for b in range(512 // 64):
                g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((sp, snr, b)).encode()) % (2**31))
                d = scen.draw(64, g, snr=snr)
                for c in (2.0, 3.0, 4.0):
                    e.setdefault(f'thr_c{c:g}', []).append(nmse_db(threshold_estimator(link, d['Hls'], d['snr_db'], c=c), d['H'])[1].cpu())
                for k, m in somp.items():
                    e.setdefault(k, []).append(nmse_db(m(d['Y'], d['snr_db']), d['H'])[1].cpu())
            res[f'{sp}_snr{snr:g}'] = {k: 10 * math.log10(torch.cat(v).mean().item()) for k, v in e.items()}
            print(sp, snr, {k: round(v, 2) for k, v in res[f'{sp}_snr{snr:g}'].items()}, flush=True)
            json.dump(res, open(OUT, 'w'), indent=1)
