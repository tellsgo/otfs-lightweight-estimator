"""P2 round 5 (CPU): does masking the guard-region SOMP to the pilot windows cause its high-SNR floor?  On the frames of
p2_r4 (same seeds), guard-region SOMP (8 paths, stopping factor 1.2) returned inside the windows only (default) or with
its atoms evaluated on the whole grid, and the window floor: NMSE of the true channel masked to the windows, the best any
window-only estimator can reach.
  python p2_r5_cpu.py OUT.json"""
import json, math, os, sys, zlib, torch
from otfs5.baselines import GSOMP
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db
dev = os.environ.get('OTFS_DEV', 'cuda'); torch.set_num_threads(int(os.environ.get('OTFS_THREADS', '16')))
P = '__OTFS_ROOT__/paths'; OUT = sys.argv[1]
link = Link(layout=get_layout('std'))
scens = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link), 'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link)}
somp = {'somp_window': GSOMP(link, device=dev), 'somp_full': GSOMP(link, window_only=False, device=dev)}
wm = link.window_mask(dev)
res = {}
with torch.no_grad():
    for snr in (10.0, 20.0):
        for sp, scen in scens.items():
            e = {}
            for b in range(512 // 64):
                g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((sp, snr, b)).encode()) % (2**31))
                d = scen.draw(64, g, snr=snr)
                for k, m in somp.items():
                    e.setdefault(k, []).append(nmse_db(m(d['Y'], d['snr_db']), d['H'])[1].cpu())
                e.setdefault('window_floor', []).append(nmse_db(d['H'] * wm[None, None], d['H'])[1].cpu())
            res[f'{sp}_snr{snr:g}'] = {k: 10 * math.log10(torch.cat(v).mean().item()) for k, v in e.items()}
            print(sp, snr, {k: round(v, 2) for k, v in res[f'{sp}_snr{snr:g}'].items()}, flush=True)
            json.dump(res, open(OUT, 'w'), indent=1)
