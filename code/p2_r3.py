"""P2 round 3.
(1) Accuracy of the diffusion teacher used for distillation: mean of four one-step trailing estimates (1t:4) of diffA_std,
    on the frames of Table I (evaluate.py seeds), with the C = 32 regression network for comparison.
(2) Pooling control with the scene count held fixed: one shared per-Rx map from all n training frames but only one receive
    antenna per frame (antenna b*64+i mod 4), so it sees n observation pairs from n independent frames, as each of the four
    separate maps does.  Same frames and statistics code as p2_factor.py.
(3) Training-free OTFS estimators (threshold, guard-region SOMP) on the 512 frames of Tables II and IV.
(4) Paired comparison of the complete estimators Joint + C32 and Per-Rx(rho = 0.25) + C16 on the frames of Table V
    (1024 per point), with a frame bootstrap interval of the NMSE difference.
  python p2_r3.py OUT.json"""
import os
import json, math, sys, zlib, torch
from otfs5.anchor import AnchorBank, make_anchor
from otfs5.baselines import GSOMP, threshold_estimator, window_vectors
from otfs5.diffusion import alphas_for, ddim_sample, regress
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db
dev = os.environ.get('OTFS_DEV', 'cuda'); PATHS = '__OTFS_ROOT__/paths'; R = '__OTFS_ROOT__/runs_v22'; OUT = sys.argv[1]
link = Link(layout=get_layout('std'))
scens = {'test': Scenario(PathBank(PATHS, TRAIN_CITIES, 'test', device=dev), link),
         'unseen': Scenario(PathBank(PATHS, UNSEEN_CITIES, 'all', device=dev), link)}
res = {}

def boot_db(a, b, n=2000):
    g = torch.Generator().manual_seed(0); N = len(a); s = []
    for _ in range(n):
        i = torch.randint(0, N, (N,), generator=g); s.append(10 * math.log10(a[i].mean().item() / b[i].mean().item()))
    s = torch.tensor(s); return [10 * math.log10(a.mean().item() / b.mean().item()), s.quantile(0.025).item(), s.quantile(0.975).item()]

def ev_frames(sp, snr, b):                     # the frame seeds of otfs5.evaluate (Tables I and V)
    g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((sp, 'snr', snr, None, b)).encode()) % (2**31))
    return scens[sp].draw(64, g, snr=snr)

with torch.no_grad():
    # (1) teacher and (4) complete estimators
    anc = AnchorBank(link, 'std', snrs=(0.0, 10.0, 20.0))
    dn, dsc, dcfg = load_net(f'{R}/diffA_std/best.pt'); ab = alphas_for(dcfg.get('schedule', 'cosine')).to(dev)
    r32 = load_net(f'{R}/regA_std/best.pt'); rx16 = load_net(f'{R}/{os.environ.get("P2_RX16", "rx_mc16")}/best.pt')
    arx = make_anchor('rx0.25', link, 'std', snrs=(10.0, 20.0))
    out = res.setdefault('teacher_and_operating_point', {})
    for sp in scens:
        for snr in (0.0, 10.0, 20.0):
            e = {k: [] for k in ('teacher4', 'diff1', 'reg32', 'joint_c32', 'rx_c16')}
            for b in range(1024 // 64):
                d = ev_frames(sp, float(snr), b); A = anc(d['Hls'], d['snr_db'])
                gm = torch.Generator(device=dev); gm.manual_seed(1000 + b)
                samples = [ddim_sample(dn, A, d['snr_db'], dsc, ab, gen=gm, t_start=[999], pred=dcfg.get('pred', 'v')) for _ in range(4)]
                e['teacher4'].append(nmse_db(sum(samples) / 4, d['H'])[1]); e['diff1'].append(nmse_db(samples[0], d['H'])[1])
                Hr = regress(r32[0], A, d['snr_db'], r32[1]); e['reg32'].append(nmse_db(Hr, d['H'])[1]); e['joint_c32'].append(nmse_db(Hr, d['H'])[1])
                if snr > 0:
                    Ax = arx(d['Hls'], d['snr_db']); e['rx_c16'].append(nmse_db(regress(rx16[0], Ax, d['snr_db'], rx16[1]), d['H'])[1])
            e = {k: torch.cat(v).double().cpu() for k, v in e.items() if v}
            o = out.setdefault(f'{sp}_snr{snr:g}', {})
            o['nmse_db'] = {k: 10 * math.log10(v.mean().item()) for k, v in e.items()}
            if 'rx_c16' in e:
                o['rx_c16-joint_c32_db'] = boot_db(e['rx_c16'], e['joint_c32'])
            o['teacher4-reg32_db'] = boot_db(e['teacher4'], e['reg32'])
            print(sp, snr, {k: round(v, 2) for k, v in o['nmse_db'].items()}, o.get('rx_c16-joint_c32_db'), flush=True)
    del anc, arx; torch.cuda.empty_cache()
    json.dump(res, open(OUT, 'w'), indent=1)

    # (2) pooling control and (3) training-free estimators, frames and statistics of p2_factor.py
    tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=dev), link)
    gsomp = GSOMP(link)
    def solve(Ryy, Rhy, ridge):
        I = torch.eye(Ryy.shape[-1], device=Ryy.device, dtype=Ryy.dtype)
        Rr = Ryy + ridge * (torch.diagonal(Ryy, dim1=-2, dim2=-1).real.mean(-1)[..., None, None]) * I
        return Rhy.to(torch.complex64) @ torch.linalg.inv(Rr).to(torch.complex64)
    for snr in (10.0, 20.0):
        g = torch.Generator(device=dev); g.manual_seed(7)
        Rs = [0, 0]; R1 = [0, 0]; Rsep = [0, 0]; n = 0
        for b in range(16384 // 64):
            d = tr.draw(64, g, snr=snr)
            y = window_vectors(link, d['Hls']); H = d['H'].flatten(-2); B, nr, nt, W = y.shape
            yr, hr = y.reshape(B, nr, nt * W), H.reshape(B, nr, -1)
            Cyy = torch.einsum('bri,brj->rij', yr, yr.conj()).to(torch.complex128); Chy = torch.einsum('bri,brj->rij', hr, yr.conj()).to(torch.complex128)
            Rsep[0] = Rsep[0] + Cyy; Rsep[1] = Rsep[1] + Chy; Rs[0] = Rs[0] + Cyy.sum(0); Rs[1] = Rs[1] + Chy.sum(0)
            sel = torch.nn.functional.one_hot((b * 64 + torch.arange(B, device=dev)) % nr, nr).to(yr.dtype)       # one antenna per frame
            R1[0] = R1[0] + torch.einsum('br,bri,brj->ij', sel, yr, yr.conj()).to(torch.complex128)
            R1[1] = R1[1] + torch.einsum('br,bri,brj->ij', sel, hr, yr.conj()).to(torch.complex128)
            n += B
        Rs = [x / (4 * n) for x in Rs]; R1 = [x / n for x in R1]; Rsep = [x / n for x in Rsep]
        maps = {'rxblk_shared': solve(Rs[0], Rs[1], 1e-6), 'rxblk_shared_1ant': solve(R1[0], R1[1], 1e-6), 'rxblk_sep': solve(Rsep[0], Rsep[1], 1e-4)}
        o = res.setdefault(f'pool_snr{snr:g}', {})
        for sp, scen in scens.items():
            e = {k: [] for k in list(maps) + ['thr', 'gsomp']}
            for b in range(512 // 64):
                gg = torch.Generator(device=dev); gg.manual_seed(zlib.crc32(repr((sp, snr, b)).encode()) % (2**31))
                d = scen.draw(64, gg, snr=snr); y = window_vectors(link, d['Hls']); B, nr, nt, W = y.shape; sh = d['Hls'].shape
                for k, Wm in maps.items():
                    Ha = (y.reshape(B * nr, -1) @ Wm.T).view(sh) if k != 'rxblk_sep' else torch.einsum('bri,rfi->brf', y.reshape(B, nr, -1), Wm).view(sh)
                    e[k].append(nmse_db(Ha, d['H'])[1])
                e['thr'].append(nmse_db(threshold_estimator(link, d['Hls'], d['snr_db']), d['H'])[1])
                e['gsomp'].append(nmse_db(gsomp(d['Y'], d['snr_db']), d['H'])[1])
            e = {k: torch.cat(v).double().cpu() for k, v in e.items()}
            o[sp] = {'nmse_db': {k: 10 * math.log10(v.mean().item()) for k, v in e.items()},
                     'vs_sep_db': {k: boot_db(e[k], e['rxblk_sep']) for k in ('rxblk_shared', 'rxblk_shared_1ant')}}
            print('pool', snr, sp, {k: round(v, 2) for k, v in o[sp]['nmse_db'].items()}, o[sp]['vs_sep_db'], flush=True)
        json.dump(res, open(OUT, 'w'), indent=1)
