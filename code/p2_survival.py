"""Survival gate for every regression-type network in runs_v22/ (CPU, Section V, Limitations).  Per network:
 probe (64 train-city frames, 0 and 20 dB, train mode, target = true residual of its own input):
   zero fraction of the output and of the last up block (|x| < 1e-3 in scaled units), inner gradient norm
   (all parameters except output_conv), correction energy f2/r2 and R2;
 gate (256 test-city frames, 0/10/20 dB, eval mode): NMSE of the network estimate minus that of its own
   baseline (the anchor it refines; C=16 output for series/boost), paired frame bootstrap 95% CI."""
import os, sys, math, json, zlib
os.environ['OTFS_DEV'] = 'cpu'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(HERE)
sys.path.insert(0, HERE)
# python p2_survival.py [NAME ...]   (OUT=../results/v22/p2_survival.json by default)
import torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('NT', 24)))
import otfs5.anchor as AN
from otfs5.diffusion import regress, net_call, to_real, to_complex
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, Link, PathBank, Scenario
_orig = AN.half_cmatmul
AN.half_cmatmul = lambda y, Wr, Wi: (y @ Wr.T) if Wi is None else _orig(y, Wr, Wi)
dev = 'cpu'; SN = (0.0, 10.0, 20.0)
link = Link(layout=get_layout('std'))
tr = Scenario(PathBank(W + '/paths', TRAIN_CITIES, 'train', device=dev), link, (30., 500.))
te = Scenario(PathBank(W + '/paths', TRAIN_CITIES, 'test', device=dev), link)
banks = {}
def bank(kind):
    if kind not in banks:
        b = AN.make_anchor(kind, link, 'std', snrs=SN, device=dev)
        if kind in ('lmmse',) or kind.startswith('rx'):
            for s in list(b.W): Wr, Wi = b.W[s]; b.W[s] = (torch.complex(Wr.float(), Wi.float()), None)
        banks[kind] = b
    return banks[kind]
S16 = load_net(W + '/runs_v22/reg_mc16/best.pt', dev)
def inputs(cfg, d):
    """(network input, baseline estimate, how the output becomes the estimate)"""
    a = cfg['anchor']
    if a == 'series':
        A = bank('lmmse')(d['Hls'], d['snr_db']); H16 = regress(S16[0], A, d['snr_db'], S16[1]); return H16, H16, 'plain'
    if 'boost' in cfg['out']:
        A = bank('lmmse')(d['Hls'], d['snr_db']); H16 = regress(S16[0], A, d['snr_db'], S16[1]); return A, H16, 'boost'
    A = bank(a)(d['Hls'], d['snr_db']); return A, A, 'plain'
def estimate(net, sc, x, base, how, snr):
    y = regress(net, x, snr, sc)
    return y if how == 'plain' else base + (y - x)
def nm(e, h): hh = h.flatten(1); return ((e.flatten(1) - hh).abs().pow(2).sum(1) / hh.abs().pow(2).sum(1)).double()
def boot(a, b, n=2000):
    g = torch.Generator().manual_seed(0); N = len(a); i = torch.randint(0, N, (n, N), generator=g)
    d = 10 * torch.log10(a[i].mean(1) / b[i].mean(1))
    return [10 * math.log10(a.mean() / b.mean()), d.quantile(0.025).item(), d.quantile(0.975).item()]
names = sys.argv[1:] or sorted(x for x in os.listdir(W + '/runs_v22') if os.path.exists(f'{W}/runs_v22/{x}/best.pt'))
out = {}
for k in names:
    net, sc, cfg = load_net(f'{W}/runs_v22/{k}/best.pt', dev)
    if cfg.get('train_mode', cfg.get('mode')) == 'diff':
        print(k, 'diffusion: skipped here (gate from main_std / p2_steps_seeds)', flush=True); continue
    R = out[k] = {'anchor': cfg['anchor'], 'C': cfg['model_channels'], 'seed': cfg['seed']}
    for s in (0.0, 20.0):                      # probe
        g = torch.Generator().manual_seed(11); d = tr.draw(64, g, snr=s)
        x, base, how = inputs(cfg, d)
        n2 = load_net(f'{W}/runs_v22/{k}/best.pt', dev)[0].train()
        rec = {}
        h = n2.up_blocks[-1].register_forward_hook(lambda m, i, o: rec.__setitem__('up', (o[0] if isinstance(o, tuple) else o).detach()))
        tgt = to_real(d['H'] - base) / sc; c = to_real(x) / sc; t = torch.zeros(64, dtype=torch.long)
        f = net_call(n2, c, t, d['snr_db']); F.mse_loss(f, tgt).backward(); h.remove()
        gi = math.sqrt(sum(q.grad.pow(2).sum().item() for nmn, q in n2.named_parameters() if q.grad is not None and 'output_conv' not in nmn))
        R[f'probe{s:g}'] = dict(zero_out=(f.detach().abs() < 1e-3).float().mean().item(), zero_up=(rec['up'].abs() < 1e-3).float().mean().item(),
                                grad_inner=gi, f2r2=(f.detach().pow(2).sum() / tgt.pow(2).sum()).item(),
                                R2=1 - ((f.detach() - tgt).pow(2).sum() / tgt.pow(2).sum()).item())
    with torch.no_grad():                      # gate
        for s in SN:
            e, b0 = [], []
            for bb in range(4):
                g = torch.Generator().manual_seed(zlib.crc32(repr(('surv', s, bb)).encode()) % (2**31)); d = te.draw(64, g, snr=s)
                x, base, how = inputs(cfg, d)
                e.append(nm(estimate(net, sc, x, base, how, d['snr_db']), d['H'])); b0.append(nm(base, d['H']))
            e, b0 = torch.cat(e), torch.cat(b0)
            R[f'gate{s:g}'] = dict(net=10 * math.log10(e.mean()), base=10 * math.log10(b0.mean()), diff=boot(e, b0))
    p0, p20 = R['probe0'], R['probe20']
    print(k, R['anchor'], 'C', R['C'], 's', R['seed'], '| zero out/up %.3f/%.3f | grad %.2e | f2r2 %.3f | R2 %.3f |' % (p20['zero_out'], p20['zero_up'], p20['grad_inner'], p20['f2r2'], p20['R2']),
          ' '.join('%gdB %+.2f[%+.2f,%+.2f]' % (s, *R[f'gate{s:g}']['diff']) for s in SN), flush=True)
    json.dump(out, open(os.environ.get('OUT', W + '/results/v22/p2_survival.json'), 'w'), indent=1)
print('SURVIVAL_DONE', flush=True)
