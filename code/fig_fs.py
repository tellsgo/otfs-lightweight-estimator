"""Fig. 2: anchor NMSE against training frames, measured and predicted.
Prediction: NMSE(n) = NMSE_inf (1 + d_eff / (n - d)), NMSE_inf fixed from the largest n, d_eff computed on frames.
  python fig_fs.py ../results/v22/p2_fs_snr20.json ../results/v22/anchor_frames.pdf
"""
import json
import math
import sys

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt

r = json.load(open(sys.argv[1]))
ns = sorted(int(k) for k in r['n'])
nmax = ns[-1]
db = lambda x: 10 * math.log10(x)
lin = lambda x: 10 ** (x / 10)
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
fig, ax = plt.subplots(figsize=(3.5, 2.5))
sty = {'joint': ('Joint', 'C0', 'o', 960, r['deff']['joint']),
       'rx': ('Shared', 'C1', 's', 240, r['deff']['rx']),
       'kron_z': ('Kronecker', 'C2', '^', None, None)}
for k, (lab, c, m, d, de) in sty.items():
    y = [r['n'][str(n)]['test'][k] for n in ns]
    ax.semilogx(ns, y, m, color=c, ms=3.5, label=lab, lw=0.8, ls='-' if d is None else 'none')
    if d is not None:
        inf = lin(y[-1]) / (1 + de / (nmax - d))
        grid = [n for n in [2 ** (i / 8) for i in range(int(8 * math.log2(1.5 * d)), int(8 * math.log2(nmax)) + 1)] if n > 1.4 * d]
        ax.semilogx(grid, [db(inf * (1 + de / (n - d))) for n in grid], '-', color=c, lw=0.9)
        inf_g = lin(y[-1]) / (1 + d / (nmax - d))    # the Gaussian prediction is fixed to the same simulated value on its own
        ax.semilogx(grid, [db(inf_g * (1 + d / (n - d))) for n in grid], ':', color=c, lw=0.9)
ax.set_xlabel('Training frames $n$')
ax.set_ylabel('NMSE (dB), 20 dB, test cities')
lo = min(r['n'][str(n)]['test'][k] for n in ns for k in sty)
ax.set_ylim(lo - 0.3, lo + 3.0)        # a 3.3 dB window above the best anchor; the joint anchor at n <= 2048 is off the scale
ax.grid(True, which='both', lw=0.3, alpha=0.5)
leg = ax.legend(loc='upper right', fontsize=6.5, frameon=False)
ax.add_artist(leg)
h1, = ax.plot([], [], 'k-', lw=0.9); h2, = ax.plot([], [], 'k:', lw=0.9)
ax.legend([h1, h2], [r'Heteroskedastic, $d_{\mathrm{eff}}$', r'Gaussian, $d_{\mathrm{eff}}=d$'],
          loc='center right', bbox_to_anchor=(1.0, 0.5), title='Prediction', title_fontsize=6.5, fontsize=6.5, frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(sys.argv[2])
