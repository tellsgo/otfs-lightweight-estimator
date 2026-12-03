"""Print the residual-test JSON (Table I) as one row per (stage, SNR, split).
  python summ_residual.py ../results/v22/p2_residual.json
"""
import json
import sys

r = json.load(open(sys.argv[1]))
f = lambda x: f'{x:.3f}'
print('key split | NMSE | kurt raw [CI] | kurt frame-rms | kurt whitened | E|z|^4/(E|z|^2)^2 | DD flat | R2 lin | R2 mlp | R2 net | label')
for k in sorted(r):
    for sp, v in r[k].items():
        K = v['kurtosis']; R = v['r2']
        nm = (f"anchor {v['nmse_anchor_db']:.2f} net {v['nmse_c32_db']:.2f}" if 'nmse_c16_db' not in v else
              f"c16 {v['nmse_c16_db']:.2f} c32 {v['nmse_c32_db']:.2f} r2(c32|c16) {v['r2_c32_on_c16_residual']:.3f}")
        print(k, sp, '|', nm, '|', f(K['raw']['pooled']), [round(x, 2) for x in K['raw']['pooled_ci']], '|', f(K['frame_rms']['pooled']),
              [round(x, 2) for x in K['frame_rms']['pooled_ci']], '|', f(K['whitened']['pooled']), '|',
              f(K['whitened']['frame_energy_ratio']), '|', f(v['whiteness']['dd_flatness']), '|',
              f(R['linear_full']['r2']), '|', f(R['mlp_pca']['r2']), '|', f(R['isomorphic_net']['r2']) if 'isomorphic_net' in R else '--',
              [round(x, 3) for x in R['isomorphic_net']['ci']] if 'isomorphic_net' in R else '', '|', v['verdict']['label'],
              '| pca cap', f(v['whiteness']['pca_energy_captured_te']))
