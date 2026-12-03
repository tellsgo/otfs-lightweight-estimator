"""Training criterion of the paper (Section V, Limitations; fixed after the first failures had been seen, judged on the
training loss alone).  For every run in runs_v22/ with a train.log:

  plateau exit  the first logged step at which the mean of three consecutive logged losses falls below 0.85 times the
                mean of the first three logged losses
  F1            fail if there is no plateau exit within the first quarter of the training steps
  F2            fail if the final loss, the mean of the last ten logged losses, exceeds by more than 20% the median of the
                final losses of all runs whose configuration differs only in the seed (and the output folder);
                runs without such siblings are judged by F1 alone

  python pipeline/judge_runs.py --runs runs_v22 --out results/v22/judge_runs.json
"""
import argparse, json, os, re, statistics

SKIP = ('seed', 'out', 'scale', 'params', 'overhead')


def losses(path):
    st, ls = [], []
    for line in open(path):
        m = re.match(r'step (\d+) loss ([0-9.eE+-]+)', line)
        if m:
            st.append(int(m.group(1))); ls.append(float(m.group(2)))
    return st, ls


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default='runs_v22'); p.add_argument('--out', required=True)
    a = p.parse_args()
    runs = {}
    for name in sorted(os.listdir(a.runs)):
        log, cfg = os.path.join(a.runs, name, 'train.log'), os.path.join(a.runs, name, 'config.json')
        if not (os.path.exists(log) and os.path.exists(cfg)):
            continue
        st, ls = losses(log)
        c = json.load(open(cfg))
        if len(ls) < 13:
            continue
        l0 = sum(ls[:3]) / 3
        exit_step = next((st[i] for i in range(3, len(ls)) if sum(ls[i - 2:i + 1]) / 3 < 0.85 * l0), None)
        steps = c.get('steps', st[-1])
        runs[name] = dict(key=json.dumps({k: v for k, v in c.items() if k not in SKIP}, sort_keys=True), seed=c.get('seed'),
                          steps=steps, initial_loss=l0, plateau_exit=exit_step, final_loss=sum(ls[-10:]) / 10)
    for name, r in runs.items():
        r['F1'] = r['plateau_exit'] is None or r['plateau_exit'] > r['steps'] // 4
        sib = [q['final_loss'] for n, q in runs.items() if q['key'] == r['key']]
        r['siblings'] = len(sib) - 1
        r['F2'] = (r['final_loss'] > 1.2 * statistics.median(sib)) if len(sib) > 1 else None
        r['failed'] = bool(r['F1'] or r['F2'])
        print(f"{name:20s} exit {str(r['plateau_exit']):>6s}/{r['steps']}  final {r['final_loss']:.4f}  "
              f"F1 {'fail' if r['F1'] else 'pass'}  F2 {'-' if r['F2'] is None else ('fail' if r['F2'] else 'pass')}  "
              f"{'FAILED' if r['failed'] else 'passed'}")
    for r in runs.values():
        del r['key']
    print(f"{sum(r['failed'] for r in runs.values())} of {len(runs)} runs failed")
    json.dump(runs, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
