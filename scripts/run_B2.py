"""Paper B2 driver (recalibrated, time-to-tail). See PLAN.md B2 addendum. Resumable."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.runner import run_assoc_job, pool_map, load
from src.optimizers import B_ARMS

R = 'results/B2'
os.makedirs(R, exist_ok=True)
CONFIGS = {'G5': ('gauss', 1024, 1.0, 4000), 'G1': ('gauss', 256, 1.0, 2000), 'G3': ('gauss', 256, 1.5, 2000)}


def geo(lo, k=8):
    return [float(f'{lo * 2 ** i:.6g}') for i in range(k)]


def grid(a):
    return geo(0.5) if a == 'sgd' else geo(0.0032) if a == 'adam' else geo(0.01)


def job(phase, c, a, lrs, seeds, data_seed):
    kind, N, alpha, T = CONFIGS[c]
    LR, SD = [], []
    for lr in lrs:
        for s in seeds:
            LR.append(lr); SD.append(s)
    os.makedirs(f'{R}/{phase}', exist_ok=True)
    return dict(out=f'{R}/{phase}/{c}__{a}.jsonl', arm=a, lrs=LR, seeds=SD, kind=kind, N=N, alpha=alpha, T=T,
                data_seed=data_seed, log_every=25, tag=dict(phase=phase, config=c), cost=N * T / 256000)


def tau50(r):
    for l in r['logs']:
        if np.isfinite(l['Lpi']) and l['TR'] >= 0.5:
            return l['t']
    return r['T']


RUN = [c for c in CONFIGS if c != 'G5']  # G5 dropped after it floored for all 4 tuned arms (DEVIATIONS.md)


def main():
    jobs = [job('tune', c, a, grid(a), [0, 1], 1) for c in RUN for a in B_ARMS]
    pool_map(run_assoc_job, jobs, 2)
    sp = f'{R}/selected.json'
    if not os.path.exists(sp):
        sel = {}
        for c in RUN:
            sel[c] = {}
            for a in B_ARMS:
                by = {}
                for r in load(f'{R}/tune/{c}__{a}.jsonl'):
                    lp = r['logs'][-1]['Lpi']
                    by.setdefault(r['lr'], []).append((tau50(r), lp if np.isfinite(lp) else np.inf))
                tab = {lr: (float(np.mean([x for x, _ in v])), float(np.mean([y for _, y in v]))) for lr, v in by.items()}
                best = min(tab, key=lambda lr: (tab[lr][0], tab[lr][1]))
                sel[c][a] = dict(lr=best, table={str(k): v for k, v in tab.items()})
        json.dump(sel, open(sp, 'w'), indent=1)
    sel = json.load(open(sp))
    print(json.dumps({c: {a: v['lr'] for a, v in d.items()} for c, d in sel.items()}), flush=True)
    jobs = [job('eval', c, a, [sel[c][a]['lr']], list(range(100, 108)), 2) for c in RUN for a in B_ARMS]
    pool_map(run_assoc_job, jobs, 2)
    print('ALL B2 DONE')


if __name__ == '__main__':
    main()
