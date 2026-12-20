"""Paper B driver: B1 Zipfian associative memory. Resumable."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.runner import run_assoc_job, pool_map, load
from src.optimizers import B_ARMS

R = 'results/B'
os.makedirs(R, exist_ok=True)
WORKERS = 2
TMAX = 4000
CONFIGS = {'G1': ('gauss', 256, 1.0), 'G2': ('gauss', 128, 1.0), 'G3': ('gauss', 256, 1.5),
           'G4': ('gauss', 128, 1.5), 'OR': ('orth', 64, 1.0)}
CEIL = {'G1_unif': ('gauss', 256, 0.0), 'G2_unif': ('gauss', 128, 0.0)}


def geo(lo, k=7):
    return [float(f'{lo * 2 ** i:.6g}') for i in range(k)]


def grid(arm):
    return geo(0.125) if arm == 'sgd' else geo(4e-4) if arm == 'adam' else geo(2.5e-3)


def job(phase, cname, arm, lrs, seeds, T, data_seed, spec):
    kind, N, alpha = spec
    LR, SD = [], []
    for lr in lrs:
        for s in seeds:
            LR.append(lr); SD.append(s)
    os.makedirs(f'{R}/{phase}', exist_ok=True)
    return dict(out=f'{R}/{phase}/{cname}__{arm}.jsonl', arm=arm, lrs=LR, seeds=SD, kind=kind, N=N, alpha=alpha,
                T=T, data_seed=data_seed, tag=dict(phase=phase, config=cname), cost=N / 128)


def at_T(rec, T):
    for l in rec['logs']:
        if l['t'] == T:
            return l
    raise KeyError(T)


def table(path, T):
    by = {}
    for r in load(path):
        l = at_T(r, T)
        tr = l['TR'] if np.isfinite(l['Lpi']) else 0.0
        lp = l['Lpi'] if np.isfinite(l['Lpi']) else np.inf
        by.setdefault(r['lr'], []).append((tr, lp))
    return {lr: (float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))) for lr, v in by.items()}


def main():
    jobs = []
    for c, spec in CONFIGS.items():
        for a in B_ARMS:
            jobs.append(job('tune', c, a, grid(a), [0, 1], TMAX, 1, spec))
    for c, spec in CEIL.items():
        jobs.append(job('tune', c, 'polar', grid('polar'), [0, 1], TMAX, 1, spec))
    pool_map(run_assoc_job, jobs, WORKERS)

    sp = f'{R}/selected.json'
    if not os.path.exists(sp):
        sel = {}
        for c, spec in CONFIGS.items():
            # T calibration from Polar
            recs = load(f'{R}/tune/{c}__polar.jsonl')
            steps = [l['t'] for l in recs[0]['logs']]
            def best_tr(T):
                return max(v[0] for v in table(f'{R}/tune/{c}__polar.jsonl', T).values())
            floored = best_tr(TMAX) < 0.2
            if best_tr(TMAX) <= 0.8:
                T = TMAX
            else:
                ok = [t for t in steps if t >= 500 and t % 250 == 0 and best_tr(t) <= 0.8]
                T = max(ok) if ok else 500
            sel[c] = dict(T=T, floored=floored, polar_best_TR_at_T=best_tr(T), arms={})
            for a in B_ARMS:
                tb = table(f'{R}/tune/{c}__{a}.jsonl', T)
                tail = max(tb, key=lambda lr: (tb[lr][0], -tb[lr][1]))
                loss = min(tb, key=lambda lr: tb[lr][1])
                sel[c]['arms'][a] = dict(tail_lr=tail, loss_lr=loss, table={str(k): v for k, v in tb.items()})
        for c, spec in CEIL.items():
            T = sel[c.split('_')[0]]['T']
            tb = table(f'{R}/tune/{c}__polar.jsonl', T)
            tail = max(tb, key=lambda lr: (tb[lr][0], -tb[lr][1]))
            sel[c] = dict(T=T, arms={'polar': dict(tail_lr=tail, loss_lr=tail, table={str(k): v for k, v in tb.items()})})
        json.dump(sel, open(sp, 'w'), indent=1)
    sel = json.load(open(sp))
    print(json.dumps({c: (v['T'], {a: (x['tail_lr'], x['loss_lr']) for a, x in v['arms'].items()}) for c, v in sel.items()}))

    jobs = []
    for c, spec in list(CONFIGS.items()) + list(CEIL.items()):
        for a, x in sel[c]['arms'].items():
            lrs = sorted({x['tail_lr'], x['loss_lr']})
            jobs.append(job('eval', c, a, lrs, list(range(100, 108)), sel[c]['T'], 2, spec))
    pool_map(run_assoc_job, jobs, WORKERS)
    print('ALL B DONE')


if __name__ == '__main__':
    main()
