"""Anchored-curvature intervention. Usage: python scripts/run_anchored.py {pilot|final} [workers]
pilot: C2 checkpoints 7700-7703 (kappa 0.3 and 1); final: per plans/PROTOCOL_v6c.md only."""
import json, os, sys, time, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, torch
CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
PLAN = {'pilot': dict(cids=['C2'], seeds=[7700, 7701, 7702, 7703], kappas=(0.3, 1.0)),
        'final': dict(cids=['C2', 'C6'], seeds=list(range(7710, 7726)), kappas=(0.3,))}  # per PROTOCOL_v6c; kappa=1.0 was used by mistake in a first attempt (see plans/DEVIATIONS.md)


def run(job):
    from src.tms import Cfg
    from src.anchored import run_anchor
    torch.set_num_threads(1)
    if os.path.exists(job['out']): return
    n, m, S, imp = CONFIGS[job['cid']]; t0 = time.time()
    rows = run_anchor(Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512), job['seed'], kappas=job['kappas'])
    for r in rows: r['cid'] = job['cid']
    json.dump(dict(rows=rows, wall=time.time() - t0), open(job['out'], 'w'))
    print('done', job['out'], f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if phase == 'final': assert os.path.exists('plans/PROTOCOL_v6c.md')
    D = f'results/anchored_{phase}'; os.makedirs(D, exist_ok=True); P = PLAN[phase]
    J = [dict(cid=c, seed=s, kappas=P['kappas'], out=f'{D}/{c}__s{s}.json') for c in P['cids'] for s in P['seeds']]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('ANCHORED DONE', phase, flush=True)
