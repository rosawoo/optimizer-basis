"""Recording runs for the rev6 directional reanalysis. Usage: python scripts/run_rev6_direction.py {pilot|v5seeds|confirm} [workers]
pilot   : checkpoints 7290-7291 (v5's pilot seeds; used to fix the smooth-max temperature)
v5seeds : checkpoints 7300-7315 (the v5 evaluation checkpoints; post hoc reanalysis, exploratory)
confirm : checkpoints 7400-7415 (new; only after plans/PROTOCOL_v6.md is committed)"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, torch
CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
PLAN = {'pilot': [7290, 7291], 'v5seeds': list(range(7300, 7316)), 'confirm': list(range(7400, 7416))}


def run(job):
    from src.tms import Cfg
    from src.direction_rev6 import run_rev6
    torch.set_num_threads(1)
    if os.path.exists(job['out']):
        return
    n, m, S, imp = CONFIGS[job['cid']]
    t0 = time.time()
    r = run_rev6(Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512), job['seed'])
    np.savez_compressed(job['out'] + '.tmp.npz', **r, wall=time.time() - t0)
    os.replace(job['out'] + '.tmp.npz', job['out'])
    print(f"done {job['out']} {time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if phase == 'confirm':
        assert os.path.exists('plans/PROTOCOL_v6.md'), 'commit the protocol first'
    D = f'results/rev6_dir_{phase}'; os.makedirs(D, exist_ok=True)
    J = [dict(cid=c, seed=s, out=f'{D}/{c}__s{s}.npz') for c in ['C2', 'C6', 'C1'] for s in PLAN[phase]]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('REV6 DIR DONE', phase, flush=True)
