"""Exploratory, post hoc (after protocol v5's results were seen): which diagonal functional sum_ij f(d_ij) of the
rotated GN blocks does Adam's windowed orbit motion descend? Same checkpoints and code path as v5 final, with
src.direction_v5.EXTRA_Q set. Output: results/v5_explore_q/."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import src.direction_v5 as dv
dv.EXTRA_Q = (0.25, 0.5, 0.75, 1.5, 2, 'log')
from scripts.run_v5 import CONFIGS


def run(job):
    import torch
    from src.tms import Cfg
    torch.set_num_threads(1)
    if os.path.exists(job['out']): return
    n, m, S, imp = CONFIGS[job['cid']]
    rows, _ = dv.run_v5(Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512), job['seed'], fd_check=False, n_rand=0)
    json.dump([{k: v for k, v in r.items() if k.startswith('cosw') or k in ('arm', 't', 'seed', 'start')} | {'cid': job['cid']}
               for r in rows], open(job['out'], 'w'))


if __name__ == '__main__':
    import multiprocessing as mp
    os.makedirs('results/v5_explore_q', exist_ok=True)
    J = [dict(cid=c, seed=s, out=f'results/v5_explore_q/{c}__s{s}.json') for c in ['C2', 'C6', 'C1'] for s in range(7300, 7316)]
    with mp.get_context('fork').Pool(4, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('EXPLORE DONE')
