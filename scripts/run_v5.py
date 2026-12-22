"""Driver for protocol v5 (plans/PROTOCOL_v5.md): directional test of the adaptive-sharpness hypothesis.
Usage: python scripts/run_v5.py {pilot|final} [workers]
pilot: C2, C6, C1 x checkpoints 7290-7291 (disjoint from every other study's seeds)
final: C2, C6, C1 x checkpoints 7300-7315 (never used before)"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
PLAN = {'pilot': dict(cids=['C2', 'C6', 'C1'], seeds=[7290, 7291]),
        'final': dict(cids=['C2', 'C6', 'C1'], seeds=list(range(7300, 7316))),
        # deviation D-v5-1: rerun of the same checkpoints after adding cos(T_win, r4), a protocol sensitivity outcome
        # the first run's code omitted. Every other outcome must reproduce the first run (checked by analyze_v5.py).
        'final_r4': dict(cids=['C2', 'C6', 'C1'], seeds=list(range(7300, 7316)))}


def run(job):
    from src.tms import Cfg
    from src.direction_v5 import run_v5
    from src.runner import git_hash
    torch.set_num_threads(1)
    if os.path.exists(job['out']):
        return job['out']
    n, m, S, imp = CONFIGS[job['cid']]
    cfg = Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512)
    t0 = time.time()
    rows, checks = run_v5(cfg, job['seed'])
    for r in rows + checks:
        r['cid'] = job['cid']
    json.dump(dict(rows=rows, checks=checks, wall=time.time() - t0, git=git_hash()), open(job['out'] + '.tmp', 'w'))
    os.replace(job['out'] + '.tmp', job['out'])
    print(f"done {job['out']} {time.time() - t0:.0f}s", flush=True)
    return job['out']


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    D = f'results/v5_{phase}'
    os.makedirs(D, exist_ok=True)
    P = PLAN[phase]
    J = [dict(cid=c, seed=s, out=f'{D}/{c}__s{s}.json') for c in P['cids'] for s in P['seeds']]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('V5 DONE', phase, flush=True)
