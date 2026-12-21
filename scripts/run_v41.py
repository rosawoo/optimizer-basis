"""Driver for protocol v4.1 (plans/PROTOCOL_v4.1.md).
Usage: python scripts/run_v41.py {pilot|final} [workers]
pilot: C2, checkpoints 7000-7003 (the v4 pilot checkpoints; disjoint from every final seed).
final: C2, C1, C6, fresh checkpoints 7200-7215 (never used before)."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
PLAN = {'pilot': dict(cids=['C2'], seeds=list(range(7000, 7004))),
        'final': dict(cids=['C2', 'C1', 'C6'], seeds=list(range(7200, 7216)))}


def run(job):
    from src.tms import Cfg
    from src.continuation2 import run_v41
    from src.runner import git_hash
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    n, m, S, imp = CONFIGS[job['cid']]
    cfg = Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512)
    t0 = time.time()
    r = run_v41(cfg, job['seeds'])
    wall = time.time() - t0
    acc = {k: np.stack([l[k].numpy() for l in r['acc']]) for k in r['acc'][0] if k != 't'}
    np.savez_compressed(out + '.tmp.npz', W=r['W'].numpy().astype(np.float32), b=r['b'].numpy().astype(np.float32),
                        Z=r['Z'].numpy().astype(np.float32), t=np.array(r['t']), arm=np.array(r['arm']),
                        rot=np.array(r['rot']), seed=np.array(r['seed']), R0=r['R0'].numpy(),
                        base_W=r['base_W'].numpy(), base_b=r['base_b'].numpy(), cid=job['cid'], wall=wall,
                        git=git_hash(), **{f'acc_{k}': v for k, v in acc.items()})
    os.replace(out + '.tmp.npz', out)
    print(f'done {out} {wall:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    D = f'results/v41_{phase}'
    os.makedirs(D, exist_ok=True)
    P = PLAN[phase]
    J = [dict(cid=cid, seeds=[s], out=f'{D}/{cid}__s{s}.npz') for cid in P['cids'] for s in P['seeds']]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('V41 DONE', phase, flush=True)
