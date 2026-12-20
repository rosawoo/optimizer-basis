"""Exploratory mechanism runs (review response; not part of any protocol).
Orbit-tangent decomposition of every update (src/mechanism.py). Seeds 9300-9307, fresh B=512 batches.
Cells: low (eta 0.004, T 1500), mid (0.016, 6000), high (0.064, 24000); Study 2 schedule.
Low cell also has Adam with init scale 0.25 and 4, and SGD-m (lr 1.6) as the equivariant control.
Usage: python scripts/run_mechanism.py [workers]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97)}
SEEDS = list(range(9300, 9308))
CELLS = {'low': (0.004, 1500), 'mid': (0.016, 6000), 'high': (0.064, 24000)}
D = 'results/mechanism'


def arms(cell, lr):
    A = [dict(arm='adam', opt='adam', lr=lr, init_scale=1.0)]
    if cell == 'low':
        A += [dict(arm='adam_init0.25', opt='adam', lr=lr, init_scale=0.25),
              dict(arm='adam_init4', opt='adam', lr=lr, init_scale=4.0),
              dict(arm='sgd', opt='sgd', lr=1.6, init_scale=1.0)]
    return A


def run(job):
    from src.tms import Cfg
    from src.mechanism import run_mech
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    n, m, S, imp = CONFIGS[job['cid']]
    lr, T = CELLS[job['cell']]
    cfg = Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512, T=T)
    slots = [dict(seed=s, **a) for s in SEEDS for a in arms(job['cell'], lr)]
    t0 = time.time()
    logs, W, b = run_mech(cfg, slots, T)
    np.savez_compressed(out.replace('.jsonl', '__W.npz'), W=W.numpy(), b=b.numpy(),
                        seed=np.array([s['seed'] for s in slots]), arm=np.array([s['arm'] for s in slots]))
    with open(out + '.tmp', 'w') as f:
        for s, lg in zip(slots, logs):
            f.write(json.dumps(dict(cid=job['cid'], cell=job['cell'], T=T, **s, logs=lg)) + '\n')
    os.replace(out + '.tmp', out)
    print(f'done {out} {time.time() - t0:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    os.makedirs(D, exist_ok=True)
    J = [dict(cid=c, cell=cell, out=f'{D}/{c}__{cell}.jsonl') for cell in ['high', 'mid', 'low'] for c in CONFIGS]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('MECH DONE', flush=True)
