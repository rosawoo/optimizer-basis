"""Exploratory Study W (plans/PROTOCOL_v3.md §6): width vs compression ratio, uniform importance,
S=0.99. Uses src.confirm.train_confirm (same code path as Study 2). Saves final W, b.
Usage: python scripts/run_width.py [workers]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

OUT = 'results/width'
SEEDS = list(range(9100, 9108))
SHAPES = [(20, 10), (40, 20), (80, 40), (40, 10), (80, 20), (160, 40)]
CELLS = [(0.004, 1500), (0.064, 24000)]


def run(job):
    from src.tms import Cfg
    from src.confirm import train_confirm
    from src.runner import git_hash
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    n, m = job['shape']
    lr, T = job['cell']
    cfg = Cfg(model='ltms', n=n, m=m, S=0.99, imp=1.0, B=512, T=T, log_every=max(250, T // 24))
    t0 = time.time()
    logs, P, R = train_confirm(cfg, 'adam', [lr] * len(SEEDS), SEEDS, 31)
    wall = time.time() - t0
    np.savez_compressed(out.replace('.jsonl', '__W.npz'), W=P[0].detach().numpy(), b=P[1].detach().numpy(),
                        seed=np.array(SEEDS))
    gh = git_hash()
    with open(out + '.tmp', 'w') as f:
        for s, lg in zip(SEEDS, logs):
            f.write(json.dumps(dict(n=n, m=m, S=0.99, imp=1.0, lr=lr, T=T, seed=s, logs=lg, wall=wall / len(SEEDS), git=gh)) + '\n')
    os.replace(out + '.tmp', out)
    print(f'done {out} {wall:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    os.makedirs(OUT, exist_ok=True)
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    J = [dict(shape=s, cell=c, out=f'{OUT}/n{s[0]}m{s[1]}__lr{c[0]:g}__T{c[1]}.jsonl', cost=s[0] * s[1] * c[1])
         for s in SHAPES for c in CELLS]
    J.sort(key=lambda j: -j['cost'])
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('WIDTH DONE', flush=True)
