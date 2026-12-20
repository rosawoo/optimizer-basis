"""Exploratory phase diagram and ratio sweep (review response; not part of any protocol).
phase: C1, C2 (Study 2 settings), eta in {0.004, 0.008, 0.016, 0.032, 0.064}, one 24k schedule
       (cosine or constant after warmup), weights saved at 1.5k, 3k, 6k, 12k, 24k. Seeds 9400-9407.
ratio: m=20, n in {20,30,40,50,60,80,120,160}, uniform importance, S=0.99 (Study W settings),
       eta 0.064 cosine over 24k, saved at 1.5k/6k/24k; plus m=80, n=160. Seeds 9500-9507.
Usage: python scripts/run_phase.py {phase|ratio} [workers]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

SNAPS = [1500, 3000, 6000, 12000, 24000]
PH_CFG = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97)}
ETAS = [0.004, 0.008, 0.016, 0.032, 0.064]


def run(job):
    from src.tms import Cfg
    from src.phase import train_phase
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    n, m, S, imp = job['shape']
    cfg = Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512, T=24000)
    seeds, lrs = job['seeds'], job['lrs']
    t0 = time.time()
    snaps = train_phase(cfg, lrs, seeds, 31, 24000, job['cosine'], set(SNAPS))
    np.savez_compressed(out, t=np.array(sorted(snaps)), W=np.stack([snaps[t][0].numpy() for t in sorted(snaps)]),
                        b=np.stack([snaps[t][1].numpy() for t in sorted(snaps)]), seed=np.array(seeds), lr=np.array(lrs),
                        n=n, m=m, S=S, imp=imp, cosine=job['cosine'])
    print(f'done {out} {time.time() - t0:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    which = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    D = f'results/{which}'
    os.makedirs(D, exist_ok=True)
    J = []
    if which == 'phase':
        seeds = list(range(9400, 9408))
        for c, sh in PH_CFG.items():
            for cos in (True, False):
                for e in ETAS:
                    J.append(dict(shape=sh, cosine=cos, seeds=seeds, lrs=[e] * 8,
                                  out=f'{D}/{c}__{"cos" if cos else "const"}__lr{e:g}.npz', cost=sh[0] * sh[1]))
    else:
        seeds = list(range(9500, 9508))
        for n in [20, 30, 40, 50, 60, 80, 120, 160]:
            J.append(dict(shape=(n, 20, 0.99, 1.0), cosine=True, seeds=seeds, lrs=[0.064] * 8,
                          out=f'{D}/n{n}m20__lr0.064.npz', cost=n * 20))
        J.append(dict(shape=(160, 80, 0.99, 1.0), cosine=True, seeds=seeds, lrs=[0.064] * 8,
                      out=f'{D}/n160m80__lr0.064.npz', cost=160 * 80))
    J.sort(key=lambda j: -j['cost'])
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('PHASE DONE', which, flush=True)
