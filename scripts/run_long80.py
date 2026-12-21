"""Width-80 long schedules (exploratory; plans/PROTOCOL_v4.md Part E). Same recipe as the ratio sweep's
(n, m) = (160, 80) job (uniform importance, S=0.99, eta=0.064, B=512, bias rate 0.3*eta, data seed 31,
seeds 9500-9507), with 48k- and 96k-step cosine schedules. A 24k run at width 80 was still rising, so this
asks whether alignment keeps rising with more steps (slow convergence) or levels off below its ceiling.
Usage: python scripts/run_long80.py [workers]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

SEEDS = list(range(9500, 9508))


def run(job):
    from src.tms import Cfg
    from src.phase import train_phase
    torch.set_num_threads(1)
    T = job['T']
    snaps_at = sorted({int(T * f) for f in (1 / 16, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 7 / 8, 1)})
    out = f"results/long80/n160m80__T{T}__s{job['seeds'][0]}.npz"
    if os.path.exists(out):
        return
    cfg = Cfg(model='ltms', n=160, m=80, S=0.99, imp=1.0, B=512, T=T)
    snaps = train_phase(cfg, [0.064] * len(job['seeds']), job['seeds'], 31, T, True, set(snaps_at))
    np.savez_compressed(out, t=np.array(sorted(snaps)), W=np.stack([snaps[t][0].numpy() for t in sorted(snaps)]),
                        b=np.stack([snaps[t][1].numpy() for t in sorted(snaps)]), seed=np.array(job['seeds']), T=T)
    print('done', out, flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    os.makedirs('results/long80', exist_ok=True)
    J = [dict(T=T, seeds=SEEDS) for T in (96000, 48000)]   # all 8 seeds in one job, as in the ratio sweep (shared data stream)
    with mp.get_context('fork').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('LONG80 DONE', flush=True)
