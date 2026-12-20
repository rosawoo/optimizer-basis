"""Driver for the update-size-matched noise study (plans/PROTOCOL_v3.1.md).
Arms per seed at eta = 0.064 (same data, init, batches, schedule, update count as Study N):
  lam0        full-batch gradient
  lam1        minibatch gradient of the same empirical objective
  lam0_mag1   full-batch direction, rescaled every step to the size of lam1's step
  lam1_mag0   minibatch direction, rescaled every step to the size of lam0's step
  iso1        full gradient + isotropic Gaussian perturbation of the minibatch perturbation's norm
              (arm added before pilot2; pilot 8300-8303 ran without it)
Usage: python scripts/run_noise_matched.py {pilot|final} [workers]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97)}
SEEDS = {'pilot': list(range(8300, 8304)), 'pilot2': list(range(8304, 8308)), 'final': list(range(8310, 8342))}
ETA = 0.064
T, N, BM = 6000, 2048, 512


def slots_for(seed):
    b = dict(seed=seed, lr=ETA, switch=T)
    return [dict(b, lam_pre=0.0, lam_post=0.0, arm='lam0'),
            dict(b, lam_pre=1.0, lam_post=1.0, arm='lam1'),
            dict(b, lam_pre=0.0, lam_post=0.0, arm='lam0_mag1', mag_from='lam1'),
            dict(b, lam_pre=1.0, lam_post=1.0, arm='lam1_mag0', mag_from='lam0'),
            dict(b, lam_pre=1.0, lam_post=1.0, arm='iso1', iso=True)]


def run(job):
    from src.tms import Cfg
    from src.noise import run_noise
    from src.runner import git_hash
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    n, m, S, imp = CONFIGS[job['cid']]
    cfg = Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=BM, T=T)
    slots = [s for sd in job['seeds'] for s in slots_for(sd)]
    t0 = time.time()
    logs, W, b = run_noise(cfg, slots, N=N, Bm=BM, T=T)
    wall = time.time() - t0
    np.savez_compressed(out.replace('.jsonl', '__W.npz'), W=W.numpy(), b=b.numpy(),
                        seed=np.array([s['seed'] for s in slots]), lr=np.array([s['lr'] for s in slots]),
                        arm=np.array([s['arm'] for s in slots]))
    gh = git_hash()
    with open(out + '.tmp', 'w') as f:
        for s, lg in zip(slots, logs):
            f.write(json.dumps(dict(cid=job['cid'], N=N, B=BM, T=T, **s, logs=lg, wall=wall / len(slots), git=gh)) + '\n')
    os.replace(out + '.tmp', out)
    print(f'done {out} {wall:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    D = f'results/noise_matched_{phase}'
    os.makedirs(D, exist_ok=True)
    J = [dict(cid=cid, seeds=SEEDS[phase][i:i + 2], out=f'{D}/{cid}__s{SEEDS[phase][i]}.jsonl')
         for cid in CONFIGS for i in range(0, len(SEEDS[phase]), 2)]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('MATCHED DONE', phase, flush=True)
