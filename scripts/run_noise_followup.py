"""EXPLORATORY, post hoc (decided after seeing Study N final results; logged in DEVIATIONS):
Is the noise effect just larger steps? Deterministic full-batch Adam (lam = 0) on the same finite
objective at higher peak learning rates, plus lam = 1 at the same rates for reference.
Seeds 8200-8207 (8), C1 and C2, eta in {0.128, 0.256, 0.512}, otherwise identical to Study N."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
from scripts.run_noise import CONFIGS, T, N, BM

SEEDS = list(range(8200, 8208))
ETAS = [0.128, 0.256, 0.512]


def run(job):
    from src.tms import Cfg
    from src.noise import run_noise
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    n, m, S, imp = CONFIGS[job['cid']]
    cfg = Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=BM, T=T)
    slots = [dict(seed=s, lr=e, lam_pre=l, lam_post=l, switch=T, arm=f'lam{l:g}') for s in job['seeds'] for e in ETAS for l in (0.0, 1.0)]
    t0 = time.time()
    logs, W, b = run_noise(cfg, slots, N=N, Bm=BM, T=T)
    np.savez_compressed(out.replace('.jsonl', '__W.npz'), W=W.numpy(), b=b.numpy(),
                        seed=np.array([s['seed'] for s in slots]), lr=np.array([s['lr'] for s in slots]),
                        arm=np.array([s['arm'] for s in slots]))
    with open(out, 'w') as f:
        for s, lg in zip(slots, logs):
            f.write(json.dumps(dict(cid=job['cid'], **s, logs=lg)) + '\n')
    print('done', out, time.time() - t0, flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    D = 'results/noise_followup'
    os.makedirs(D, exist_ok=True)
    J = [dict(cid=c, seeds=SEEDS[i:i + 2], out=f'{D}/{c}__s{SEEDS[i]}.jsonl') for c in CONFIGS for i in range(0, 8, 2)]
    with mp.get_context('fork').Pool(4, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
