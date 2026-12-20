"""Driver for the matched-objective noise study (plans/PROTOCOL_v3.md).
Usage: python scripts/run_noise.py {pilot|final} [workers]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97)}
SEEDS = {'pilot': list(range(8000, 8004)), 'final': list(range(8100, 8116))}
ETAS = [0.004, 0.064]
T, N, BM, SWITCH = 6000, 2048, 512, 3000


def slots_for(seed):
    S = []
    for lr in ETAS:
        for lam in [0.0, 0.5, 1.0]:
            S.append(dict(seed=seed, lr=lr, lam_pre=lam, lam_post=lam, switch=T, arm=f'lam{lam:g}'))
        for lam in [0.0, 0.5]:
            S.append(dict(seed=seed, lr=lr, lam_pre=1.0, lam_post=lam, switch=SWITCH, arm=f'branch_lam{lam:g}'))
        S.append(dict(seed=seed, lr=lr, lam_pre=1.0, lam_post=1.0, online=True, arm='online'))
    return S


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
    D = f'results/noise_{phase}'
    os.makedirs(D, exist_ok=True)
    J = []
    for cid in CONFIGS:
        sd = SEEDS[phase]
        for i in range(0, len(sd), 2):  # 2 seeds (24 slots) per job
            J.append(dict(cid=cid, seeds=sd[i:i + 2], out=f'{D}/{cid}__s{sd[i]}.jsonl'))
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('NOISE DONE', phase, flush=True)
