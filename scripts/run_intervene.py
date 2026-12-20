"""Driver for the Haar-rotated checkpoint intervention (plans/PROTOCOL_v3.md).
Usage: python scripts/run_intervene.py {pilot|final} [workers]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97)}
SEEDS = {'pilot': list(range(7000, 7004)), 'final': list(range(7100, 7116))}
ETA_B, T_B = 0.064, 6000
ETA_C = {'pilot': [0.004, 0.016, 0.064], 'final': [0.004, 0.016, 0.064]}
T_C = 12000
LR_SGD = 1.6


def run(job):
    from src.tms import Cfg
    from src.intervene import adam_train, continue_copies
    from src.runner import git_hash
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    n, m, S, imp = CONFIGS[job['cid']]
    cfg = Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512, T=T_B)
    t0 = time.time()
    W, b, M, V, tb = adam_train(cfg, job['seeds'], ETA_B, T_B)
    res = []
    for ec in job['etas']:
        r = continue_copies(cfg, job['seeds'], W, b, M, V, tb, ec, LR_SGD, T_C)
        np.savez_compressed(out.replace('.jsonl', f'__eta{ec:g}__snaps.npz'), W=r['W'].numpy(), b=r['b'].numpy(),
                            t=np.array(r['t']), R=r['R'].numpy(), seed=np.array(r['seed']), arm=np.array(r['arm']))
        for k in range(len(r['arm'])):
            res.append(dict(cid=job['cid'], eta_b=ETA_B, T_b=T_B, eta_c=ec, T_c=T_C, lr_sgd=LR_SGD,
                            arm=r['arm'][k], seed=r['seed'][k], logs=r['logs'][k]))
    wall = time.time() - t0
    gh = git_hash()
    with open(out + '.tmp', 'w') as f:
        for x in res:
            f.write(json.dumps(dict(x, wall=wall / len(res), git=gh)) + '\n')
    os.replace(out + '.tmp', out)
    print(f'done {out} {wall:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    D = f'results/intervene_{phase}'
    os.makedirs(D, exist_ok=True)
    J = []
    for cid in CONFIGS:
        sd = SEEDS[phase]
        for i in range(0, len(sd), 2):
            J.append(dict(cid=cid, seeds=sd[i:i + 2], etas=ETA_C[phase], out=f'{D}/{cid}__s{sd[i]}.jsonl'))
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('INTERVENE DONE', phase, flush=True)
