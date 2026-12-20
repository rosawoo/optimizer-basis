"""CONFIRMATORY driver (plans/CONFIRMATORY.md, binding). Resumable at job granularity.
Usage: python scripts/run_confirm.py [workers=4]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch

OUT = 'results/confirm'
SEEDS = list(range(3000, 3012))
DATA_SEED = 31
CONFIGS = {  # id: (n, m, S, imp)
    'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C3': (80, 20, 0.99, 0.97),
    'C4': (40, 10, 0.95, 0.97), 'C5': (40, 10, 0.99, 1.0), 'C6': (40, 20, 0.95, 1.0),
}
ETAS = [0.004, 0.016, 0.064]
TS = [1500, 6000, 24000]
RAE_ETAS = [0.001, 0.004, 0.016]


def cfgd(cid, model='ltms', T=6000, B=512):
    n, m, S, imp = CONFIGS[cid]
    return dict(model=model, n=n, m=m, S=S, imp=imp, B=B, T=T)


def jobs():
    J = []
    for cid in CONFIGS:
        for T in TS:
            J.append(dict(name=f'{cid}__adam__T{T}', cid=cid, cfg=cfgd(cid, T=T), arm='adam', rot=False,
                          lrs=ETAS, cost=T * CONFIGS[cid][0] * CONFIGS[cid][1] * 3))
    for cid in ['C1', 'C2', 'C3']:
        J.append(dict(name=f'{cid}__adam_rotH__T24000', cid=cid, cfg=cfgd(cid, T=24000), arm='adam',
                      rot=True, lrs=[0.064], cost=24000 * CONFIGS[cid][0] * CONFIGS[cid][1]))
    J.append(dict(name='C1__sgdm__T6000', cid='C1', cfg=cfgd('C1', T=6000), arm='sgdm', rot=False,
                  lrs=[3.2], cost=6000 * 400))
    for fixed in [True, False]:
        J.append(dict(name=f'C1__adam__B2048_{"fixed" if fixed else "fresh"}', cid='C1',
                      cfg=cfgd('C1', T=6000, B=2048), arm='adam', rot=False, lrs=[0.064],
                      fixed=fixed, cost=6000 * 400 * 2))
    for rot in [False, True]:
        for T in TS:
            J.append(dict(name=f'RAE__{"adam_rotH" if rot else "adam"}__T{T}', cid='RAE',
                          cfg=dict(model='rae', n=40, m=10, S=0.99, imp=0.97, B=512, T=T), arm='adam',
                          rot=rot, lrs=RAE_ETAS, cost=T * 400 * 3))
    return J


def run(job):
    from src.tms import Cfg
    from src.confirm import train_confirm, phi_z
    from src.runner import git_hash
    torch.set_num_threads(1)
    out = f"{OUT}/{job['name']}.jsonl"
    if os.path.exists(out):
        return out
    cfg = Cfg(**job['cfg'])
    LR = [lr for lr in job['lrs'] for _ in SEEDS]
    SD = [s for _ in job['lrs'] for s in SEEDS]
    t0 = time.time()
    fixed = job.get('fixed', False)
    logs, P, R = train_confirm(cfg, job['arm'], LR, SD, DATA_SEED, rot=job['rot'],
                               fixed_batch=cfg.B if fixed else None, fixed_batch_seed=32 if fixed else None)
    extra = {}
    if cfg.model == 'ltms':
        with torch.no_grad():
            W = (R @ P[0]).detach()
            b = P[1].detach()
            fin = torch.isfinite(W).flatten(1).all(1) & torch.isfinite(b).flatten(1).all(1)
            Ws, bs = torch.where(fin[:, None, None], W, 0.), torch.where(fin[:, None, None], b, 0.)
            z, rel = phi_z(cfg, Ws, bs)
            extra['z_phi'] = torch.where(fin, z, float('nan'))
            extra['rel_phi'] = torch.where(fin, rel, float('nan'))
            if job['rot']:  # Phi in Adam's own (rotated) frame
                Wo = torch.where(fin[:, None, None], P[0].detach(), 0.)
                zo, relo = phi_z(cfg, Wo, bs)
                extra['z_phi_own'] = torch.where(fin, zo, float('nan'))
            np.savez_compressed(f"{OUT}/{job['name']}__W.npz", W=W.numpy(), b=b.numpy(),
                                lr=np.array(LR), seed=np.array(SD))
    wall = time.time() - t0
    gh = git_hash()
    tmp = out + '.tmp'
    with open(tmp, 'w') as f:
        for k, (lr, s) in enumerate(zip(LR, SD)):
            rec = dict(job=job['name'], cid=job['cid'], cfg=cfg.d(), arm=job['arm'], rot=job['rot'],
                       fixed=fixed, lr=lr, seed=s, logs=logs[k], wall=wall / len(LR), git=gh,
                       **{k2: float(v[k]) for k2, v in extra.items()})
            f.write(json.dumps(rec) + '\n')
    os.replace(tmp, out)
    print(f"done {job['name']} {wall:.0f}s", flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    os.makedirs(OUT, exist_ok=True)
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    J = sorted(jobs(), key=lambda j: -j['cost'])
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J, chunksize=1)
    print('CONFIRM DONE', flush=True)
