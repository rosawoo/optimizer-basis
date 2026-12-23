"""Driver for protocol v8 (plans/PROTOCOL_v8.md). Usage: python scripts/run_v8.py {pilot|final|v7rep} [workers] [cids]

Per configuration and lineage s:
  Dbase   one uninterrupted Adam run from initialization (18k steps, peak 0.064) plus removal from step 1, with the
          full state saved at 6000 (identical code to protocol v7: scripts/run_v7.job_Dbase).
  F{tf}   from step tf in {0, 6000} of that run, every arm in ARMS continues the SAME schedule to 18k on the SAME
          future batches (adam_alt: independent stream). tf = 0 starts from the initialization with zero moments.
Arms: adam, adam_alt, rm (norm-matched removal), rm_u (unscaled), rev, proc (finite Procrustes removal),
scalv (scalar second moment; at a fork its scalar starts at the mean of the saved coordinatewise second moment),
b1zero (beta1 = 0), sgdm (momentum SGD, lr = 25 x Adam's, zero momentum buffer at the fork).
Phase v7rep re-uses the stored v7 lineages 7800-7815 (Dbase states from results/v7_final) for the 6000 fork only and
runs only the new arms plus adam (secondary replication on lineages already analysed for v7)."""
import os, sys, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
from scripts.run_v7 import cfg_of, gen, zeros_state, pack, job_Dbase, load_state, SNAP, T_D

ARMS = ['adam', 'adam_alt', 'rm', 'rm_u', 'rev', 'proc', 'scalv', 'b1zero', 'sgdm']
PLAN = {'pilot': dict(cids=['C2'], seeds=[7790, 7791], forks=[6000], base='results/v7_pilot', arms=ARMS),
        'final': dict(cids=['C2', 'C6', 'C1'], seeds=list(range(7900, 7916)), forks=[0, 6000], base=None, arms=ARMS),
        'v7rep': dict(cids=['C2', 'C6', 'C1'], seeds=list(range(7800, 7816)), forks=[6000], base='results/v7_final',
                      arms=['adam', 'proc', 'scalv', 'b1zero', 'sgdm'])}


def job_F(cfg, s, base, tf, arms):
    from src.ordinary import run_slots
    K = len(arms)
    if tf == 0:
        W0 = torch.randn(cfg.m, cfg.n, generator=gen(s)) / math.sqrt(cfg.n)
        st = dict(W=W0, b=torch.zeros(cfg.n, 1), **{k: v[0] for k, v in zeros_state(cfg, 1).items()})
        tbc, g = 0.0, gen(s + 333_333)
    else:
        st, tbc, g = load_state(base, tf)
    rep = {k: st[k].unsqueeze(0).repeat(K, *[1] * st[k].dim()).clone() for k in st}
    for i, a in enumerate(arms):
        if a == 'scalv':
            rep['VW'][i] = rep['VW'][i].mean()
        if a == 'sgdm':
            rep['MW'][i] = 0.0
            rep['Mb'][i] = 0.0
    sl = dict(sidx=[0] * K, arm=arms, **rep, tbc=[tbc] * K, peak=[0.064] * K, off=[tf] * K, Tsch=[T_D] * K)
    T = T_D - tf
    res = run_slots(cfg, 1, sl, T, [g], [gen(s + 555_555 + tf)], gen(s + 777_777 + tf), set(SNAP) | {T})
    return pack(res, dict(arm=np.array(arms), tf=tf))


def run(job):
    from src.runner import git_hash
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    cfg = cfg_of(job['cid'])
    t0 = time.time()
    if job['kind'] == 'Dbase':
        r = job_Dbase(cfg, job['seed'])
    else:
        base = np.load(job['base']) if job['tf'] else None
        r = job_F(cfg, job['seed'], base, job['tf'], job['arms'])
    wall = time.time() - t0
    np.savez_compressed(out + '.tmp.npz', cid=job['cid'], seed=job['seed'], kind=job['kind'], wall=wall,
                        git=git_hash(), **r)
    os.replace(out + '.tmp.npz', out)
    print(f'done {out} {wall:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    P = PLAN[phase]
    cids = sys.argv[3].split(',') if len(sys.argv) > 3 else P['cids']
    D = f'results/v8_{phase}'
    os.makedirs(D, exist_ok=True)
    bdir = P['base'] or D
    J1 = [] if P['base'] else [dict(kind='Dbase', cid=c, seed=s, out=f'{D}/{c}__Dbase__s{s}.npz')
                               for c in cids for s in P['seeds']]
    J2 = [dict(kind='F', cid=c, seed=s, tf=tf, arms=P['arms'], base=f'{bdir}/{c}__Dbase__s{s}.npz',
               out=f'{D}/{c}__F{tf}__s{s}.npz') for c in cids for s in P['seeds'] for tf in P['forks']]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        if J1:
            p.map(run, J1, chunksize=1)
        p.map(run, J2, chunksize=1)
    print('V8 DONE', phase, flush=True)
