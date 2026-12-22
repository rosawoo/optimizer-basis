"""Driver for protocol v7 (plans/PROTOCOL_v7.md). Usage: python scripts/run_v7.py {pilot|final} [workers] [cids]

Jobs per configuration and lineage seed s:
  AC       base Adam(0.064, 6k, own cosine schedule) as in v4.1; then 12k-step restart at 0.016 from
           A  two Haar copies (Q_1, Q_2 of v4.1's construction), state reset
           B  native weights, state reset
           C  native weights, Adam moments and step counter retained
           each with all arms of src/ordinary.ARMS7 on shared batches.
  Dbase    one uninterrupted Adam run from initialization on a 18k-step schedule (peak 0.064), plus a run that
           removes the tangent from step 1; full state (weights, moments, counter, data-generator state) saved at
           the fork points.
  Dfork    from each saved state of the uninterrupted run, every arm continues the SAME schedule to step 18k on the
           SAME future batches (the `adam` arm must reproduce the uninterrupted run).
  Drestart from the same saved states, Adam and tangent removal restart the schedule (0.016, 12k) with retained
           state, to separate a schedule restart from training history."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import math
import numpy as np
import torch

CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
FORKS = [1500, 3000, 6000, 12000]
T_D = 18000
PLAN = {'pilot': dict(cids=['C2'], seeds=list(range(7790, 7794))),
        'final': dict(cids=['C2', 'C6', 'C1'], seeds=list(range(7800, 7816)))}
SNAP = sorted({0, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 1500, 2000, 3000, 4500, 6000, 9000, 12000, 15000, 16500})


def cfg_of(cid):
    from src.tms import Cfg
    n, m, S, imp = CONFIGS[cid]
    return Cfg(model='ltms', n=n, m=m, S=S, imp=imp, B=512)


def gen(seed):
    return torch.Generator().manual_seed(int(seed))


def zeros_state(cfg, K):
    return dict(MW=torch.zeros(K, cfg.m, cfg.n), VW=torch.zeros(K, cfg.m, cfg.n),
                Mb=torch.zeros(K, cfg.n, 1), Vb=torch.zeros(K, cfg.n, 1))


def pack(res, extra):
    s = res['snaps']
    out = dict(t=np.array(s['t']), W=torch.stack(s['W']).numpy(), b=torch.stack(s['b']).numpy(),
               Z=torch.stack(s['Z']).numpy(), Y=torch.stack(s['Y']).numpy())
    for k in s['acc'][0]:
        out['acc_' + k] = np.stack([a[k].numpy() for a in s['acc']])
    out.update(extra)
    return out


def job_AC(cfg, s):
    from src.intervene import adam_train
    from src.tms import haar
    from src.ordinary import run_slots, ARMS7
    Wb, bb, M, V, Tb = adam_train(cfg, [s], 0.064, 6000)
    Q = haar(4, cfg.m, gen(s + 666_666))
    starts = [('A', 1, Q[0]), ('A', 2, Q[1]), ('B', 0, torch.eye(cfg.m)), ('C', 0, torch.eye(cfg.m))]
    slots = [(c, k, R, a) for (c, k, R) in starts for a in ARMS7]
    K = len(slots)
    z = zeros_state(cfg, K)
    keep = torch.tensor([c == 'C' for c, _, _, _ in slots]).view(-1, 1, 1)
    sl = dict(sidx=[0] * K, arm=[a for *_, a in slots],
              W=torch.stack([R @ Wb[0] for _, _, R, _ in slots]), b=bb[[0] * K],
              MW=torch.where(keep, M[0][[0] * K], z['MW']), VW=torch.where(keep, V[0][[0] * K], z['VW']),
              Mb=torch.where(keep, M[1][[0] * K], z['Mb']), Vb=torch.where(keep, V[1][[0] * K], z['Vb']),
              tbc=[Tb if c == 'C' else 0 for c, *_ in slots], peak=[0.016] * K, off=[0] * K, Tsch=[12000] * K)
    res = run_slots(cfg, 1, sl, 12000, [gen(s + 444_444)], [gen(s + 555_555)], gen(s + 777_777),
                    set(SNAP) | {12000})
    return pack(res, dict(cond=np.array([c for c, *_ in slots]), copy=np.array([k for _, k, _, _ in slots]),
                          arm=np.array(sl['arm']), base_W=Wb.numpy(), base_b=bb.numpy()))


def job_Dbase(cfg, s):
    from src.ordinary import run_slots
    W0 = torch.randn(cfg.m, cfg.n, generator=gen(s)) / math.sqrt(cfg.n)
    K = 2
    z = zeros_state(cfg, K)
    sl = dict(sidx=[0, 0], arm=['adam', 'rm'], W=torch.stack([W0, W0]), b=torch.zeros(K, cfg.n, 1), **z,
              tbc=[0, 0], peak=[0.064, 0.064], off=[0, 0], Tsch=[T_D, T_D])
    res = run_slots(cfg, 1, sl, T_D, [gen(s + 333_333)], [gen(s + 555_555)], gen(s + 777_777),
                    set(range(0, T_D + 1, 500)) | set(FORKS) | {T_D}, save_state_at=set(FORKS))
    extra = dict(arm=np.array(sl['arm']))
    for tf, st in res['states'].items():
        for k in ['W', 'b', 'MW', 'VW', 'Mb', 'Vb']:
            extra[f'st{tf}_{k}'] = st[k][0].numpy()
        extra[f'st{tf}_tbc'] = np.array(float(st['tbc'][0]))
        extra[f'st{tf}_gen'] = st['gen_main'][0].numpy()
    return pack(res, extra)


def load_state(base, tf):
    st = {k: torch.from_numpy(base[f'st{tf}_{k}']) for k in ['W', 'b', 'MW', 'VW', 'Mb', 'Vb']}
    g = torch.Generator()
    g.set_state(torch.from_numpy(base[f'st{tf}_gen']))
    return st, float(base[f'st{tf}_tbc']), g


def job_Dfork(cfg, s, base, tf, restart=False):
    from src.ordinary import run_slots, ARMS7
    st, tbc, g = load_state(base, tf)
    arms = ['adam', 'rm', 'rev'] if restart else ARMS7
    K = len(arms)
    sl = dict(sidx=[0] * K, arm=arms, **{k: st[k].unsqueeze(0).repeat(K, *[1] * st[k].dim()) for k in st},
              tbc=[tbc] * K, peak=[0.016 if restart else 0.064] * K, off=[0 if restart else tf] * K,
              Tsch=[12000 if restart else T_D] * K)
    T = 12000 if restart else T_D - tf
    res = run_slots(cfg, 1, sl, T, [g], [gen(s + 555_555 + tf)], gen(s + 777_777 + tf), set(SNAP) | {T})
    return pack(res, dict(arm=np.array(arms), tf=tf, restart=int(restart)))


def run(job):
    from src.runner import git_hash
    torch.set_num_threads(1)
    out = job['out']
    if os.path.exists(out):
        return out
    cfg = cfg_of(job['cid'])
    s = job['seed']
    t0 = time.time()
    if job['kind'] == 'AC':
        r = job_AC(cfg, s)
    elif job['kind'] == 'Dbase':
        r = job_Dbase(cfg, s)
    else:
        base = np.load(job['base'])
        r = job_Dfork(cfg, s, base, job['tf'], restart=job['kind'] == 'Drestart')
    wall = time.time() - t0
    np.savez_compressed(out + '.tmp.npz', cid=job['cid'], seed=s, kind=job['kind'], wall=wall, git=git_hash(), **r)
    os.replace(out + '.tmp.npz', out)
    print(f'done {out} {wall:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    import multiprocessing as mp
    phase = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    P = PLAN[phase]
    cids = sys.argv[3].split(',') if len(sys.argv) > 3 else P['cids']
    forks = [int(f) for f in os.environ.get('V7_FORKS', ','.join(map(str, FORKS))).split(',')]
    D = f'results/v7_{phase}'
    os.makedirs(D, exist_ok=True)
    J1 = [dict(kind=k, cid=c, seed=s, out=f'{D}/{c}__{k}__s{s}.npz') for c in cids for s in P['seeds']
          for k in ['Dbase', 'AC']]
    J2 = [dict(kind=k, cid=c, seed=s, tf=tf, base=f'{D}/{c}__Dbase__s{s}.npz', out=f'{D}/{c}__{k}{tf}__s{s}.npz')
          for c in cids for s in P['seeds'] for tf in forks for k in ['Dfork', 'Drestart']]
    with mp.get_context('fork').Pool(w, maxtasksperchild=1) as p:
        p.map(run, J1, chunksize=1)
        p.map(run, J2, chunksize=1)
    print('V7 DONE', phase, flush=True)
