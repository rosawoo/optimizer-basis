"""Driver for protocol v9 (positive control: superposed sparse features in an attention head).

python -m scripts.run_v9 pilot|final [config ...]
Per seed and configuration:
  base   ordinary Adam from initialization, steps 0 -> FORK (schedule length T)
  fork   from the FORK state, arms adam/adam_alt/rm/rev/proc, steps FORK -> T
  zero   from initialization, arms adam/rm/proc, steps 0 -> T; the adam arm carries the rotation-removed replay
"""
import json, os, sys, time
import torch
from src import attn_sparse as A

CONFIGS = {'two': dict(n=40, m=20, S=0.99, imp=0.97),      # two features per value coordinate (cf. C2)
           'dense': dict(n=40, m=20, S=0.95, imp=1.0),      # 5% active, equal importance (cf. C6)
           # secondary: the peak rate of the toy-model studies (the primary rate 0.016 is the attention default)
           'two64': dict(n=40, m=20, S=0.99, imp=0.97, lr=0.064),
           'dense64': dict(n=40, m=20, S=0.95, imp=1.0, lr=0.064)}
SEEDS = {'pilot': [9600, 9601], 'final': list(range(9620, 9636))}
FORK, T = 6000, 18000
FORK_ARMS = ['adam', 'adam_alt', 'rm', 'rev', 'proc']
ZERO_ARMS = ['adam', 'rm', 'proc']


def zero_state(cfg, seeds):
    Ps = [A.init(cfg, torch.Generator().manual_seed(s)) for s in seeds]
    P = {nm: torch.stack([p[nm] for p in Ps]) for nm in A.NAMES}
    P['M'] = {nm: torch.zeros_like(P[nm]) for nm in A.NAMES}
    P['V'] = {nm: torch.zeros_like(P[nm]) for nm in A.NAMES}
    P['t'] = 0
    return P


def eval_set(cfg, seeds, n=4096):
    d = [A.batch(cfg, n, torch.Generator().manual_seed(s + 999_999)) for s in seeds]
    return tuple(torch.stack([x[i] for x in d]) for i in range(3))


def tr(trace):
    keys = [k for k in trace[0] if k != 't']
    return dict(t=[r['t'] for r in trace], **{k: torch.stack([r[k] for r in trace], 1).tolist() for k in keys})


PRIMARY = ['two', 'dense']


def main(phase, names):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    seeds = SEEDS[phase]
    out = f'results/v9_{phase}'; os.makedirs(out, exist_ok=True)
    for name in names:
        cfg = A.Cfg(**CONFIGS[name])
        ev = eval_set(cfg, seeds)
        t0 = time.time()
        st0 = zero_state(cfg, seeds)
        base = A.run(cfg, seeds, ['adam'], st0, 0, FORK, T, ev, snap_every=500)
        bst = dict(base['end']['P']); bst['M'] = base['end']['M']; bst['V'] = base['end']['V']; bst['t'] = FORK
        Yfork = base['Yeval']
        print(name, 'base done', round(time.time() - t0), 's', flush=True)
        fk = A.run(cfg, seeds, FORK_ARMS, bst, FORK, T, T, ev, snap_every=500)
        print(name, 'fork done', round(time.time() - t0), 's', flush=True)
        zr = A.run(cfg, seeds, ZERO_ARMS, st0, 0, T, T, ev, snap_every=500, replay=True)
        print(name, 'zero done', round(time.time() - t0), 's', flush=True)
        res = dict(cfg=cfg.dict(), seeds=seeds, fork=FORK, T=T)
        for lab, r in [('base', base), ('fork', fk), ('zero', zr)]:
            res[lab] = dict(arm=r['arm'], sidx=r['sidx'].tolist(), trace=tr(r['trace']),
                            acc={k: v.tolist() for k, v in r['acc'].items()},
                            loss_eval=r['loss_eval'].tolist(), attn_j=r['attn_j'].tolist())
        torch.save(dict(fork_end={k: v.float() for k, v in fk['end']['P'].items()},
                        zero_end={k: v.float() for k, v in zr['end']['P'].items()}, Zr=zr['Zr'].float()),
                   f'{out}/{name}_params.pt')                       # small copy for the repository
        torch.save(dict(Yfork=Yfork, Yfork_eval=fk['Yeval'], Yzero_eval=zr['Yeval'],
                        fork_end={k: v for k, v in fk['end']['P'].items()},
                        zero_end={k: v for k, v in zr['end']['P'].items()}, Zr=zr['Zr']), f'{out}/{name}_tensors.pt')
        # direct prediction comparisons on the common eval set, % of ||Y_fork||
        Y = fk['Yeval']; A_ = len(FORK_ARMS)
        pair = {}
        for k, a in enumerate(fk['arm']):
            s = k // A_
            ref = Y[s * A_ + FORK_ARMS.index('adam')]
            pair.setdefault(a, []).append(((Y[k] - ref).norm() / Yfork[s].norm()).item())
        res['fork']['pair'] = pair
        res['fork']['drift'] = [((Y[k] - Yfork[k // A_]).norm() / Yfork[k // A_].norm()).item() for k in range(len(fk['arm']))]
        json.dump(res, open(f'{out}/{name}.json', 'w'))
        print(name, 'saved', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:] or list(CONFIGS))
