"""Protocol v8 Part F: forecast the direction of rotational drift from the state at an origin (plans/PROTOCOL_v8.md).
Usage: python scripts/run_forecast.py {v7|v8} [workers]   -> results/forecast_{phase}/rows.csv"""
import os, sys, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
from scripts.run_v7 import cfg_of, load_state, T_D
from src.tms import sample, forward, loss_per_model
from src.optimizers import lr_factor
from src.continuation import eig_S, skew_solve, procrustes_R

HS = [1, 10, 50, 250]
NEAR0 = 1e-7


def Fsm(W, rep):
    U = W[:, rep]
    return ((U ** 4).sum(0) / (U ** 2).sum(0) ** 2).mean()


def gradF(W, rep):
    Wg = W.clone().requires_grad_(True)
    return torch.autograd.grad(Fsm(Wg, rep), Wg)[0]


def PT(W, X):
    s, U = eig_S(W[None])
    return (skew_solve(W[None], X[None], s, U) @ W[None])[0]


def grad_batch(cfg, W, b, x):
    Wg, bg = W.float().clone().requires_grad_(True), b.float().clone().requires_grad_(True)
    _, y = forward(cfg, (Wg[None], bg[None]), x[None])
    gW, gb = torch.autograd.grad(loss_per_model(cfg, y, x[None]).sum(), [Wg, bg])
    return gW.double(), gb.double()


def one(job):
    torch.set_num_threads(1)
    cid, s, tf, bpath = job
    cfg = cfg_of(cid)
    base = np.load(bpath)
    st, tbc, g = load_state(base, tf)
    W, b = st['W'].double(), st['b'].double()
    M, V = st['MW'].double(), st['VW'].double()
    Mb, Vb = st['Mb'].double(), st['Vb'].double()
    nr = W.norm(dim=0)
    rep = nr > 0.5 * nr.max()
    gF = gradF(W, rep)
    PgF = PT(W, gF)
    lr1 = 0.064 * lr_factor(tf + 1, T_D)
    bc1, bc2 = 1 - 0.9 ** tbc, 1 - 0.999 ** tbc
    Ds = -lr1 * (M / bc1) / ((V / bc2).sqrt() + 1e-8)
    gp = torch.Generator().manual_seed(int(s) * 13 + tf + 99)
    G = [grad_batch(cfg, W, b, sample(cfg, 1, cfg.B, gp)[0])[0] for _ in range(32)]
    gm = torch.stack(G).mean(0)
    g2 = (torch.stack(G) ** 2).mean(0)
    b1, b2 = 1 - 0.9 ** (tbc + 1), 1 - 0.999 ** (tbc + 1)
    De = -lr1 * ((0.9 * M + 0.1 * gm) / b1) / (((0.999 * V + 0.001 * g2) / b2).sqrt() + 1e-8)
    t = list(base['t'])
    Wp = torch.tensor(base['W'][t.index(tf - 500), 0], dtype=torch.float64)
    R = procrustes_R(W[None], Wp[None])[0]          # argmin ||R W_prev - W_origin||
    F0 = float(Fsm(W, rep))
    pred = dict(state=float((PgF * Ds).sum()), expect=float((PgF * De).sum()), sign=float((PgF * -torch.sign(gm)).sum()),
                prev=float((gF * ((0.5 * (R - R.T)) @ W)).sum()), geom=float((PgF * PgF).sum()))
    rows = []
    Rcum = 0.0
    Wc, bc_ = W.clone(), b.clone()
    tb = tbc
    for k in range(1, max(HS) + 1):
        x = sample(cfg, 1, cfg.B, g)[0]
        gW, gb = grad_batch(cfg, Wc, bc_, x)
        M = 0.9 * M + 0.1 * gW; Mb = 0.9 * Mb + 0.1 * gb
        V = 0.999 * V + 0.001 * gW * gW; Vb = 0.999 * Vb + 0.001 * gb * gb
        tb += 1
        lr = 0.064 * lr_factor(tf + k, T_D)
        D = -lr * (M / (1 - 0.9 ** tb)) / ((V / (1 - 0.999 ** tb)).sqrt() + 1e-8)
        Db = -lr * (Mb / (1 - 0.9 ** tb)) / ((Vb / (1 - 0.999 ** tb)).sqrt() + 1e-8)
        s_, U_ = eig_S(Wc[None])
        Om = skew_solve(Wc[None], D[None], s_, U_)[0]
        Rcum += float(Fsm(torch.linalg.matrix_exp(Om) @ Wc, rep) - Fsm(Wc, rep))
        Wc = Wc + D; bc_ = bc_ + Db
        if k in HS:
            rows.append(dict(cid=cid, seed=s, origin=tf, h=k, R=Rcum, total=float(Fsm(Wc, rep)) - F0, F0=F0, **pred))
    return rows


if __name__ == '__main__':
    import pandas as pd
    from multiprocessing import Pool
    phase = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if phase == 'v7':
        jobs = [(c, s, tf, f'results/v7_final/{c}__Dbase__s{s}.npz') for c in ['C2', 'C6', 'C1']
                for s in range(7800, 7816) for tf in [1500, 3000, 6000, 12000]]
    else:
        jobs = [(c, s, 6000, f'results/v8_final/{c}__Dbase__s{s}.npz') for c in ['C2', 'C6', 'C1']
                for s in range(7900, 7916)]
    with Pool(w) as p:
        out = p.map(one, jobs, chunksize=1)
    os.makedirs(f'results/forecast_{phase}', exist_ok=True)
    pd.DataFrame([r for o in out for r in o]).to_csv(f'results/forecast_{phase}/rows.csv', index=False)
    print('FORECAST DONE', phase, flush=True)
