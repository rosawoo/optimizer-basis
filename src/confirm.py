"""Confirmatory study (plans/CONFIRMATORY.md) helpers.

train_confirm: identical to src.tms.train (same RNG streams, same logging) plus an optional
fixed batch (noiseless arm): one batch of `fixed_batch` samples drawn once from
Generator(fixed_batch_seed) and reused at every step.

phi_z: z-score of Adam's adaptive-sharpness proxy Phi(W) = sum_ij sqrt(E_x[g_ij^2]) in the
given frame vs Haar-rotated frames (same formula as analysis/attack/phi.py, chunked over
probe samples to bound memory).
"""
import time
import torch
from .tms import (sample, effective, forward, loss_per_model, init_params, fl_stat, fl_null,
                  atilde, relu_metrics, haar)
from .optimizers import StackedOpt, lr_factor


def train_confirm(cfg, arm, lrs, seeds, data_seed, rot=False, eps=1e-8, lr_bias=0.3,
                  probe_seed=999, null_seed=4242, fixed_batch=None, fixed_batch_seed=None):
    K = len(seeds)
    P, isM, R = init_params(cfg, seeds, rot)
    lr = torch.tensor(lrs, dtype=torch.float32)
    opt = StackedOpt(arm, P, isM, lr, eps=eps, lr_bias=lr_bias)
    gen = torch.Generator().manual_seed(int(data_seed))
    pg = torch.Generator().manual_seed(probe_seed)
    xp = sample(cfg, K, cfg.n_probe, pg)
    ng = torch.Generator().manual_seed(null_seed)
    xfix = None
    if fixed_batch is not None:
        xfix = sample(cfg, K, fixed_batch, torch.Generator().manual_seed(int(fixed_batch_seed)))
    logs = [[] for _ in range(K)]
    for t in range(1, cfg.T + 1):
        x = xfix if xfix is not None else sample(cfg, K, cfg.B, gen)
        E = effective(cfg, P, R)
        _, y = forward(cfg, E, x)
        L = loss_per_model(cfg, y, x)
        gs = torch.autograd.grad(L.sum(), P)
        opt.step(gs, lr_factor(t, cfg.T))
        if t % cfg.log_every == 0 or t == cfg.T:
            with torch.no_grad():
                E = effective(cfg, P, R)
                _, yp = forward(cfg, E, xp)
                Lp = loss_per_model(cfg, yp, xp)
                rec = dict(t=t, loss=Lp)
                if cfg.model == 'ltms':
                    W = E[0]
                    FL, nrep = fl_stat(W)
                    FL0 = fl_null(W, ng)
                    rec.update(FL=FL, FL0=FL0, At=atilde(FL, FL0), nrep=nrep)
                    if rot:
                        FLr, _ = fl_stat(P[0])
                        rec.update(FL_R=FLr, At_R=atilde(FLr, FL0))
                else:
                    MS, dead, nrep = relu_metrics(cfg, E, xp)
                    rec.update(MS=MS, dead=dead, nrep=nrep)
                for k in range(K):
                    logs[k].append({key: (v if key == 't' else float(v[k])) for key, v in rec.items()})
    return logs, P, R


@torch.no_grad()
def grad_second_moment(cfg, W, b, x, chunk=1024):
    """L-TMS per-sample gradient second moments. W (K,m,n), b (K,n,1), x (K,n,B).
    Returns M (K,n,m,m) with M[k,i,j,l] = E_x[g_ji g_li] (g = dL_x/dW)."""
    K, m, n = W.shape
    I = (cfg.imp ** torch.arange(n, dtype=W.dtype)).view(1, -1, 1)
    M = torch.zeros(K, n, m, m, dtype=W.dtype)
    B = x.shape[2]
    for s in range(0, B, chunk):
        xc = x[:, :, s:s + chunk]
        h = W @ xc
        pre = W.transpose(1, 2) @ h + b
        y = torch.relu(pre)
        r = 2 * I * (y - xc) * (pre > 0)
        Wr = W @ r
        G = (h.transpose(1, 2)[:, :, :, None] * r.transpose(1, 2)[:, :, None, :]
             + Wr.transpose(1, 2)[:, :, :, None] * xc.transpose(1, 2)[:, :, None, :])  # (K,b,m,n)
        M += torch.einsum('kbjn,kbln->knjl', G, G)
    return M / B


def phi_of(M, Q):
    """Phi in frame Q (K,m,m): sum_{i,j} sqrt((Q M_i Q^T)_jj)."""
    d = torch.einsum('kja,knab,kjb->knj', Q, M, Q).clamp_min(0)
    return d.sqrt().sum((1, 2))


@torch.no_grad()
def phi_z(cfg, W, b, probe_seed=9999, nprobe=8192, nrot=64, rot_seed=9999):
    """z_Phi = (Phi(own) - mean Haar Phi) / sd Haar Phi; also rel = Phi(own)/mean - 1."""
    K, m, n = W.shape
    x = sample(cfg, K, nprobe, torch.Generator().manual_seed(probe_seed)).to(W.dtype)
    M = grad_second_moment(cfg, W, b, x)
    p0 = phi_of(M, torch.eye(m, dtype=W.dtype).expand(K, m, m))
    g = torch.Generator().manual_seed(rot_seed)
    pn = torch.stack([phi_of(M, haar(K, m, g).to(W.dtype)) for _ in range(nrot)])
    return (p0 - pn.mean(0)) / pn.std(0), p0 / pn.mean(0) - 1
