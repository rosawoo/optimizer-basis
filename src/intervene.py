"""Haar-rotated checkpoint intervention (new study, protocol plans/PROTOCOL_v3.md).

1. Base: per seed s, Adam(eta_b) for T_b steps with the standard schedule (warmup 200, cosine to 0.1),
   init Generator(s), fresh B=512 samples from Generator(s + 333_333).
2. Continuation: copies of the converged checkpoint (W*, b*) per seed:
   - 'cont'     : Adam, W*, optimizer state retained (continuation control, no restart)
   - 'reset_I'  : Adam, W*, optimizer state reset to zero (unrotated restart control)
   - 'reset_Hk' : Adam, Q_k W*, state reset; Q_k ~ Haar(m), Generator(s + 666_666), k = 1..4
   - 'sgd_I', 'sgd_H1': SGD-m (0.9) from W* and Q_1 W*, state reset (equivariant optimizer check)
   All copies of a seed see identical continuation minibatches (Generator(s + 444_444)) and the same
   schedule (warmup 200, cosine to 0.1 over T_c). Q W* has exactly the same predictions as W*.
3. Snapshots of (W, b) of every slot every `snap` steps are saved for offline geometry analysis.
"""
import math
import torch
from .tms import sample, forward, loss_per_model, fl_stat, fl_null, atilde, haar
from .optimizers import lr_factor

ARMS = ['cont', 'reset_I', 'reset_H1', 'reset_H2', 'reset_H3', 'reset_H4', 'sgd_I', 'sgd_H1']


def adam_train(cfg, seeds, lr, T, data_offset=333_333):
    """Per-seed independent base training. Returns W, b, m, v (state), t."""
    K = len(seeds)
    W = torch.stack([torch.randn(cfg.m, cfg.n, generator=torch.Generator().manual_seed(int(s))) / math.sqrt(cfg.n)
                     for s in seeds]).requires_grad_(True)
    b = torch.zeros(K, cfg.n, 1, requires_grad=True)
    P = [W, b]
    M = [torch.zeros_like(p) for p in P]
    V = [torch.zeros_like(p) for p in P]
    gens = [torch.Generator().manual_seed(int(s) + data_offset) for s in seeds]
    for t in range(1, T + 1):
        x = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens])
        _, y = forward(cfg, (W, b), x)
        gs = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), P)
        fac = lr_factor(t, T)
        with torch.no_grad():
            for i, p in enumerate(P):
                M[i].mul_(0.9).add_(gs[i], alpha=0.1)
                V[i].mul_(0.999).addcmul_(gs[i], gs[i], value=0.001)
                p.sub_(lr * fac * (M[i] / (1 - 0.9 ** t)) / ((V[i] / (1 - 0.999 ** t)).sqrt() + 1e-8))
    return W.detach(), b.detach(), [m.detach() for m in M], [v.detach() for v in V], T


def continue_copies(cfg, seeds, W0, b0, M0, V0, t0, lr_adam, lr_sgd, T, snap=500, test_seed=424242,
                    n_test=32768, null_seed=4242, nrot_copies=4):
    S, A = len(seeds), len(ARMS)
    K = S * A
    sidx = torch.arange(K) // A
    arm = [ARMS[k % A] for k in range(K)]
    Q = torch.stack([torch.stack([torch.eye(cfg.m)] + list(haar(nrot_copies, cfg.m,
                     torch.Generator().manual_seed(int(s) + 666_666)))) for s in seeds])  # (S, 1+r, m, m)
    qi = {'cont': 0, 'reset_I': 0, 'sgd_I': 0, 'sgd_H1': 1}
    qi.update({f'reset_H{k}': k for k in range(1, nrot_copies + 1)})
    Rk = torch.stack([Q[sidx[k], qi[arm[k]]] for k in range(K)])
    W = (Rk @ W0[sidx]).clone().requires_grad_(True)
    b = b0[sidx].clone().requires_grad_(True)
    P = [W, b]
    is_adam = torch.tensor([not a.startswith('sgd') for a in arm])
    keep = torch.tensor([a == 'cont' for a in arm])
    M = [torch.where(keep.view(-1, 1, 1), M0[i][sidx], 0.) for i in range(2)]
    V = [torch.where(keep.view(-1, 1, 1), V0[i][sidx], 0.) for i in range(2)]
    tt = torch.where(keep, torch.tensor(float(t0)), torch.tensor(0.))
    lr = torch.where(is_adam, torch.tensor(lr_adam), torch.tensor(lr_sgd))
    gens = [torch.Generator().manual_seed(int(s) + 444_444) for s in seeds]
    xt = sample(cfg, 1, n_test, torch.Generator().manual_seed(test_seed))[0]
    xtest = xt.unsqueeze(0).expand(K, -1, -1)
    ng = torch.Generator().manual_seed(null_seed)
    snaps_W, snaps_b, snap_t, logs = [], [], [], [[] for _ in range(K)]

    def record(t):
        with torch.no_grad():
            snaps_W.append(W.detach().clone()); snaps_b.append(b.detach().clone()); snap_t.append(t)
            _, y = forward(cfg, (W, b), xtest)
            L = loss_per_model(cfg, y, xtest)
            FL, _ = fl_stat(W)
            At = atilde(FL, fl_null(W, ng))
            for k in range(K):
                logs[k].append(dict(t=t, test_loss=float(L[k]), At=float(At[k])))

    record(0)
    for t in range(1, T + 1):
        xs = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens])
        x = xs[sidx]
        _, y = forward(cfg, (W, b), x)
        gs = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), P)
        fac = lr_factor(t, T)
        tt += 1
        with torch.no_grad():
            for i, p in enumerate(P):
                sh = (-1, 1, 1)
                g = gs[i]
                mA = M[i] * 0.9 + 0.1 * g
                vA = V[i] * 0.999 + 0.001 * g * g
                upA = (mA / (1 - 0.9 ** tt).view(sh)) / ((vA / (1 - 0.999 ** tt).view(sh)).sqrt() + 1e-8)
                mS = M[i] * 0.9 + g
                ad = is_adam.view(sh)
                M[i] = torch.where(ad, mA, mS)
                V[i] = torch.where(ad, vA, V[i])
                p.sub_(lr.view(sh) * fac * torch.where(ad, upA, mS))
        if t % snap == 0 or t == T:
            record(t)
    return dict(logs=logs, arm=arm, seed=[int(seeds[i]) for i in sidx], R=Rk,
                W=torch.stack(snaps_W), b=torch.stack(snaps_b), t=snap_t)
