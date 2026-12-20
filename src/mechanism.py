"""Orbit-tangent decomposition of optimizer updates in the tied L-TMS (exploratory; review response).

The loss is invariant under W -> QW, Q in O(m). The tangent space of the symmetry orbit at W is
{Omega W : Omega^T = -Omega}. Each applied update dW is split as
    dW = Omega W + (dW - Omega W),   Omega = argmin_{skew} ||dW - Omega W||_F,
solved in closed form: Omega S + S Omega = dW W^T - W dW^T with S = W W^T (eigenbasis of S).
The alignment change of the step is attributed as
    rot  = FL(expm(Omega) W) - FL(W)          (a pure rotation: same function),
    geom = FL(W + dW) - FL(expm(Omega) W),
which telescopes exactly to FL(W_T) - FL(W_0) over training. For plain gradients of an exactly
invariant loss, the gradient is orthogonal to the orbit, so the rotational part of SGD without
momentum is zero; momentum adds only the lag between steps. Adam's per-coordinate normalization
can create a rotational part.
"""
import math
import torch
from .tms import sample, forward, loss_per_model, fl_stat
from .optimizers import lr_factor


def orbit_split(W, dW):
    """W, dW: (K, m, n) float64. Returns Omega (K, m, m)."""
    S = W @ W.transpose(1, 2)
    C = dW @ W.transpose(1, 2) - W @ dW.transpose(1, 2)
    s, U = torch.linalg.eigh(S)
    Ct = U.transpose(1, 2) @ C @ U
    Om = U @ (Ct / (s.unsqueeze(2) + s.unsqueeze(1)).clamp_min(1e-12)) @ U.transpose(1, 2)
    return 0.5 * (Om - Om.transpose(1, 2))


def run_mech(cfg, slots, T, data_offset=333_333, log_every=250, cosine=True, lr_bias=0.3):
    """slots: list of dict(seed, opt in {'adam','sgd'}, lr, init_scale). Bias lr = lr_bias * lr (as in Study 2). Fresh minibatches of size cfg.B
    per seed (shared by every slot of that seed). Returns per-slot logs."""
    K = len(slots)
    seeds = sorted({s['seed'] for s in slots})
    si = {s: i for i, s in enumerate(seeds)}
    sidx = torch.tensor([si[s['seed']] for s in slots])
    W = torch.stack([s.get('init_scale', 1.0) * torch.randn(cfg.m, cfg.n, generator=torch.Generator().manual_seed(int(s['seed'])))
                     / math.sqrt(cfg.n) for s in slots]).requires_grad_(True)
    b = torch.zeros(K, cfg.n, 1, requires_grad=True)
    P = [W, b]
    M = [torch.zeros_like(p) for p in P]
    V = [torch.zeros_like(p) for p in P]
    is_adam = torch.tensor([s['opt'] == 'adam' for s in slots])
    lr = torch.tensor([float(s['lr']) for s in slots])
    gens = [torch.Generator().manual_seed(int(s) + data_offset) for s in seeds]
    acc = dict(rot=torch.zeros(K, dtype=torch.float64), geom=torch.zeros(K, dtype=torch.float64))
    win = dict(rotsq=torch.zeros(K, dtype=torch.float64), sq=torch.zeros(K, dtype=torch.float64),
               cos_sign=torch.zeros(K, dtype=torch.float64), rot=torch.zeros(K, dtype=torch.float64),
               geom=torch.zeros(K, dtype=torch.float64), n=0)
    logs = [[] for _ in range(K)]
    with torch.no_grad():
        FL0, _ = fl_stat(W.double())
    for k in range(K):
        logs[k].append(dict(t=0, FL=float(FL0[k]), cum_rot=0.0, cum_geom=0.0))
    for t in range(1, T + 1):
        xs = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens])
        x = xs[sidx]
        _, y = forward(cfg, (W, b), x)
        L = loss_per_model(cfg, y, x)
        gs = torch.autograd.grad(L.sum(), P)
        fac = lr_factor(t, T, cosine=cosine)
        with torch.no_grad():
            W_old = W.detach().double().clone()
            for i, p in enumerate(P):
                sh = (-1,) + (1,) * (p.dim() - 1)
                g = gs[i]
                mA = M[i] * 0.9 + 0.1 * g
                vA = V[i] * 0.999 + 0.001 * g * g
                upA = (mA / (1 - 0.9 ** t)) / ((vA / (1 - 0.999 ** t)).sqrt() + 1e-8)
                mS = M[i] * 0.9 + g
                ad = is_adam.view(sh)
                M[i] = torch.where(ad, mA, mS)
                V[i] = torch.where(ad, vA, V[i])
                p.sub_((1.0 if i == 0 else lr_bias) * lr.view(sh) * fac * torch.where(ad, upA, mS))
                if i == 0:
                    gW = g.double()
            W_new = W.detach().double()
            dW = W_new - W_old
            Om = orbit_split(W_old, dW)
            W_rot = torch.linalg.matrix_exp(Om) @ W_old
            f_old, _ = fl_stat(W_old)
            f_rot, _ = fl_stat(W_rot)
            f_new, _ = fl_stat(W_new)
            r, gm = f_rot - f_old, f_new - f_rot
            acc['rot'] += r
            acc['geom'] += gm
            rp = Om @ W_old
            win['rotsq'] += (rp ** 2).flatten(1).sum(1)
            win['sq'] += (dW ** 2).flatten(1).sum(1)
            sg = -torch.sign(gW)
            win['cos_sign'] += (dW * sg).flatten(1).sum(1) / (dW.flatten(1).norm(dim=1) * sg.flatten(1).norm(dim=1)).clamp_min(1e-30)
            win['rot'] += r
            win['geom'] += gm
            win['n'] += 1
        if t % log_every == 0 or t == T:
            with torch.no_grad():
                FL, nrep = fl_stat(W.detach().double())
            for k in range(K):
                logs[k].append(dict(t=t, FL=float(FL[k]), loss=float(L[k]), cum_rot=float(acc['rot'][k]),
                                    cum_geom=float(acc['geom'][k]),
                                    rot_frac=float(win['rotsq'][k] / max(float(win['sq'][k]), 1e-300)),
                                    cos_sign=float(win['cos_sign'][k] / win['n']),
                                    win_rot=float(win['rot'][k]), win_geom=float(win['geom'][k]), nrep=float(nrep[k])))
            for kk in ['rotsq', 'sq', 'cos_sign', 'rot', 'geom']:
                win[kk].zero_()
            win['n'] = 0
    return logs, W.detach(), b.detach()
