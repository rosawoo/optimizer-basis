"""Second exactly symmetric model (exploratory transfer test; plans/PROTOCOL_v4.md, Part C).

Untied linear encoder/decoder with output ReLU: h = E x (E: m x n), xhat = ReLU(D h + b) (D: n x m).
The loss is invariant under (E, D) -> (Q E, D Q^T) for Q in O(m), and more generally under
(A E, D A^{-1}) for A in GL(m): an extra, non-orthogonal scaling freedom that neither Adam nor SGD respects.
Feature i's encoder direction is column E[:, i]; its decoder direction is row D[i, :].

Checkpoint intervention mirroring Section 4: base Adam(0.064, 6000 steps, bias rate eta), then copies
started from (Q_k E*, D* Q_k^T), Q_0 = I, Q_1..4 Haar(Generator(s + 666_666)), optimizer state reset,
shared continuation batches (Generator(s + 444_444)), eta_c = 0.016 (Adam, scalar-v Adam) and SGD-m,
warmup 200, cosine to 0.1 over 12000 steps.
"""
import math
import torch
from .tms import sample, haar
from .optimizers import lr_factor

ARMS = ['adam', 'scalv', 'sgdm']


def fwd(E, D, b, x):
    return torch.relu(D @ (E @ x) + b)


def loss(cfg, y, x):
    I = (cfg.imp ** torch.arange(cfg.n, dtype=y.dtype)).view(1, -1, 1)
    return (I * (y - x) ** 2).sum(1).mean(1)


def adam_steps(P, G, M, V, t, lrs, b1=0.9, b2=0.999, scalar=None):
    for i, p in enumerate(P):
        M[i] = b1 * M[i] + (1 - b1) * G[i]
        V[i] = b2 * V[i] + (1 - b2) * G[i] ** 2
        p -= lrs[i] * (M[i] / (1 - b1 ** t)) / ((V[i] / (1 - b2 ** t)).sqrt() + 1e-8)


def train_base(cfg, seeds, lr=0.064, T=6000):
    K = len(seeds)
    E, D = [], []
    for s in seeds:
        g = torch.Generator().manual_seed(int(s))
        E.append(torch.randn(cfg.m, cfg.n, generator=g) / math.sqrt(cfg.n))
        D.append(torch.randn(cfg.n, cfg.m, generator=g) / math.sqrt(cfg.m))
    E, D, b = torch.stack(E), torch.stack(D), torch.zeros(K, cfg.n, 1)
    P = [E, D, b]
    M = [torch.zeros_like(p) for p in P]
    V = [torch.zeros_like(p) for p in P]
    gens = [torch.Generator().manual_seed(int(s) + 333_333) for s in seeds]
    for t in range(1, T + 1):
        x = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens])
        Pg = [p.clone().requires_grad_(True) for p in P]
        G = torch.autograd.grad(loss(cfg, fwd(*Pg, x), x).sum(), Pg)
        fac = lr_factor(t, T)
        with torch.no_grad():
            adam_steps(P, G, M, V, t, [lr * fac] * 3)
    return P


def continue_untied(cfg, seeds, base, eta_c=0.016, lr_sgd=0.4, T=12000, nrot=4, snap_t=(0, 12000)):
    E0, D0, b0 = base
    S = len(seeds)
    slots = [(a, k) for a in ARMS for k in range(nrot + 1)]
    A = len(slots)
    K = S * A
    sidx = torch.arange(K) // A
    arm = [slots[k % A][0] for k in range(K)]
    rk = [slots[k % A][1] for k in range(K)]
    Q = torch.stack([torch.stack([torch.eye(cfg.m)] + list(haar(nrot, cfg.m, torch.Generator().manual_seed(int(s) + 666_666))))
                     for s in seeds])
    R = torch.stack([Q[sidx[k], rk[k]] for k in range(K)])
    E = R @ E0[sidx]
    D = D0[sidx] @ R.transpose(1, 2)
    b = b0[sidx].clone()
    P = [E, D, b]
    M = [torch.zeros_like(p) for p in P]
    V = [torch.zeros_like(p) for p in P]
    vs = [torch.zeros(K, 1, 1) for _ in P]
    is_sgd = torch.tensor([a == 'sgdm' for a in arm]).view(-1, 1, 1)
    is_sc = torch.tensor([a == 'scalv' for a in arm]).view(-1, 1, 1)
    gens = [torch.Generator().manual_seed(int(s) + 444_444) for s in seeds]
    snaps = []
    if 0 in snap_t:
        snaps.append((0, [p.clone() for p in P]))
    for t in range(1, T + 1):
        xs = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gens])
        x = xs[sidx]
        Pg = [p.clone().requires_grad_(True) for p in P]
        G = torch.autograd.grad(loss(cfg, fwd(*Pg, x), x).sum(), Pg)
        fac = lr_factor(t, T)
        with torch.no_grad():
            for i in range(3):
                g = G[i]
                M_ad = 0.9 * M[i] + 0.1 * g
                M_sg = 0.9 * M[i] + g
                V[i] = 0.999 * V[i] + 0.001 * g * g
                vs[i] = 0.999 * vs[i] + 0.001 * (g * g).mean((1, 2), keepdim=True)
                mh = M_ad / (1 - 0.9 ** t)
                up_ad = mh / ((V[i] / (1 - 0.999 ** t)).sqrt() + 1e-8)
                # scalar second moment on the symmetric tensors E and D only; the bias keeps coordinatewise Adam
                up_sc = mh / ((vs[i] / (1 - 0.999 ** t)).sqrt() + 1e-8) if i < 2 else up_ad
                up = torch.where(is_sgd, lr_sgd * M_sg, eta_c * torch.where(is_sc, up_sc, up_ad))
                M[i] = torch.where(is_sgd, M_sg, M_ad)
                P[i] -= fac * up
        if t in snap_t:
            snaps.append((t, [p.clone() for p in P]))
    return dict(arm=arm, rot=rk, seed=[int(seeds[i]) for i in sidx], R=R, snaps=snaps)
