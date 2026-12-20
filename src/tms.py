"""Paper A toy models (K-stacked): L-TMS (tied, linear hidden), R-AE, ABS.

Hidden-side rotated parameterization (Adam-rotH): W1 = R W1', b1 = R b1',
W2 = W2' R^T (for L-TMS tied: W = R W'). R ~ Haar(m), fixed per run.
"""
import math
import time
import torch
from .optimizers import StackedOpt, lr_factor


def haar(K, m, gen):
    Q, Rr = torch.linalg.qr(torch.randn(K, m, m, generator=gen))
    return Q * torch.sign(torch.diagonal(Rr, dim1=1, dim2=2)).unsqueeze(1)


class Cfg:
    def __init__(self, model='ltms', n=40, m=10, S=0.99, imp=0.97, B=512, T=6000,
                 log_every=250, n_probe=4096):
        self.model, self.n, self.m, self.S, self.imp = model, n, m, S, imp
        self.B, self.T, self.log_every, self.n_probe = B, T, log_every, n_probe

    def d(self):
        return dict(model=self.model, n=self.n, m=self.m, S=self.S, imp=self.imp,
                    B=self.B, T=self.T)


def sample(cfg, K, B, gen):
    u = torch.rand(K, cfg.n, B, generator=gen)
    mask = torch.rand(K, cfg.n, B, generator=gen) > cfg.S
    if cfg.model == 'abs':
        u = 2 * u - 1
    return u * mask


def target(cfg, x):
    return x.abs() if cfg.model == 'abs' else x


def init_params(cfg, seeds, rot):
    """Per-slot init from per-slot seed. Returns (params, is_matrix, R)."""
    K, n, m = len(seeds), cfg.n, cfg.m
    W1, W2, R = [], [], []
    for s in seeds:
        g = torch.Generator().manual_seed(int(s))
        W1.append(torch.randn(m, n, generator=g) / math.sqrt(n))
        W2.append(torch.randn(n, m, generator=g) / math.sqrt(m))
        gr = torch.Generator().manual_seed(int(s) + 7_777_777)
        R.append(haar(1, m, gr)[0] if rot else torch.eye(m))
    W1, W2, R = torch.stack(W1), torch.stack(W2), torch.stack(R)
    Rt = R.transpose(1, 2)
    # primed params chosen so that the effective init equals the unrotated one (paired)
    if cfg.model == 'ltms':
        P = [Rt @ W1, torch.zeros(K, n, 1)]
        isM = [True, False]
    else:
        P = [Rt @ W1, torch.zeros(K, m, 1), W2 @ R, torch.zeros(K, n, 1)]
        isM = [True, False, True, False]
    for p in P:
        p.requires_grad_(True)
    return P, isM, R


def effective(cfg, P, R):
    if cfg.model == 'ltms':
        return (R @ P[0], P[1])
    return (R @ P[0], R @ P[1], P[2] @ R.transpose(1, 2), P[3])


def forward(cfg, E, x):
    if cfg.model == 'ltms':
        W, b = E
        h = W @ x
        return h, torch.relu(W.transpose(1, 2) @ h + b)
    W1, b1, W2, b2 = E
    h = torch.relu(W1 @ x + b1)
    return h, torch.relu(W2 @ h + b2)


def loss_per_model(cfg, y, x):
    I = (cfg.imp ** torch.arange(cfg.n, dtype=y.dtype)).view(1, -1, 1)
    return (I * (y - target(cfg, x)) ** 2).sum(1).mean(1)


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------

def fl_stat(W):
    """Feature localization: mean over represented features of max_j W_ji^2/sum_j W_ji^2.
    W: (K, m, n). Represented: ||W_:,i|| > 0.5 max_i ||W_:,i||."""
    nrm = W.norm(dim=1)
    rep = nrm > 0.5 * nrm.max(1, keepdim=True).values
    FL = (W ** 2).max(1).values / (W ** 2).sum(1).clamp_min(1e-30)
    return (FL * rep).sum(1) / rep.sum(1).clamp_min(1), rep.float().sum(1)


def fl_null(W, gen, n_rot=64):
    K, m, _ = W.shape
    acc = torch.zeros(K)
    for _ in range(n_rot):
        acc += fl_stat(haar(K, m, gen) @ W)[0]
    return acc / n_rot


def atilde(A, A0):
    return (A - A0) / (1 - A0)


@torch.no_grad()
def relu_metrics(cfg, E, xp):
    """Raw activation MS over alive units, dead fraction, nrep."""
    W1, b1, W2, b2 = E
    K, m, n = W1.shape
    h0 = torch.relu(b1)  # (K,m,1)
    amps = [0.5, -0.5] if cfg.model == 'abs' else [0.5]
    r = None
    outs = []
    for c in amps:
        hc = torch.relu(W1 * c + b1)  # (K,m,n): column i = h(c e_i)
        rc = (hc - h0).abs()
        r = rc if r is None else torch.maximum(r, rc)
        outs.append(torch.relu(W2 @ hc + b2))  # (K,n,n) column i = y(c e_i)
    tot = r.sum(2)
    hp = torch.relu(W1 @ xp + b1)
    alive = (tot > 1e-3 * tot.max(1, keepdim=True).values) & ((hp > 0).float().mean(2) >= 1e-3)
    ms = r.max(2).values / tot.clamp_min(1e-30)
    na = alive.float().sum(1)
    MS = (ms * alive).sum(1) / na.clamp_min(1)
    MS = torch.where(na > 0, MS, torch.full_like(MS, float('nan')))
    rep = None
    for o in outs:
        ri = torch.diagonal(o, dim1=1, dim2=2) > 0.25
        rep = ri if rep is None else (rep & ri)
    return MS, 1 - na / m, rep.float().sum(1)


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------

def train(cfg, arm, lrs, seeds, data_seed, rot=False, eps=1e-8, lr_bias=0.3,
          probe_seed=999, null_seed=4242, verbose=False, return_opt=False):
    """Train K=len(seeds) models; lrs: list (K,). Returns list of per-slot logs."""
    K = len(seeds)
    P, isM, R = init_params(cfg, seeds, rot)
    lr = torch.tensor(lrs, dtype=torch.float32)
    opt = StackedOpt(arm, P, isM, lr, eps=eps, lr_bias=lr_bias)
    gen = torch.Generator().manual_seed(int(data_seed))
    pg = torch.Generator().manual_seed(probe_seed)
    xp = sample(cfg, K, cfg.n_probe, pg)
    ng = torch.Generator().manual_seed(null_seed)
    logs = [[] for _ in range(K)]
    t0 = time.time()
    for t in range(1, cfg.T + 1):
        x = sample(cfg, K, cfg.B, gen)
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
    if verbose:
        print(f'{arm} rot={rot} K={K} {time.time() - t0:.1f}s', flush=True)
    if return_opt:
        return logs, P, R, opt
    return logs, P, R
