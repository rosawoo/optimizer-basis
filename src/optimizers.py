"""Optimizers for K-stacked models (leading dim K = independent models).

Every param tensor has shape (K, ...). Learning rates are per-model tensors of
shape (K,) broadcast over the remaining dims. All arms are written out by hand so
that the exact update rule is auditable.
"""
import math
import torch

# ----------------------------------------------------------------------------
# spectral maps (act on a batch of matrices (K, r, c))
# ----------------------------------------------------------------------------

def fro(X):
    return X.flatten(1).norm(dim=1).clamp_min(1e-30)[:, None, None]


def polar(G):
    """Exact polar factor U V^T (orthogonal / semi-orthogonal)."""
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    return U @ Vh


def ns5(G, steps=5):
    """Keller Jordan's quintic Newton-Schulz iteration (Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / fro(G)
    tr = X.shape[1] > X.shape[2]
    if tr:
        X = X.transpose(1, 2)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        X = a * X + (b * A + c * A @ A) @ X
    return X.transpose(1, 2) if tr else X


def kaon_chaos(G, steps=5, lam=4.1):
    """Algorithm 2 of arXiv 2605.11181 (verbatim): X <- lam (I-XX^T)^2 X, /1.175."""
    X = G / fro(G)
    tr = X.shape[1] > X.shape[2]
    if tr:
        X = X.transpose(1, 2)
    I = torch.eye(X.shape[1], dtype=X.dtype)
    for _ in range(steps):
        A = I - X @ X.transpose(1, 2)
        X = lam * (A @ A) @ X
    X = X / 1.175
    return X.transpose(1, 2) if tr else X


def kaon_scalar(s, steps=5, lam=4.1):
    """Scalar version of kaon_chaos acting on normalized singular values."""
    x = s.clone()
    for _ in range(steps):
        x = lam * (1 - x * x) ** 2 * x
    return x / 1.175


def kaon_iid(G, gen=None):
    """U diag(s) V^T with s ~ U(0,1) iid, fresh each call."""
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    s = torch.rand(S.shape, generator=gen, dtype=G.dtype)
    return (U * s[:, None, :]) @ Vh


def freon(G, c, floor=1e-4):
    """U diag(sigma^{1-2c}) V^T; floor sigma >= floor*sigma_1 when c>0.5."""
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    S = S.clamp_min(1e-30)
    if c > 0.5:
        S = torch.maximum(S, floor * S[:, :1])
    return (U * (S ** (1 - 2 * c))[:, None, :]) @ Vh


def normalize_to(D, target):
    return D * (target / fro(D))


# ----------------------------------------------------------------------------
# schedule
# ----------------------------------------------------------------------------

def lr_factor(t, T, warmup=200, final=0.1, cosine=True):
    if t <= warmup:
        return t / warmup
    if not cosine:
        return 1.0
    p = (t - warmup) / max(1, T - warmup)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * p))


# ----------------------------------------------------------------------------
# Paper A optimizers (generic per-tensor rules; matrices vs vectors)
# ----------------------------------------------------------------------------

class StackedOpt:
    """arm in {'sgdm','adam','signum','muon_polar','muon_ns5'}.

    params: list of tensors (K, ...); is_matrix: list of bools (matrix params get
    the spectral rule in muon arms; vectors get SGD-m with lr_bias to preserve
    hidden-rotation equivariance).
    lr: tensor (K,). For muon arms lr_bias: tensor (K,) or float.
    """

    def __init__(self, arm, params, is_matrix, lr, eps=1e-8, betas=(0.9, 0.999),
                 lr_bias=None, mom=0.9, muon_mom=0.95):
        self.arm, self.params, self.is_matrix = arm, params, is_matrix
        self.lr = lr
        self.eps, self.b1, self.b2 = eps, betas[0], betas[1]
        self.mom, self.muon_mom = mom, muon_mom
        self.lr_bias = lr_bias
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params] if arm == 'adam' else None
        self.t = 0

    @staticmethod
    def _bc(x, p):
        return x.view(-1, *([1] * (p.dim() - 1)))

    @torch.no_grad()
    def step(self, grads, factor=1.0):
        self.t += 1
        t = self.t
        for i, (p, g) in enumerate(zip(self.params, grads)):
            lr = self._bc(self.lr, p) * factor
            a = self.arm
            if a == 'sgdm':
                self.m[i].mul_(self.mom).add_(g)
                p.sub_(lr * self.m[i])
            elif a == 'adam':
                self.m[i].mul_(self.b1).add_(g, alpha=1 - self.b1)
                self.v[i].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                mh = self.m[i] / (1 - self.b1 ** t)
                vh = self.v[i] / (1 - self.b2 ** t)
                p.sub_(lr * mh / (vh.sqrt() + self.eps))
            elif a == 'signum':
                self.m[i].mul_(self.mom).add_(g, alpha=1 - self.mom)
                p.sub_(lr * torch.sign(self.m[i]))
            elif a in ('muon_polar', 'muon_ns5'):
                if self.is_matrix[i]:
                    self.m[i].mul_(self.muon_mom).add_(g)
                    n = g + self.muon_mom * self.m[i]
                    D = polar(n) if a == 'muon_polar' else ns5(n)
                    scale = math.sqrt(max(1.0, p.shape[1] / p.shape[2]))
                    p.sub_(lr * scale * D)
                else:
                    lb = self.lr_bias
                    lb = self._bc(lb, p) * factor if torch.is_tensor(lb) else lb * factor
                    self.m[i].mul_(self.mom).add_(g)
                    p.sub_(lb * self.m[i])
            else:
                raise ValueError(a)


# ----------------------------------------------------------------------------
# Paper B: single-matrix spectral-shape optimizers
# ----------------------------------------------------------------------------

B_ARMS = ['sgd', 'adam', 'polar', 'muon_ns5', 'normsgd', 'kaon_chaos', 'kaon_iid',
          'freon_0.25', 'freon_0.75']


class MatrixOpt:
    """Update W (K,d,d) <- W - lr * D.  Spectral arms: Nesterov N = G + beta M,
    M <- beta M + G (beta=0.95) and ||D||_F = sqrt(r) (r = min(d_out,d_in))."""

    def __init__(self, arm, W, lr, gen=None):
        self.arm, self.W, self.lr, self.gen = arm, W, lr, gen
        self.M = torch.zeros_like(W)
        self.V = torch.zeros_like(W) if arm == 'adam' else None
        self.t = 0
        self.r = min(W.shape[1], W.shape[2])

    def direction(self, G):
        a = self.arm
        self.t += 1
        if a == 'sgd':
            self.M.mul_(0.9).add_(G)
            return self.M
        if a == 'adam':
            t = self.t
            self.M.mul_(0.9).add_(G, alpha=0.1)
            self.V.mul_(0.999).addcmul_(G, G, value=0.001)
            return (self.M / (1 - 0.9 ** t)) / ((self.V / (1 - 0.999 ** t)).sqrt() + 1e-8)
        self.M.mul_(0.95).add_(G)
        N = G + 0.95 * self.M
        if a == 'polar':
            D = polar(N)
        elif a == 'muon_ns5':
            D = ns5(N)
        elif a == 'normsgd':
            D = N
        elif a == 'kaon_chaos':
            D = kaon_chaos(N)
        elif a == 'kaon_iid':
            D = kaon_iid(N, self.gen)
        elif a.startswith('freon_'):
            D = freon(N, float(a.split('_')[1]))
        else:
            raise ValueError(a)
        return normalize_to(D, math.sqrt(self.r))

    @torch.no_grad()
    def step(self, G, factor=1.0):
        D = self.direction(G)
        self.W.sub_(self.lr.view(-1, 1, 1) * factor * D)
        return D
