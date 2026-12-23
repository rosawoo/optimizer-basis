"""Shared float64 utilities for the rev8 theory note (paper/THEORY_NOTE_rev8.md).

Tied toy model: h = W x, y = ReLU(W^T W x + b), loss = mean_batch sum_i I_i (y_i - x_i)^2.
Everything here is numpy float64; autodiff cross-checks use torch float64.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import itertools
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


J2 = np.array([[0.0, -1.0], [1.0, 0.0]])


def frame2(r, theta):
    """W = r Q_theta [I_2, -I_2] (m=2, n=4)."""
    Q = rot(theta)
    return r * np.hstack([Q, -Q])


# ----------------------------------------------------------------------------- model
def forward(W, b, X):
    H = W @ X
    P = W.T @ H + b[:, None]
    return H, P, np.maximum(P, 0.0)


def loss(W, b, X, imp):
    _, _, Y = forward(W, b, X)
    return float(np.mean(np.sum(imp[:, None] * (Y - X) ** 2, axis=0)))


SNAP = 1e-12


def _snap(P):
    """Treat |preactivation| <= SNAP as exactly 0 (deterministic ReLU'(0)=0 at exact ties that
    floating-point rounding would otherwise resolve arbitrarily)."""
    return np.where(np.abs(P) <= SNAP, 0.0, P)


def grad(W, b, X, imp, relu0=0.0):
    """Analytic gradient (dL/dW, dL/db). relu0 = value used for ReLU'(0)."""
    H, P, Y = forward(W, b, X)
    P = _snap(P); Y = np.maximum(P, 0.0)
    act = np.where(P > 0, 1.0, np.where(P == 0, relu0, 0.0))
    Dl = 2.0 * imp[:, None] * (Y - X) * act / X.shape[1]
    G = H @ Dl.T + W @ Dl @ X.T
    return G, Dl.sum(1)


def grad_torch(W, b, X, imp):
    import torch
    Wt = torch.tensor(W, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    Xt = torch.tensor(X, dtype=torch.float64)
    It = torch.tensor(imp, dtype=torch.float64)
    Y = torch.relu(Wt.T @ (Wt @ Xt) + bt[:, None])
    L = (It[:, None] * (Y - Xt) ** 2).sum(0).mean()
    L.backward()
    return Wt.grad.numpy().copy(), bt.grad.numpy().copy()


# ----------------------------------------------------------------------------- localization
def Fstat(W, cols=None):
    """F(W) = mean_{i in I} sum_j W_ji^4 / ||W_:,i||^4."""
    cols = np.arange(W.shape[1]) if cols is None else np.asarray(cols)
    V = W[:, cols]
    nrm2 = (V ** 2).sum(0)
    return float(np.mean((V ** 4).sum(0) / nrm2 ** 2))


def gradF(W, cols=None):
    cols = np.arange(W.shape[1]) if cols is None else np.asarray(cols)
    out = np.zeros_like(W)
    V = W[:, cols]
    n2 = (V ** 2).sum(0)
    q = (V ** 4).sum(0)
    out[:, cols] = (4 * V ** 3 / n2 ** 2 - 4 * q * V / n2 ** 3) / len(cols)
    return out


# ----------------------------------------------------------------------------- orbit tangent
def skew_solve(W, D, Sigma=None):
    """Skew Omega with Omega S + S Omega = D Sig W^T - W Sig D^T, S = W Sig W^T (Sig = I default).

    Omega W is the Sigma-orthogonal projection of D onto the orbit tangent {Omega W}."""
    Sig = np.eye(W.shape[1]) if Sigma is None else Sigma
    S = W @ Sig @ W.T
    C = D @ Sig @ W.T - W @ Sig @ D.T
    s, U = np.linalg.eigh(S)
    Ct = U.T @ C @ U
    Om = U @ (Ct / (s[:, None] + s[None, :])) @ U.T
    return 0.5 * (Om - Om.T)


def tangent(W, D, Sigma=None):
    Om = skew_solve(W, D, Sigma)
    return Om @ W, Om


def tangent_lstsq(W, D, Sigma=None):
    """Independent check: least squares over a basis of skew matrices."""
    m = W.shape[0]
    Sig = np.eye(W.shape[1]) if Sigma is None else Sigma
    L = np.linalg.cholesky(Sig)
    basis = []
    for a in range(m):
        for c in range(a + 1, m):
            E = np.zeros((m, m)); E[a, c] = 1; E[c, a] = -1
            basis.append(E)
    A = np.stack([(E @ W @ L).ravel() for E in basis], 1)
    coef, *_ = np.linalg.lstsq(A, (D @ L).ravel(), rcond=None)
    Om = sum(c * E for c, E in zip(coef, basis))
    return Om @ W, Om


# ----------------------------------------------------------------------------- Adam
def adam_first_step(G, eta, eps):
    """Fresh bias-corrected Adam: m_hat = G, v_hat = G^2 -> D = -eta G/(|G|+eps)."""
    return -eta * G / (np.abs(G) + eps)


class Adam:
    def __init__(self, shape, b1=0.9, b2=0.999, eps=1e-8):
        self.m = np.zeros(shape); self.v = np.zeros(shape); self.t = 0
        self.b1, self.b2, self.eps = b1, b2, eps

    def step(self, G, eta):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * G
        self.v = self.b2 * self.v + (1 - self.b2) * G * G
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return -eta * mh / (np.sqrt(vh) + self.eps)


# ----------------------------------------------------------------------------- discrete data laws
def grid_levels(K):
    """K equally weighted midpoints of U(0,1)."""
    return tuple((np.arange(K) + 0.5) / K)


def enumerate_law(n, p, levels=(0.5, 1.0), corr=None):
    """Exact discrete law: each feature active w.p. p (independently unless `corr`),
    active amplitude uniform on `levels`. Returns (X (n,K), prob (K,)).

    corr = (i, j, rho_pair): features i, j share activity: P(both)=p*q where
    the pair is generated as: with prob c both copy a common Bernoulli(p) draw, else independent."""
    L = len(levels)
    pats, probs = [], []
    for act in itertools.product([0, 1], repeat=n):
        pa = 1.0
        for i in range(n):
            pa *= p if act[i] else 1 - p
        if corr is not None:
            i, j, c = corr
            # mixture: with prob c, act_j := act_i (common draw); else independent
            pi = p if act[i] else 1 - p
            pj = p if act[j] else 1 - p
            same = 1.0 if act[i] == act[j] else 0.0
            pair = c * pi * same + (1 - c) * pi * pj
            pa = pa / (pi * pj) * pair
        if pa == 0:
            continue
        idx = [k for k in range(n) if act[k]]
        for amps in itertools.product(levels, repeat=len(idx)):
            x = np.zeros(n)
            x[idx] = amps
            pats.append(x)
            probs.append(pa / L ** len(idx))
    X = np.array(pats).T
    pr = np.array(probs)
    assert abs(pr.sum() - 1) < 1e-12
    return X, pr


def per_sample_grads(W, b, X, imp):
    """Per-input gradients (K,m,n) for batch size 1."""
    H = W @ X
    P = _snap(W.T @ H + b[:, None])
    Y = np.maximum(P, 0)
    Dl = 2.0 * imp[:, None] * (Y - X) * (P > 0)
    G = np.einsum('mk,nk->kmn', H, Dl) + np.einsum('mn,nk,qk->kmq', W, Dl, X)
    return G, Dl.T


def expected_loss(W, b, X, pr, imp):
    _, _, Y = forward(W, b, X)
    return float(np.sum(pr * np.sum(imp[:, None] * (Y - X) ** 2, 0)))
