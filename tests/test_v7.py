"""Unit tests for the rev7 audit and the protocol v7 engine."""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.continuation import eig_S, skew_solve
from src.tms import Cfg, forward, loss_per_model, sample

import pytest


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _cfg():
    return Cfg(model='ltms', n=12, m=5, S=0.7, imp=0.97, B=64)


def _split(W, D):
    s, U = eig_S(W)
    Om = skew_solve(W, D, s, U)
    T = Om @ W
    return Om, T, D - T


def test_tied_gradient_finite_differences():
    cfg = _cfg()
    g = torch.Generator().manual_seed(1)
    W = torch.randn(1, cfg.m, cfg.n, generator=g) / 3
    b = torch.randn(1, cfg.n, 1, generator=g) * 0.1
    x = sample(cfg, 1, cfg.B, g).double()
    Wg = W.clone().requires_grad_(True)
    _, y = forward(cfg, (Wg, b), x)
    pre = (W.transpose(1, 2) @ (W @ x) + b)
    assert pre.abs().min() > 1e-6                      # away from ReLU kinks
    (gW,) = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), [Wg])
    rel = []
    for _ in range(10):
        E = torch.randn(W.shape, generator=g)
        eps = 1e-6
        lp = loss_per_model(cfg, forward(cfg, (W + eps * E, b), x)[1], x).sum()
        lm = loss_per_model(cfg, forward(cfg, (W - eps * E, b), x)[1], x).sum()
        fd = (lp - lm) / (2 * eps)
        rel.append(abs(fd - (gW * E).sum()) / abs(fd))
    assert max(rel) < 1e-6


def test_planted_tangent_and_horizontal_residual():
    g = torch.Generator().manual_seed(2)
    W = torch.randn(3, 6, 15, generator=g)
    A = torch.randn(3, 6, 6, generator=g)
    Om0 = 0.5 * (A - A.transpose(1, 2))
    Om, T, H = _split(W, Om0 @ W)
    assert (Om - Om0).abs().max() < 1e-10 and H.abs().max() < 1e-10
    N = torch.randn(3, 15, 15, generator=g)
    N = N + N.transpose(1, 2)
    _, T, H = _split(W, W @ N)                         # W dW^T symmetric: orthogonal to the orbit
    assert T.abs().max() < 1e-9 * (W @ N).abs().max()


def test_orthogonality_reconstruction_skew():
    g = torch.Generator().manual_seed(3)
    W = torch.randn(4, 6, 15, generator=g)
    D = torch.randn(4, 6, 15, generator=g)
    Om, T, H = _split(W, D)
    assert (Om + Om.transpose(1, 2)).abs().max() < 1e-12
    assert ((T + H) - D).abs().max() < 1e-12
    inner = (T * H).flatten(1).sum(1) / (T.flatten(1).norm(dim=1) * H.flatten(1).norm(dim=1))
    assert inner.abs().max() < 1e-10
    A = torch.randn(4, 6, 6, generator=g)          # H is orthogonal to every orbit direction
    for k in range(4):
        Sk = 0.5 * (A[k] - A[k].T)
        assert abs(float((H[k] * (Sk @ W[k])).sum())) < 1e-9 * float(H[k].norm() * (Sk @ W[k]).norm())


def test_singular_and_nearly_singular():
    g = torch.Generator().manual_seed(4)
    B = torch.randn(1, 3, 15, generator=g)
    M = torch.randn(1, 6, 3, generator=g)
    for eps in [0.0, 1e-9, 1e-5]:
        W = M @ B + eps * torch.randn(1, 6, 15, generator=g)   # rank 3 (+ eps)
        D = torch.randn(1, 6, 15, generator=g)
        Om, T, H = _split(W, D)
        assert torch.isfinite(Om).all() and torch.isfinite(T).all()
        assert float(T.norm()) <= float(D.norm()) * (1 + 1e-8)


def test_finite_rotation_preserves_gram_and_outputs():
    cfg = _cfg()
    g = torch.Generator().manual_seed(5)
    W = torch.randn(1, cfg.m, cfg.n, generator=g)
    b = torch.randn(1, cfg.n, 1, generator=g)
    A = torch.randn(cfg.m, cfg.m, generator=g)
    R = torch.linalg.matrix_exp(A - A.T)
    x = sample(cfg, 1, 100, g).double()
    G0, G1 = W[0].T @ W[0], (R @ W[0]).T @ (R @ W[0])
    assert (G0 - G1).abs().max() < 1e-12
    assert (forward(cfg, (W, b), x)[1] - forward(cfg, (R @ W, b), x)[1]).abs().max() < 1e-12


def test_scalar_second_moment_first_step_has_no_tangent():
    cfg = _cfg()
    g = torch.Generator().manual_seed(6)
    W = torch.randn(1, cfg.m, cfg.n, generator=g) / 3
    b = torch.zeros(1, cfg.n, 1)
    x = sample(cfg, 1, cfg.B, g).double()
    Wg = W.clone().requires_grad_(True)
    (gW,) = torch.autograd.grad(loss_per_model(cfg, forward(cfg, (Wg, b), x)[1], x).sum(), [Wg])
    D_scalar = -0.01 * gW / (gW.pow(2).mean().sqrt() + 1e-8)      # zero momentum, scalar second moment
    D_coord = -0.01 * gW / (gW.abs() + 1e-8)                      # coordinatewise first step
    _, Ts, _ = _split(W, D_scalar)
    _, Tc, _ = _split(W, D_coord)
    assert float(Ts.norm() / D_scalar.norm()) < 1e-10
    assert float(Tc.norm() / D_coord.norm()) > 1e-4


def test_signed_permutation_transports_adam_state():
    g = torch.Generator().manual_seed(7)
    m, n = 5, 9
    Wt, Mt, Vt, G = (torch.randn(m, n, generator=g) for _ in range(4))
    Vt = Vt.abs()
    P = torch.eye(m)[torch.randperm(m, generator=g)] * torch.tensor([1., -1., 1., -1., -1.]).view(-1, 1)

    def step(W, M, V, Gr):
        M = 0.9 * M + 0.1 * Gr
        V = 0.999 * V + 0.001 * Gr * Gr
        return W - 0.01 * M / (V.sqrt() + 1e-8), M, V

    W1, M1, V1 = step(Wt, Mt, Vt, G)
    W2, M2, V2 = step(P @ Wt, P @ Mt, P.abs() @ Vt, P @ G)        # gradients rotate with W for invariant losses
    assert (W2 - P @ W1).abs().max() < 1e-12 and (V2 - P.abs() @ V1).abs().max() < 1e-12


def test_f3_closed_form_and_example():
    from scipy.integrate import quad
    from analysis.audit.geometry import f_exact
    v = 4 / math.pi * quad(lambda t: 1 - math.cos(t) ** 3 / (1 + math.cos(t) ** 2) ** 1.5, 0, math.pi / 4)[0]
    assert abs(v - (1 / 3 + 2 / (math.pi * math.sqrt(3)))) < 1e-12
    assert abs(f_exact(3) - v) < 5e-4
    fl = 0.81 / 0.99
    assert abs((fl - v) / (1 - v) - 0.392) < 1e-3


def test_fork_reproduces_uninterrupted_run():
    import scripts.run_v7 as R
    torch.set_default_dtype(torch.float32)
    try:
        oldT, oldF = R.T_D, R.FORKS
        R.T_D, R.FORKS = 300, [100]
        cfg = R.cfg_of('C2')
        b = R.job_Dbase(cfg, 12345)
        f = R.job_Dfork(cfg, 12345, b, 100)
        i = list(b['t']).index(300)
        assert np.array_equal(f['W'][-1][0], b['W'][i][0]) and np.array_equal(f['b'][-1][0], b['b'][i][0])
    finally:
        R.T_D, R.FORKS = oldT, oldF


def test_reversed_replay_keeps_gram_and_step_lengths():
    import scripts.run_v7 as R
    torch.set_default_dtype(torch.float32)
    oldT, oldF = R.T_D, R.FORKS
    try:
        R.T_D, R.FORKS = 300, [100]
        b = R.job_Dbase(R.cfg_of('C2'), 4321)
        k = 0                                              # adam slot
        assert abs(b['acc_len_rev'][-1][k] - b['acc_len_stored'][-1][k]) < 1e-9 * b['acc_len_stored'][-1][k]
        assert b['acc_gram_rev'][-1][k] < 1e-12
        W, Y = b['W'][-1][k].astype(np.float64), b['Y'][-1][k].astype(np.float64)
        assert np.abs(W.T @ W - Y.T @ Y).max() < 1e-5 * np.abs(W.T @ W).max()
    finally:
        R.T_D, R.FORKS = oldT, oldF


def test_patching_identity_ideal_frame():
    """W = Q[I,-I], b = 0, source a e_i vs zero baseline: patching hidden coords S recovers R(S) = sum_{j in S} W_ji^2."""
    g = np.random.default_rng(3)
    m = 6
    Q, _ = np.linalg.qr(g.standard_normal((m, m)))
    W = Q @ np.hstack([np.eye(m), -np.eye(m)])
    relu = lambda z: np.maximum(z, 0)
    for i in [0, 3, 8]:
        a = 0.7
        hs = a * W[:, i]
        ys = relu(W.T @ hs)
        for _ in range(5):
            S = g.random(m) < 0.5
            hp = np.where(S, hs, 0.0)
            yp = relu(W.T @ hp)
            R = 1 - np.sum((yp - ys) ** 2) / np.sum(ys ** 2)
            assert abs(R - np.sum(W[S, i] ** 2)) < 1e-12
