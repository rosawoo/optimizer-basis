import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis', 'review'))
import numpy as np
import torch
from src.direction_v5 import blocks, phi, grad_phi, grad_fl, grad_s4, tangent_of, expm_skew, rep_of, fl, s4


def _hess_autograd(W, b, X, imp):
    m, n = W.shape
    Iw = torch.tensor(imp ** np.arange(n)).view(-1, 1)
    Xt, bt = torch.tensor(X), torch.tensor(b).view(-1, 1)

    def L(w):
        Wm = w.view(m, n)
        return (Iw * (torch.relu(Wm.T @ Wm @ Xt + bt) - Xt) ** 2).sum(0).mean()
    H = torch.autograd.functional.hessian(L, torch.tensor(W).reshape(-1)).numpy()

    def out(w):
        Wm = w.view(m, n)
        return (Iw.sqrt() * torch.relu(Wm.T @ Wm @ Xt + bt)).reshape(-1)
    J = torch.autograd.functional.jacobian(out, torch.tensor(W).reshape(-1)).numpy()
    return H, 2 * J.T @ J / X.shape[1]


def _col_block(H, i, m, n):
    idx = [r * n + i for r in range(m)]
    return H[np.ix_(idx, idx)]


def test_closed_form_blocks_match_autograd():
    g = np.random.default_rng(0)
    m, n = 3, 7
    W = g.standard_normal((m, n)) * 0.6
    b = -0.1 - 0.1 * g.random(n)
    X = g.random((n, 300)) * (g.random((n, 300)) > 0.6)
    Bex, Bgn, minp = blocks(W, b, X, 0.9)
    H, GN = _hess_autograd(W, b, X, 0.9)
    assert minp > 1e-6
    for i in range(n):
        assert np.allclose(Bex[i], _col_block(H, i, m, n), atol=1e-10)
        assert np.allclose(Bgn[i], _col_block(GN, i, m, n), atol=1e-10)


def test_orbit_gradients_and_tangent_metric():
    g = np.random.default_rng(1)
    m, n = 4, 9
    W = g.standard_normal((m, n))
    b = -0.2 * np.ones(n)
    X = g.random((n, 200)) * (g.random((n, 200)) > 0.5)
    _, Bgn, _ = blocks(W, b, X, 1.0)
    rep = rep_of(W)
    for G, f in [(grad_phi(Bgn), lambda R: phi(Bgn, R)[0]), (grad_s4(W, rep), lambda R: s4(R @ W, rep)),
                 (grad_fl(W, rep), lambda R: fl(R @ W, rep))]:
        A = g.standard_normal((m, m)); A = A - A.T; A /= np.linalg.norm(A)
        h = 1e-6
        fd = (f(expm_skew(h * A)) - f(expm_skew(-h * A))) / (2 * h)
        assert abs(fd - (G * A).sum()) < 1e-5 * max(1, abs(fd))
        T, _ = tangent_of(W, G)                         # <Omega W, T> = <Omega, G> for every skew Omega
        Om = g.standard_normal((m, m)); Om = Om - Om.T
        assert abs(((Om @ W) * T).sum() - (Om * G).sum()) < 1e-8 * max(1, abs((Om * G).sum()))


def test_block_transform_under_rotation():
    g = np.random.default_rng(2)
    m, n = 3, 6
    W = g.standard_normal((m, n)); b = -0.15 * np.ones(n)
    X = g.random((n, 150)) * (g.random((n, 150)) > 0.5)
    Bex, Bgn, _ = blocks(W, b, X, 0.95)
    A = g.standard_normal((m, m)); R = expm_skew(A - A.T)
    Bex2, Bgn2, _ = blocks(R @ W, b, X, 0.95)
    assert np.allclose(np.einsum('jk,ikl,ml->ijm', R, Bgn, R), Bgn2, atol=1e-10)
    assert np.allclose(np.einsum('jk,ikl,ml->ijm', R, Bex, R), Bex2, atol=1e-10)


def test_counterexample_and_symmetrized_reversal():
    import check_adam_sharpness as c
    X = np.array([[0.8, 0.4, 0, 0], [0, 0, 0.8, 0.4]]).T
    W = np.hstack([np.eye(2), -np.eye(2)]); Q = np.array([[0.8, 0.6], [-0.6, 0.8]])
    p0 = np.sqrt(np.diag(c.hess(W, X))).sum(); p1 = np.sqrt(np.diag(c.hess(Q @ W, X))).sum()
    assert abs(p0 - 8.377709) < 1e-6 and abs(p1 - 7.904694) < 1e-6
    assert abs(np.trace(c.hess(W, X)) - 9.6) < 1e-9 and abs(np.trace(c.hess(Q @ W, X)) - 9.6) < 1e-9
    _, Bgn0, _ = blocks(W, np.zeros(4), X, 1.0)         # interpolating: exact == Gauss-Newton
    assert abs(phi(Bgn0)[0] - p0) < 1e-9


def test_conditional_lemma_signed_permutation_minimises_proxy():
    # W = [I, -I], probe symmetric under pair permutations and within-pair swaps, common negative bias
    m = 3
    W = np.hstack([np.eye(m), -np.eye(m)])
    g = np.random.default_rng(3)
    base = g.random((2 * m, 400)) * (g.random((2 * m, 400)) > 0.6)
    import itertools
    Xs = []
    for perm in itertools.permutations(range(m)):
        for flips in itertools.product([0, 1], repeat=m):
            idx = np.empty(2 * m, int)
            for k in range(m):
                a, c_ = perm[k], perm[k] + m
                if flips[k]:
                    a, c_ = c_, a
                idx[k], idx[k + m] = a, c_
            Xs.append(base[idx])
    X = np.hstack(Xs)
    b = -0.05 * np.ones(2 * m)
    Bex, Bgn, _ = blocks(W, b, X, 1.0)
    for i in range(2 * m):                               # block form a I + (b - a) e_k e_k^T
        k = i % m
        Bi = Bgn[i]
        off = Bi - np.diag(np.diag(Bi))
        assert np.abs(off).max() < 1e-10
        d = np.delete(np.diag(Bi), k)
        assert np.ptp(d) < 1e-10 and abs(Bi[k, k] - d[0]) > 1e-3
    p0 = phi(Bgn)[0]
    for _ in range(50):                                  # every rotation has a proxy at least as large
        A = g.standard_normal((m, m)); R = expm_skew(A - A.T)
        assert phi(Bgn, R)[0] >= p0 - 1e-9
    P = np.eye(m)[[2, 0, 1]] * np.array([1, -1, 1])[:, None]
    assert abs(phi(Bgn, P)[0] - p0) < 1e-9               # equality at a signed permutation


def test_diagonal_functionals():
    """grad_phi_q: matches grad_phi at q=1/2, vanishes at q=1 (trace is rotation-invariant), matches finite
    differences for q=2 and log, and concave/convex functionals give opposite descent directions at a generic state."""
    import numpy as np
    from src.direction_v5 import grad_phi, grad_phi_q, expm_skew
    rng = np.random.default_rng(3)
    m = 5
    A = rng.standard_normal((7, m, m)); B = np.einsum('ijk,ilk->ijl', A, A) + 0.1 * np.eye(m)
    assert np.abs(grad_phi_q(B, 0.5) - grad_phi(B)).max() < 1e-12
    assert np.abs(grad_phi_q(B, 1.0)).max() < 1e-12
    def F(R, q):
        d = np.einsum('ijj->ij', np.einsum('jk,ikl,ml->ijm', R, B, R))
        return np.log(d).sum() if q == 'log' else (d ** q).sum()
    for q in (2, 'log', 0.25):
        E = np.zeros((m, m)); E[1, 3], E[3, 1] = 1, -1
        h = 1e-6
        fd = (F(expm_skew(h * E), q) - F(expm_skew(-h * E), q)) / (2 * h)
        an = (grad_phi_q(B, q) * E).sum()
        assert abs(fd - an) < 1e-5 * max(1, abs(an))
