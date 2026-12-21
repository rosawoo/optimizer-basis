"""Tests for the tangent-removal continuation engine (src/continuation.py)."""
import math
import numpy as np
import torch
from src.continuation import skew_solve, eig_S, procrustes_R, run_continuation, fl_parts
from src.tms import Cfg, forward, haar

torch.manual_seed(0)


def rand_skew(K, m, g):
    A = torch.randn(K, m, m, generator=g, dtype=torch.float64)
    return A - A.transpose(1, 2)


def test_planted_rotation_recovered():
    g = torch.Generator().manual_seed(1)
    W = torch.randn(3, 6, 15, generator=g, dtype=torch.float64)
    Om = rand_skew(3, 6, g)
    dW = Om @ W
    s, U = eig_S(W)
    Oh = skew_solve(W, dW, s, U)
    assert torch.allclose(Oh, Om, atol=1e-9)
    assert (dW - Oh @ W).norm() < 1e-9 * dW.norm()


def test_horizontal_step_has_no_tangent():
    g = torch.Generator().manual_seed(2)
    W = torch.randn(2, 5, 12, generator=g, dtype=torch.float64)
    N = torch.randn(2, 5, 5, generator=g, dtype=torch.float64)
    X = torch.randn(2, 5, 12, generator=g, dtype=torch.float64)
    Pnull = torch.eye(12, dtype=torch.float64) - torch.linalg.pinv(W) @ W
    dW = (N + N.transpose(1, 2)) @ torch.linalg.inv(W @ W.transpose(1, 2)) @ W + X @ Pnull
    # dW W^T = N + N^T is symmetric -> dW is orthogonal to the orbit
    s, U = eig_S(W)
    assert skew_solve(W, dW, s, U).abs().max() < 1e-10


def test_skew_and_projection_orthogonality():
    g = torch.Generator().manual_seed(3)
    W = torch.randn(4, 8, 20, generator=g, dtype=torch.float64)
    dW = torch.randn(4, 8, 20, generator=g, dtype=torch.float64)
    s, U = eig_S(W)
    Om = skew_solve(W, dW, s, U)
    assert torch.allclose(Om, -Om.transpose(1, 2), atol=1e-12)
    H = dW - Om @ W
    # H is orthogonal to every tangent direction Z W (Z skew)  <=>  H W^T symmetric
    HW = H @ W.transpose(1, 2)
    assert (HW - HW.transpose(1, 2)).abs().max() < 1e-9 * HW.abs().max()
    for _ in range(5):
        Z = rand_skew(4, 8, g)
        ip = (H * (Z @ W)).sum((1, 2))
        assert ip.abs().max() < 1e-8 * H.norm() * (Z @ W).norm()
    # Pythagoras
    assert torch.allclose((dW ** 2).sum((1, 2)), (H ** 2).sum((1, 2)) + ((Om @ W) ** 2).sum((1, 2)), rtol=1e-10)


def test_nearly_singular_gram_is_finite():
    g = torch.Generator().manual_seed(4)
    W = torch.randn(1, 6, 10, generator=g, dtype=torch.float64)
    W[0, 5] = 1e-9 * W[0, 4]                 # one almost-dead neuron, rank-deficient direction
    W[0, 3] = 0.0                            # one dead neuron
    dW = torch.randn(1, 6, 10, generator=g, dtype=torch.float64)
    s, U = eig_S(W)
    Om = skew_solve(W, dW, s, U)
    assert torch.isfinite(Om).all()
    H = dW - Om @ W
    assert (H ** 2).sum() <= (dW ** 2).sum() * (1 + 1e-9)   # never longer than the step


def test_procrustes_preserves_gram_and_outputs():
    cfg = Cfg(n=12, m=5)
    g = torch.Generator().manual_seed(5)
    W = torch.randn(3, 5, 12, generator=g, dtype=torch.float64)
    D = 0.05 * torch.randn(3, 5, 12, generator=g, dtype=torch.float64)
    b = torch.randn(3, 12, 1, generator=g, dtype=torch.float64) * 0.1
    Y = W + D
    R = procrustes_R(W, Y)
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(5, dtype=torch.float64).expand(3, 5, 5), atol=1e-12)
    RY = R @ Y
    assert torch.allclose(RY.transpose(1, 2) @ RY, Y.transpose(1, 2) @ Y, atol=1e-12)
    x = torch.rand(3, 12, 64, generator=g, dtype=torch.float64)
    assert torch.allclose(forward(cfg, (RY, b), x)[1], forward(cfg, (Y, b), x)[1], atol=1e-12)
    # optimality against random orthogonal competitors
    best = (RY - W).norm(dim=(1, 2))
    for _ in range(20):
        Qr = haar(3, 5, g).double()
        assert ((Qr @ Y - W).norm(dim=(1, 2)) >= best - 1e-12).all()


def test_momentum_tangent_conservation():
    """Discrete angular-momentum conservation. For an O(m)-invariant loss every (minibatch) gradient g is
    horizontal at the point where it is taken (g W^T symmetric). For any step parallel to the first moment
    m (heavy ball, or Adam with a scalar second moment), L_t = skew(m_t W_t^T) obeys L_{t+1} = beta L_t,
    because skew(m m^T) = 0. Hence (a) from a zero (reset) state every momentum step is exactly horizontal,
    and (b) a momentum that starts with L_0 != 0 (e.g. lab-frame state after a rotation, or retained state)
    produces tangent steps whose skew part decays as beta^t. Equivariance therefore constrains the
    ensemble, but it is momentum *state*, not momentum per se, that can carry a tangent."""
    cfg = Cfg(n=10, m=4, S=0.7)
    g = torch.Generator().manual_seed(6)
    W0 = torch.randn(1, 4, 10, generator=g, dtype=torch.float64)
    b = torch.zeros(1, 10, 1, dtype=torch.float64)

    def grad(W, seed):
        gg = torch.Generator().manual_seed(seed)
        x = torch.rand(1, 10, 64, generator=gg, dtype=torch.float64) * (torch.rand(1, 10, 64, generator=gg) > 0.7)
        Wg = W.clone().requires_grad_(True)
        y = forward(cfg, (Wg, b), x)[1]
        return torch.autograd.grad(((y - x) ** 2).sum(1).mean(), Wg)[0]

    def skewnorm(M, W):
        A = M @ W.transpose(1, 2)
        return float((A - A.transpose(1, 2)).norm())

    for M0, expect_zero in [(torch.zeros_like(W0), True), (torch.randn(1, 4, 10, generator=g, dtype=torch.float64), False)]:
        W, M = W0.clone(), M0.clone()
        L_prev = skewnorm(M, W)
        for t in range(1, 6):
            gt = grad(W, 100 + t)                          # different minibatch each step
            assert skewnorm(gt, W) < 1e-9 * float(gt.norm() * W.norm())   # each gradient horizontal
            M = 0.9 * M + gt
            Lt = skewnorm(M, W)
            if expect_zero:
                assert Lt < 1e-9 * float(M.norm() * W.norm())
            else:
                assert abs(Lt - 0.9 * L_prev) < 1e-8 * max(L_prev, 1.0)   # decays exactly by beta
                assert Lt > 0
            W = W - 0.01 * M
            L_prev = skewnorm(M, W)                        # unchanged by a step parallel to M
            assert abs(L_prev - Lt) < 1e-8 * max(Lt, 1.0)


def test_scalar_v_is_equivariant_and_coordinatewise_is_not():
    """Rotating the starting checkpoint by Q: scalv trajectories are rotated copies; adam's are not."""
    cfg = Cfg(n=12, m=4, S=0.8, B=64)
    seeds = [11]
    from src.intervene import adam_train
    base = adam_train(cfg, seeds, 0.03, 300)
    r = run_continuation(cfg, seeds, 0.02, T=60, nrot=2, base=base, arms={'adam', 'scalv', 'sgdm'},
                         snap_t=[0, 60])
    arm, rk, Wt = r['arm'], r['rot'], r['W'][-1].double()
    R0 = r['R0'].double()
    def idx(a, k): return [i for i in range(len(arm)) if arm[i] == a and rk[i] == k][0]
    # sgdm: unrotated vs rotated copy (k=0 only exists for adam/sgdm)
    i0, i1 = idx('sgdm', 0), idx('sgdm', 1)
    assert torch.allclose(R0[i1] @ Wt[i0], Wt[i1], atol=2e-4)
    # scalv k=1 vs k=2: Q2 Q1^T maps one trajectory onto the other
    a1, a2 = idx('scalv', 1), idx('scalv', 2)
    M = R0[a2] @ R0[a1].T
    assert torch.allclose(M @ Wt[a1], Wt[a2], atol=2e-4)
    d1, d2 = idx('adam', 1), idx('adam', 2)
    assert not torch.allclose(R0[d2] @ R0[d1].T @ Wt[d1], Wt[d2], atol=1e-3)


def test_tangent_removed_arm_has_no_applied_tangent_and_keeps_length():
    cfg = Cfg(n=12, m=4, S=0.8, B=64)
    from src.intervene import adam_train
    base = adam_train(cfg, [3], 0.03, 300)
    r = run_continuation(cfg, [3], 0.02, T=40, nrot=1, base=base, arms={'adam', 'tanrm', 'tanrm_n', 'proc'},
                         snap_t=[0, 40])
    acc = r['acc'][-1]
    arm = r['arm']
    for i, a in enumerate(arm):
        frac = float(acc['tsq'][i] / acc['lensq'][i])
        if a in ('tanrm', 'tanrm_n'):
            assert frac < 1e-6, (a, frac)        # applied steps have (numerically) no tangent part
        if a == 'adam':
            assert frac > 1e-5
        # the two attribution orders telescope to the same total
        tot = float(acc['rot'][i] + acc['geom'][i])
        assert abs(tot - float(acc['rot_r'][i] + acc['geom_r'][i])) < 1e-10
        f0 = fl_parts(r['W'][0][i:i + 1].double())[0]
        f1 = fl_parts(r['W'][-1][i:i + 1].double())[0]
        assert abs(tot - float(f1 - f0)) < 1e-4
    i_n = arm.index('tanrm_n')
    assert abs(float(acc['lensq'][i_n] / acc['sq_prop'][i_n]) - 1) < 1e-6   # per-step norm preserved


def test_untied_model_rotation_invariance_and_scaling_freedom():
    from src.untied import fwd, loss
    cfg = Cfg(n=12, m=5)
    g = torch.Generator().manual_seed(9)
    E = torch.randn(2, 5, 12, generator=g, dtype=torch.float64)
    D = torch.randn(2, 12, 5, generator=g, dtype=torch.float64)
    b = torch.randn(2, 12, 1, generator=g, dtype=torch.float64)
    x = torch.rand(2, 12, 50, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(2, 5, 5, generator=g, dtype=torch.float64))   # exactly orthogonal in float64
    assert torch.allclose(fwd(Q @ E, D @ Q.transpose(1, 2), b, x), fwd(E, D, b, x), atol=1e-12)
    A = torch.randn(2, 5, 5, generator=g, dtype=torch.float64) + 3 * torch.eye(5, dtype=torch.float64)
    assert torch.allclose(fwd(A @ E, D @ torch.linalg.inv(A), b, x), fwd(E, D, b, x), atol=1e-9)
