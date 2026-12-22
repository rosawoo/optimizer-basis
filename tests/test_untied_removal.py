import torch, math
from src.untied_removal import joint_tangent, procrustes


def rnd(*s, seed=0):
    return torch.randn(*s, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def skewm(m, seed):
    A = rnd(1, m, m, seed=seed); return A - A.transpose(1, 2)


def test_planted_rotation_recovered():
    m, n = 5, 9
    E, D = rnd(1, m, n, seed=1), rnd(1, n, m, seed=2)
    Om = skewm(m, 3) * 1e-3
    Om_hat, TE, TD = joint_tangent(E, D, Om @ E, -D @ Om)
    assert torch.allclose(Om_hat, Om, atol=1e-12)
    assert torch.allclose(TE, Om @ E, atol=1e-12) and torch.allclose(TD, -D @ Om, atol=1e-12)


def test_horizontal_step_has_no_tangent_and_projection_is_orthogonal():
    m, n = 5, 9
    E, D = rnd(1, m, n, seed=4), rnd(1, n, m, seed=5)
    dE, dD = rnd(1, m, n, seed=6), rnd(1, n, m, seed=7)
    Om, TE, TD = joint_tangent(E, D, dE, dD)
    HE, HD = dE - TE, dD - TD
    _, TE2, TD2 = joint_tangent(E, D, HE, HD)
    assert TE2.abs().max() < 1e-10 and TD2.abs().max() < 1e-10
    for s in range(5):          # residual orthogonal to every tangent direction in the joint metric
        A = skewm(m, 10 + s)
        ip = (HE * (A @ E)).sum() + (HD * (-D @ A)).sum()
        assert abs(float(ip)) < 1e-10
    assert torch.allclose(Om, -Om.transpose(1, 2))


def test_product_invariance_first_order_and_exact_for_finite_rotation():
    m, n = 5, 9
    E, D = rnd(1, m, n, seed=8), rnd(1, n, m, seed=9)
    dE, dD = rnd(1, m, n, seed=10), rnd(1, n, m, seed=11)
    _, TE, TD = joint_tangent(E, D, dE, dD)
    first = D @ TE + TD @ E
    assert first.abs().max() < 1e-12
    Om = skewm(m, 12); Qr = torch.linalg.matrix_exp(Om)
    assert torch.allclose((D @ Qr.transpose(1, 2)) @ (Qr @ E), D @ E, atol=1e-12)


def test_near_singular_S():
    m, n = 5, 9
    E = rnd(1, m, n, seed=13); E[:, -1] = E[:, 0] * 1e-9
    D = rnd(1, n, m, seed=14); D[:, :, -1] = 1e-9
    dE, dD = rnd(1, m, n, seed=15), rnd(1, n, m, seed=16)
    Om, TE, TD = joint_tangent(E, D, dE, dD)
    assert torch.isfinite(Om).all() and torch.allclose(Om, -Om.transpose(1, 2))
    assert float((TE.pow(2).sum() + TD.pow(2).sum())) <= float(dE.pow(2).sum() + dD.pow(2).sum()) + 1e-9


def test_replay_procrustes_preserves_function():
    m, n = 5, 9
    Z = rnd(1, m, 2 * n, seed=17); Zp = torch.linalg.matrix_exp(skewm(m, 18)) @ Z
    R = procrustes(Zp, Z)
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(m, dtype=torch.float64)[None], atol=1e-12)
    assert torch.allclose(R @ Z, Zp, atol=1e-10)
