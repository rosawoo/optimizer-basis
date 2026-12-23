"""Tests for the rev8 theory note (paper/THEORY_NOTE_rev8.md); scripts in analysis/theory/rev8_*.py."""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'theory'))
import rev8_common as C            # noqa: E402
import rev8_sign_lemma as L        # noqa: E402
import rev8_patching as P          # noqa: E402
import rev8_sigma_metric as SM     # noqa: E402
import rev8_interference as I      # noqa: E402


def closed_form_G(r, theta, a, i):
    W = C.frame2(r, theta)
    G = np.zeros_like(W); G[:, i] = 4 * a ** 2 * (r ** 2 - 1) * W[:, i]
    return W, G


@pytest.mark.parametrize('r', [0.8, 0.999, 1.001, 1.3])
@pytest.mark.parametrize('theta', [0.01, 0.3, 0.7])
@pytest.mark.parametrize('i', range(4))
def test_gradient_constant_and_lemma_vs_sylvester(r, theta, i):
    a, eps = 0.6, 1e-6
    W, Gf = closed_form_G(r, theta, a, i)
    x = np.zeros(4); x[i] = a
    Gt, _ = C.grad_torch(W, np.zeros(4), x[:, None], np.ones(4))
    assert np.allclose(Gt, Gf, rtol=1e-9, atol=1e-14)
    D = C.adam_first_step(Gf, L.ETA, eps)
    T, Om = C.tangent(W, D)
    om = L.omega_formula(r, theta, a, eps)
    assert Om[1, 0] == pytest.approx(om, rel=1e-8)
    assert np.allclose(T, om * C.J2 @ W, rtol=1e-8, atol=1e-20)
    T2, _ = C.tangent_lstsq(W, D)
    assert np.allclose(T, T2, rtol=1e-8, atol=1e-18)


def test_matches_repo_skew_solve():
    torch = pytest.importorskip('torch')
    sys.path.insert(0, os.path.join(HERE, '..'))
    from src.continuation import skew_solve
    rng = np.random.default_rng(0)
    W = rng.normal(size=(5, 12)); D = rng.normal(size=(5, 12))
    Wt = torch.tensor(W)[None]; Dt = torch.tensor(D)[None]
    s, U = torch.linalg.eigh(Wt @ Wt.transpose(1, 2))
    Om_repo = skew_solve(Wt, Dt, s, U)[0].numpy()
    _, Om = C.tangent(W, D)
    assert np.allclose(Om, Om_repo, atol=1e-12)


@pytest.mark.parametrize('eps', [1e-8, 1e-3, 1e-1])
def test_sign_table(eps):
    for i in range(4):
        for r, sgn in [(1.2, 1), (0.8, -1)]:
            W, G = closed_form_G(r, 0.3, 0.7, i)
            dF = np.sum(C.gradF(W) * C.tangent(W, C.adam_first_step(G, 1e-3, eps))[0])
            assert np.sign(dF) == sgn
            Ds = -1e-3 * G / (np.sqrt(np.mean(G ** 2)) + eps)      # scalar normaliser: no tangent
            assert np.linalg.norm(C.tangent(W, Ds)[0]) < 1e-15
        for r, th in [(1.0, 0.3), (1.2, 0.0), (1.2, np.pi / 4)]:
            W, G = closed_form_G(r, th, 0.7, i)
            dF = np.sum(C.gradF(W) * C.tangent(W, C.adam_first_step(G, 1e-3, eps))[0])
            assert abs(dF) < 1e-15


def test_H_has_zero_first_order_effect_on_frame():
    W, G = closed_form_G(1.2, 0.3, 0.7, 2)
    D = C.adam_first_step(G, 1e-2, 1e-8)
    T, _ = C.tangent(W, D)
    assert abs(np.sum(C.gradF(W) * (D - T))) < 1e-15


def test_ema_frozen_formula():
    rng = np.random.default_rng(1)
    W = C.frame2(1.1, 0.4)
    opt = C.Adam(W.shape)
    gs = np.zeros((50, 4))
    for t in range(50):
        i = int(rng.integers(4)); a = rng.random()
        x = np.zeros(4); x[i] = a
        G = np.zeros_like(W); G[:, i] = 4 * a * a * (1.1 ** 2 - 1) * W[:, i]
        gs[t, i] = 4 * a * a * (1.1 ** 2 - 1)
        D = opt.step(G, 1e-3)
    w1 = 0.1 * 0.9 ** (49 - np.arange(50)) / (1 - 0.9 ** 50)
    w2 = 0.001 * 0.999 ** (49 - np.arange(50)) / (1 - 0.999 ** 50)
    g1, g2 = w1 @ gs, w2 @ gs ** 2
    D0 = -1e-3 * W * g1 / (np.abs(W) * np.sqrt(g2) + 1e-8)
    assert np.allclose(D, D0, rtol=1e-10, atol=1e-18)


def test_rank_one_patching_identity():
    rng = np.random.default_rng(2)
    for _ in range(50):
        m, n = 4, 9
        W = rng.normal(size=(m, n)); Q = P.haar(m, rng)
        xb = rng.random(n) * (rng.random(n) < 0.4); i = 3
        xs = xb.copy(); xs[i] += 0.7
        for Wc in (W, Q @ W):
            u = Wc[:, i] / np.linalg.norm(Wc[:, i])
            hb, hs = Wc @ xb, Wc @ xs
            assert np.allclose(hb + np.outer(u, u) @ (hs - hb), hs, atol=1e-13)


def test_prop1_identity():
    rng = np.random.default_rng(3)
    import itertools
    m = 3
    Q = P.haar(m, rng); W = np.hstack([Q, -Q]); n = 2 * m
    dec = lambda h: np.maximum(W.T @ h, 0)
    for i in range(n):
        xs = np.zeros(n); xs[i] = 0.9; hs = W @ xs
        for k in range(m + 1):
            for S in itertools.combinations(range(m), k):
                hp = np.zeros(m); hp[list(S)] = hs[list(S)]
                R = P.recovery(dec(hp), dec(hs), dec(np.zeros(m)))
                assert R == pytest.approx(np.sum(W[list(S), i] ** 2), abs=1e-12)


def test_sigma_projection():
    rng = np.random.default_rng(4)
    W = rng.normal(size=(3, 7)); D = rng.normal(size=(3, 7))
    A = rng.normal(size=(7, 7)); Sig = A @ A.T + 0.1 * np.eye(7)
    T, _ = C.tangent(W, D, Sig)
    for E in SM.skew_basis(3):
        assert abs(np.trace((D - T) @ Sig @ (E @ W).T)) < 1e-10
    assert np.allclose(T, C.tangent_lstsq(W, D, Sig)[0], atol=1e-10)
    assert np.allclose(C.tangent(W, D, 2.5 * np.eye(7))[0], C.tangent(W, D)[0], atol=1e-12)
    # data second moment: not isotropic; coincides with Frobenius only when W 1 = 0
    Sd = SM.data_sigma(6, 0.7)
    assert Sd[0, 1] == pytest.approx(0.3 ** 2 / 4) and Sd[0, 0] == pytest.approx(0.1)
    Q = P.haar(3, rng); Wf = np.hstack([Q, -Q]); D6 = rng.normal(size=(3, 6))
    assert np.allclose(C.tangent(Wf, D6, Sd)[0], C.tangent(Wf, D6)[0], atol=1e-12)
    Wr = rng.normal(size=(3, 6))
    assert not np.allclose(C.tangent(Wr, D6, Sd)[0], C.tangent(Wr, D6)[0], atol=1e-3)


def test_M_metric_beta1_zero():
    rng = np.random.default_rng(5)
    W = rng.normal(size=(4, 10)); b = rng.normal(size=10) * 0.1
    X = rng.random((10, 32)) * (rng.random((10, 32)) > 0.5)
    G, _ = C.grad(W, b, X, 0.9 ** np.arange(10))
    M = rng.random(W.shape) + 0.1
    D = -1e-3 * G / M
    Om = rng.normal(size=(4, 4)); Om -= Om.T
    assert abs(np.sum(D * M * (Om @ W))) < 1e-15 * np.linalg.norm(G) * np.linalg.norm(Om @ W) * 1e3
    assert abs(np.sum(G * (Om @ W))) < 1e-12 * np.linalg.norm(G) * np.linalg.norm(Om @ W)


def test_interference_symmetric_fit():
    cfg = I.SCEN['S0 symmetric m=2']
    m, n, imp, b, X, pr = I.setup(cfg, 0.3, 4)
    U = I.directions(2, 0.3)
    W = U * I.common_fit(U, b, imp, X, pr)
    Gs, EG, EG2 = I.moments(W, b, imp, X, pr)
    assert np.abs(EG).max() < 1e-12                              # critical point by symmetry
    assert abs(I.dF_T(W, I.drift_I(EG, EG2, 8))) < 1e-15           # expected-moment drift vanishes
    assert I.dF_T(W, I.drift_Iprime(Gs, pr, 8, 0.9, 0.999)) > 0    # m-v correlation term aligns
    assert I.dF_T(W, I.drift_II(Gs, pr)) > 0                       # sign-mean drift aligns


def test_certificate_inequality():
    rng = np.random.default_rng(6)
    for _ in range(100):
        W = rng.normal(size=(3, 8)); gF = C.gradF(W)
        D, D0 = rng.normal(size=W.shape), rng.normal(size=W.shape)
        PD, PD0, PgF = (C.tangent(W, Z)[0] for Z in (D, D0, gF))
        assert abs(np.sum(gF * PD) - np.sum(gF * PD0)) <= np.linalg.norm(PgF) * np.linalg.norm(PD - PD0) * (1 + 1e-12)
