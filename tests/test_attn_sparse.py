import math
import pytest
import torch
from src import attn_sparse as A
from src.continuation import skew_solve, procrustes_R
from src.tms import haar


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.float64); yield; torch.set_default_dtype(old)


def _setup(K=3, B=64):
    cfg = A.Cfg()
    g = torch.Generator().manual_seed(0)
    Ps = [A.init(cfg, g) for _ in range(K)]
    P = {nm: torch.stack([p[nm] for p in Ps]) for nm in A.NAMES}
    P['b'] = P['b'] + 0.05 * torch.randn(P['b'].shape, generator=g)
    k, j, X = A.batch(cfg, B, g)
    return cfg, P, k.expand(K, -1, -1), j.expand(K, -1), X.expand(K, -1, -1, -1)


def test_rotation_symmetry_exact():
    cfg, P, k, j, X = _setup()
    y, _, _ = A.forward(P, k, j, X, cfg.d)
    Q = haar(3, cfg.m, torch.Generator().manual_seed(1)).double()
    P2 = dict(P); P2['WV'] = Q @ P['WV']; P2['WO'] = P['WO'] @ Q.transpose(1, 2)
    y2, _, _ = A.forward(P2, k, j, X, cfg.d)
    assert (y - y2).abs().max() < 1e-12


def test_tangent_first_order_and_orthogonal():
    cfg, P, *_ = _setup()
    Z = A.joint(P)
    dZ = torch.randn(Z.shape, generator=torch.Generator().manual_seed(2))
    s, U = torch.linalg.eigh(Z @ Z.transpose(1, 2))
    Om = skew_solve(Z, dZ, s, U)
    T = Om @ Z; H = dZ - T
    assert (Om + Om.transpose(1, 2)).abs().max() < 1e-14
    assert (T * H).sum((1, 2)).abs().max() < 1e-9 * dZ.pow(2).sum()
    # first-order: (Z + eps T)^T (Z + eps T) - Z^T Z = O(eps^2)
    for eps in [1e-3, 1e-4]:
        Ze = Z + eps * T
        d = (Ze.transpose(1, 2) @ Ze - Z.transpose(1, 2) @ Z).abs().max()
        assert d < 10 * eps ** 2 * T.abs().max() ** 2 * Z.shape[2]
    # planted rotation is recovered
    Om0 = torch.randn(3, cfg.m, cfg.m); Om0 = Om0 - Om0.transpose(1, 2)
    Om1 = skew_solve(Z, Om0 @ Z, s, U)
    assert (Om1 - Om0).abs().max() < 1e-8


def test_proc_edit_keeps_function_exactly():
    cfg, P, k, j, X = _setup()
    Z = A.joint(P)
    dZ = 0.01 * torch.randn(Z.shape, generator=torch.Generator().manual_seed(3))
    Bp = Z + dZ
    R = procrustes_R(Z, Bp)
    Zp = R @ Bp
    Pa = dict(P); Pa['WV'], Pa['WO'] = A.split(Bp, cfg.n)
    Pb = dict(P); Pb['WV'], Pb['WO'] = A.split(Zp, cfg.n)
    ya, _, _ = A.forward(Pa, k, j, X, cfg.d); yb, _, _ = A.forward(Pb, k, j, X, cfg.d)
    assert (ya - yb).abs().max() < 1e-12
    assert (Zp - Z).norm() <= (Bp - Z).norm() + 1e-12


def test_metrics_axis_and_rotation():
    cfg = A.Cfg()
    W = torch.zeros(1, cfg.m, cfg.n)
    for i in range(cfg.n):
        W[0, i % cfg.m, i] = (-1) ** i
    Av, nrep = A.atilde_cols(W, cfg.m)
    assert abs(Av.item() - 1) < 1e-12 and nrep.item() == cfg.n
    assert A.mass_k90(W).item() == 1
