"""Tests for the protocol v4.1 engine (src/continuation2.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch
from src.tms import Cfg
from src.continuation import eig_S, skew_solve
from src.continuation2 import run_v41, ARMS2


def _small():
    torch.manual_seed(0)
    cfg = Cfg(n=12, m=6, S=0.9, imp=0.97, B=64)
    return cfg, run_v41(cfg, [11], T=40, T_b=60, snap_t={0, 1, 10, 40})


def test_replay_preserves_function_at_every_snapshot():
    cfg, r = _small()
    idx = [k for k, a in enumerate(r['arm']) if a == 'adam']
    x = torch.rand(cfg.n, 500, dtype=torch.float64) * (torch.rand(cfg.n, 500) > 0.5)
    for i in range(len(r['t'])):
        for k in idx:
            W, Z, b = r['W'][i, k].double(), r['Z'][i, k].double(), r['b'][i, k].double()
            assert torch.allclose(W.T @ W, Z.T @ Z, atol=1e-5)
            yW = torch.relu(W.T @ (W @ x) + b)
            yZ = torch.relu(Z.T @ (Z @ x) + b)
            assert (yW - yZ).abs().max() < 1e-5
    # the replay is a pure re-orientation: Z_t = R W_t with R orthogonal
    k = idx[0]
    W, Z = r['W'][-1, k].double(), r['Z'][-1, k].double()
    R = Z @ torch.linalg.pinv(W)
    assert torch.allclose(R @ R.T, torch.eye(cfg.m, dtype=torch.float64), atol=1e-3)


def test_arms_keep_step_length_and_tangent_signs():
    cfg, r = _small()
    acc = r['acc'][-1]
    for k, a in enumerate(r['arm']):
        if a in ('tanrm_n', 'tanrev_n', 'tanrand_n'):
            # step length matched to the proposed Adam step at every step => equal cumulative squares
            assert abs(acc['lensq'][k] - acc['sq_prop'][k]) < 1e-6 * acc['sq_prop'][k]
        if a == 'tanrm_n':
            assert acc['tsq'][k] < 1e-10 * acc['sq_prop'][k]
        if a in ('tanrev_n', 'tanrand_n', 'adam'):
            assert acc['tsq'][k] > 0
    assert set(r['arm']) == set(ARMS2)


def test_reversed_tangent_is_minus_tangent():
    torch.manual_seed(1)
    W = torch.randn(1, 5, 9, dtype=torch.float64)
    D = torch.randn(1, 5, 9, dtype=torch.float64)
    s, U = eig_S(W)
    T = skew_solve(W, D, s, U) @ W
    H = D - T
    Trev = skew_solve(W, H - T, s, U) @ W
    assert torch.allclose(Trev, -T, atol=1e-10)


def test_equivariant_polar_step_can_have_a_tangent():
    """Lemma 2 covers heavy-ball (and scalar-normalized) steps only. Counterexample: the exact polar (Muon)
    step is rotation-equivariant but not horizontal. L = tr(W B W^T)/2 is O(m)-invariant."""
    W = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64)
    Bm = torch.tensor([[2., 1.], [1., 2.]], dtype=torch.float64)
    G = W @ Bm
    U, _, Vh = torch.linalg.svd(G)
    P = U @ Vh
    assert torch.allclose(G @ W.T, W @ G.T)                       # gradient is horizontal
    L = P @ W.T - W @ P.T
    assert torch.allclose(L, torch.tensor([[0., -3.], [3., 0.]], dtype=torch.float64) / 37 ** 0.5, atol=1e-12)
    R = torch.linalg.qr(torch.randn(2, 2, dtype=torch.float64))[0]
    U2, _, Vh2 = torch.linalg.svd(R @ G)
    assert torch.allclose(U2 @ Vh2, R @ P, atol=1e-12)            # polar step is equivariant
