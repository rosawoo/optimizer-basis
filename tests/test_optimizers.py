import math, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch
torch.set_num_threads(1)
from src.optimizers import (polar, ns5, kaon_chaos, kaon_scalar, kaon_iid, freon, StackedOpt,
                            MatrixOpt, fro)
from src.tms import Cfg, train, haar, init_params, effective, forward, loss_per_model, sample, fl_stat


def _rand(K=4, r=10, c=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(K, r, c, generator=g, dtype=torch.float64)


def test_polar_orthogonal():
    for (r, c) in [(10, 40), (40, 10), (16, 16)]:
        G = _rand(r=r, c=c)
        D = polar(G)
        k = min(r, c)
        P = D @ D.transpose(1, 2) if r <= c else D.transpose(1, 2) @ D
        assert torch.allclose(P, torch.eye(k, dtype=G.dtype).expand_as(P), atol=1e-10)


def test_ns5_approximately_orthogonal_and_equivariant():
    G = _rand(r=16, c=16)
    D = ns5(G)
    s = torch.linalg.svdvals(D)
    assert (s > 0.6).all() and (s < 1.3).all()  # Keller coefficients: sigma in ~[0.68,1.2]
    g = torch.Generator().manual_seed(1)
    R = torch.linalg.qr(torch.randn(4, 16, 16, generator=g, dtype=torch.float64))[0]
    Q = torch.linalg.qr(torch.randn(4, 16, 16, generator=g, dtype=torch.float64))[0]
    assert torch.allclose(ns5(R @ G @ Q), R @ ns5(G) @ Q, atol=1e-8)
    assert torch.allclose(polar(R @ G @ Q), R @ polar(G) @ Q, atol=1e-8)


def test_freon_half_is_polar_and_zero_is_identity():
    G = _rand(r=12, c=12)
    assert torch.allclose(freon(G, 0.5), polar(G), atol=1e-10)
    assert torch.allclose(freon(G, 0.0), G, atol=1e-10)


def test_kaon_singular_values_match_scalar_map():
    G = _rand(K=2, r=12, c=12)
    sv = torch.linalg.svdvals(kaon_chaos(G))
    s0 = torch.linalg.svdvals(G) / fro(G)[:, 0]
    pred = kaon_scalar(s0)
    assert torch.allclose(torch.sort(sv, 1).values, torch.sort(pred.abs(), 1).values, atol=1e-8)


def test_kaon_iid_shares_singular_vectors():
    G = _rand(K=2, r=8, c=8)
    D = kaon_iid(G)
    U, S, Vh = torch.linalg.svd(G)
    M = U.transpose(1, 2) @ D @ Vh.transpose(1, 2)
    off = M - torch.diag_embed(torch.diagonal(M, dim1=1, dim2=2))
    assert off.abs().max() < 1e-10
    d = torch.diagonal(M, dim1=1, dim2=2)
    assert (d >= 0).all() and (d <= 1).all()


def test_matrixopt_frobenius_normalized():
    for arm in ['polar', 'muon_ns5', 'normsgd', 'kaon_chaos', 'kaon_iid', 'freon_0.25', 'freon_0.75']:
        W = torch.zeros(3, 8, 8)
        o = MatrixOpt(arm, W, torch.ones(3))
        D = o.direction(torch.randn(3, 8, 8))
        assert torch.allclose(D.flatten(1).norm(dim=1), torch.full((3,), math.sqrt(8)), atol=1e-4), arm


def test_rotated_adam_equals_adam_in_rotated_frame():
    """Adam-rotH on W' with W=R W' is exactly Adam run on W' in R's frame: check that
    the effective trajectory differs from plain Adam (not equivariant) but plain Adam
    run on the loss L(R W') reproduces it step by step."""
    cfg = Cfg(model='rae', n=12, m=6, S=0.8, T=30, log_every=30, n_probe=64)
    seeds = [3, 4]
    torch.manual_seed(0)
    # path 1: train() with rot=True
    logs1, P1, R1 = train(cfg, 'adam', [1e-2, 1e-2], seeds, data_seed=5, rot=True)
    # path 2: manual Adam on primed params with explicit R
    P, isM, R = init_params(cfg, seeds, True)
    assert torch.allclose(R, R1)
    opt = StackedOpt('adam', P, isM, torch.tensor([1e-2, 1e-2]))
    gen = torch.Generator().manual_seed(5)
    from src.optimizers import lr_factor
    for t in range(1, cfg.T + 1):
        x = sample(cfg, 2, cfg.B, gen)
        E = effective(cfg, P, R)
        L = loss_per_model(cfg, forward(cfg, E, x)[1], x)
        opt.step(torch.autograd.grad(L.sum(), P), lr_factor(t, cfg.T))
    for a, b in zip(P, P1):
        assert torch.allclose(a, b, atol=1e-6)
    # and the rotated arm with R=I reduces to plain Adam: effective params differ from rot run
    logs0, P0, _ = train(cfg, 'adam', [1e-2, 1e-2], seeds, data_seed=5, rot=False)
    E0 = effective(cfg, P0, torch.eye(6).expand(2, 6, 6))
    E1 = effective(cfg, P1, R1)
    assert not torch.allclose(E0[0], E1[0], atol=1e-4)  # Adam is not rotation-equivariant


def test_sgd_and_muon_step_commute_with_hidden_rotation():
    """One SGD-m / Muon-polar step on L-TMS commutes with W -> R W (equivariance)."""
    cfg = Cfg(model='ltms', n=12, m=5, S=0.7)
    g = torch.Generator().manual_seed(0)
    W = torch.randn(1, 5, 12, generator=g, dtype=torch.float64)
    b = torch.zeros(1, 12, 1, dtype=torch.float64)
    x = sample(cfg, 1, 64, g).double()
    R = torch.linalg.qr(torch.randn(1, 5, 5, generator=g, dtype=torch.float64))[0]
    def one(arm, W0):
        P = [W0.clone().requires_grad_(True), b.clone().requires_grad_(True)]
        o = StackedOpt(arm, P, [True, False], torch.tensor([0.05], dtype=torch.float64), lr_bias=0.05)
        L = loss_per_model(cfg, forward(cfg, (P[0], P[1]), x)[1], x).sum()
        o.step(torch.autograd.grad(L, P))
        return P[0].detach()
    for arm in ['sgdm', 'muon_polar', 'muon_ns5']:
        assert torch.allclose(one(arm, R @ W), R @ one(arm, W), atol=1e-8), arm
    assert not torch.allclose(one('adam', R @ W), R @ one('adam', W), atol=1e-4)


def test_sgd_alignment_equals_haar_null_in_ltms():
    """Statistical test of Fact 1: SGD-m trained L-TMS has Atilde ~ 0 (and Adam does not)."""
    cfg = Cfg(model='ltms', n=20, m=5, S=0.9, T=600, log_every=600, n_probe=256)
    seeds = list(range(1000, 1048))
    logs, _, _ = train(cfg, 'sgdm', [0.3] * 48, seeds, data_seed=11)
    At = torch.tensor([l[-1]['At'] for l in logs])
    se = At.std() / math.sqrt(len(At))
    assert abs(At.mean()) < 3 * se + 0.01, (At.mean(), se)
