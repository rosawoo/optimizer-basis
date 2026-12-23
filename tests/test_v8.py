"""Tests for the revision-8 arms of src/ordinary.py (finite Procrustes removal and optimizer controls)."""
import math
import numpy as np
import torch
from src.tms import Cfg
from src.ordinary import run_slots
from src.continuation import procrustes_R



import pytest as _pytest
import torch as _torch

@_pytest.fixture(autouse=True)
def _float32_default():
    """Other test modules switch torch's default dtype to float64; these tests need float32."""
    old = _torch.get_default_dtype()
    _torch.set_default_dtype(_torch.float32)
    yield
    _torch.set_default_dtype(old)

def _slots(cfg, arms, seed=0):
    g = torch.Generator().manual_seed(seed)
    K = len(arms)
    W0 = torch.randn(cfg.m, cfg.n, generator=g) / math.sqrt(cfg.n)
    z = lambda *s: torch.zeros(K, *s)
    return dict(sidx=[0] * K, arm=arms, W=W0.repeat(K, 1, 1), b=z(cfg.n, 1), MW=z(cfg.m, cfg.n), VW=z(cfg.m, cfg.n),
                Mb=z(cfg.n, 1), Vb=z(cfg.n, 1), tbc=[0] * K, peak=[0.064] * K, off=[0] * K, Tsch=[1000] * K)


def _run(arms, T=30, seed=0):
    cfg = Cfg(model='ltms', n=12, m=5, S=0.8, imp=0.97, B=64)
    sl = _slots(cfg, arms, seed)
    G = lambda s: torch.Generator().manual_seed(s)
    return cfg, run_slots(cfg, 1, sl, T, [G(seed + 1)], [G(seed + 2)], G(seed + 3), set(range(T + 1)))


def test_procrustes_is_polar_factor():
    g = torch.Generator().manual_seed(4)
    W = torch.randn(3, 5, 9, generator=g, dtype=torch.float64)
    B = W + 0.1 * torch.randn(3, 5, 9, generator=g, dtype=torch.float64)
    R = procrustes_R(W, B)
    best = (R @ B - W).flatten(1).norm(dim=1)
    for _ in range(200):                     # no random orthogonal matrix does better
        Q, _ = torch.linalg.qr(torch.randn(5, 5, generator=g, dtype=torch.float64))
        assert torch.all((Q @ B - W).flatten(1).norm(dim=1) >= best - 1e-12)
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(5, dtype=torch.float64).expand(3, 5, 5), atol=1e-12)


def test_proc_arm_keeps_proposal_gram_and_outputs():
    cfg, res = _run(['adam', 'proc'])
    acc = res['snaps']['acc'][-1]
    assert float(acc['gram_proc'][1]) < 1e-12 and float(acc['out_proc'][1]) < 1e-12
    assert float(acc['gram_proc'][0]) == 0.0           # only proc slots are checked


def test_proc_first_step_same_function_as_adam():
    cfg, res = _run(['adam', 'proc'], T=1)
    W = res['snaps']['W'][1].double()
    G = W.transpose(1, 2) @ W
    assert torch.allclose(G[0], G[1], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(W[0], W[1])


def test_scalv_and_sgdm_have_no_tangent_from_zero_state():
    # first step from zero state: scalar-normalised Adam and SGD are equivariant -> tangent share tiny
    cfg, res = _run(['scalv', 'sgdm', 'adam'], T=1)
    a = res['snaps']['acc'][-1]
    share = (a['tsq'] / a['sq_prop'].clamp_min(1e-300))
    assert float(share[0]) < 1e-10 and float(share[1]) < 1e-10 and float(share[2]) > 1e-6


def test_adam_arm_unchanged_by_new_arms():
    _, r1 = _run(['adam'], T=20, seed=3)
    _, r2 = _run(['adam', 'proc', 'scalv', 'b1zero', 'sgdm'], T=20, seed=3)
    assert torch.equal(r1['snaps']['W'][-1][0], r2['snaps']['W'][-1][0])


def test_adam_arm_bit_exact_against_stored_v7_fork():
    import os
    import pytest
    from scripts.run_v7 import cfg_of, gen, load_state
    p, q = 'results/v7_final/C2__Dbase__s7800.npz', 'results/v7_final/C2__Dfork6000__s7800.npz'
    if not (os.path.exists(p) and os.path.exists(q)):
        pytest.skip('stored v7 runs not present')
    base, F = np.load(p), np.load(q)
    fa = [str(a) for a in F['arm']].index('adam')
    i = list(F['t']).index(100)
    arms = ['adam', 'adam_alt', 'rm', 'rm_u', 'rev', 'proc', 'scalv', 'b1zero', 'sgdm']
    st, tbc, g = load_state(base, 6000)
    K = len(arms)
    rep = {k: st[k].unsqueeze(0).repeat(K, *[1] * st[k].dim()).clone() for k in st}
    sl = dict(sidx=[0] * K, arm=arms, **rep, tbc=[tbc] * K, peak=[0.064] * K, off=[6000] * K, Tsch=[18000] * K)
    torch.set_num_threads(1)
    r = run_slots(cfg_of('C2'), 1, sl, 100, [g], [gen(7800 + 561_555)], gen(7800 + 783_777), {100})
    assert np.array_equal(r['snaps']['W'][-1][0].numpy(), F['W'][i, fa])
