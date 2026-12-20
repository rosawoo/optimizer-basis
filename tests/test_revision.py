"""Checks for the revision's intervention and noise code (src/intervene.py, src/noise.py)."""
import torch
from src.tms import Cfg, forward
from src.intervene import adam_train, continue_copies, ARMS
from src.noise import run_noise


def _cfg():
    return Cfg(model='ltms', n=12, m=6, S=0.9, imp=1.0, B=64, T=40)


def test_rotated_copies_identical_predictions_and_sgd_equivariance():
    torch.manual_seed(0)
    cfg = _cfg()
    W, b, M, V, t0 = adam_train(cfg, [1, 2], 0.01, 40)
    r = continue_copies(cfg, [1, 2], W, b, M, V, t0, 0.005, 0.05, 30, snap=30, n_test=256)
    A = len(ARMS)
    x = torch.rand(1, cfg.n, 128).expand(2 * A, -1, -1)
    with torch.no_grad():
        _, y0 = forward(cfg, (r['W'][0], r['b'][0]), x)
    for s in range(2):
        base = s * A
        for k in range(A):  # every copy starts with identical predictions
            assert torch.allclose(y0[base + k], y0[base], atol=1e-5)
        # SGD-m is equivariant: rotated copy stays the rotation of the unrotated copy
        iI, iH = base + ARMS.index('sgd_I'), base + ARMS.index('sgd_H1')
        WI, WH = r['W'][-1][iI], r['W'][-1][iH]
        assert torch.allclose(r['R'][iH] @ WI, WH, atol=1e-4)


def test_noise_duplicate_arms_agree_and_lambda_changes_trajectory():
    cfg = _cfg()
    slots = [dict(seed=5, lr=0.01, lam_pre=0.0, lam_post=0.0, switch=10**9, online=False),
             dict(seed=5, lr=0.01, lam_pre=0.0, lam_post=0.0, switch=10**9, online=False),
             dict(seed=5, lr=0.01, lam_pre=1.0, lam_post=1.0, switch=10**9, online=False)]
    logs, W, b = run_noise(cfg, slots, N=128, Bm=32, T=20, log_every=10, n_test=256)
    assert torch.allclose(W[0], W[1])  # duplicate arms agree exactly
    assert not torch.allclose(W[0], W[2])  # noise changes the trajectory
