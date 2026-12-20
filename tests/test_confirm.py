import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
torch.set_num_threads(1)
from src.tms import Cfg, train, sample, effective, forward, loss_per_model, haar
from src.confirm import train_confirm, grad_second_moment, phi_of, phi_z


def test_train_confirm_matches_tms_train():
    for model, rot in [('ltms', False), ('ltms', True), ('rae', False)]:
        cfg = Cfg(model=model, n=12, m=4, T=60, log_every=20)
        a, Pa, _ = train(cfg, 'adam', [0.01, 0.02], [3000, 3001], data_seed=31, rot=rot)
        b, Pb, _ = train_confirm(cfg, 'adam', [0.01, 0.02], [3000, 3001], data_seed=31, rot=rot)
        assert a == b
        for x, y in zip(Pa, Pb):
            assert torch.equal(x, y)


def test_fixed_batch_reuses_one_batch():
    cfg = Cfg(n=12, m=4, T=40, log_every=20, B=32)
    l1, _, _ = train_confirm(cfg, 'adam', [0.01], [3000], 31, fixed_batch=32, fixed_batch_seed=32)
    l2, _, _ = train_confirm(cfg, 'adam', [0.01], [3000], 999, fixed_batch=32, fixed_batch_seed=32)
    l3, _, _ = train_confirm(cfg, 'adam', [0.01], [3000], 31)
    assert l1 == l2          # data_seed irrelevant with a fixed batch
    assert l1 != l3


def test_grad_second_moment_matches_autograd():
    torch.set_default_dtype(torch.float64)
    try:
        cfg = Cfg(n=8, m=3, S=0.5, imp=0.9)
        g = torch.Generator().manual_seed(0)
        W = torch.randn(2, 3, 8, generator=g) * 0.5
        b = torch.randn(2, 8, 1, generator=g) * 0.1
        x = sample(cfg, 2, 16, g).double()
        M = grad_second_moment(cfg, W, b, x, chunk=5)
        ref = torch.zeros_like(M)
        for s in range(16):
            Wp = W.clone().requires_grad_(True)
            _, y = forward(cfg, (Wp, b), x[:, :, s:s + 1])
            G = torch.autograd.grad(loss_per_model(cfg, y, x[:, :, s:s + 1]).sum(), Wp)[0]
            ref += torch.einsum('kjn,kln->knjl', G, G)
        assert torch.allclose(M, ref / 16, atol=1e-10)
    finally:
        torch.set_default_dtype(torch.float32)


def test_phi_rotation_covariance():
    # Phi of (Q W) in identity frame == Phi of W in frame Q
    torch.set_default_dtype(torch.float64)
    try:
        cfg = Cfg(n=8, m=3, S=0.5)
        g = torch.Generator().manual_seed(1)
        W = torch.randn(2, 3, 8, generator=g)
        b = torch.zeros(2, 8, 1)
        x = sample(cfg, 2, 64, g).double()
        Q = haar(2, 3, g)
        I = torch.eye(3).expand(2, 3, 3)
        a = phi_of(grad_second_moment(cfg, Q @ W, b, x), I)
        c = phi_of(grad_second_moment(cfg, W, b, x), Q)
        assert torch.allclose(a, c, atol=1e-8)
    finally:
        torch.set_default_dtype(torch.float32)


def test_phi_z_shapes_and_finite():
    cfg = Cfg(n=12, m=4)
    W = torch.randn(3, 4, 12)
    z, rel = phi_z(cfg, W, torch.zeros(3, 12, 1), nprobe=256, nrot=8)
    assert z.shape == (3,) and torch.isfinite(z).all() and torch.isfinite(rel).all()
