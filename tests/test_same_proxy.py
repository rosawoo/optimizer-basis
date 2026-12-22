"""Algebra checks for the proposed same-proxy sign-pattern penalty (rev7 brief, section 4).
L_s(W) = lam/2 [sum_i s_i a_i (|w_i|^2 - |w0_i|^2)]^2. At W0: value and gradient vanish, the Hessian
block (i,k) is 4 lam s_i s_k a_i a_k w0_i w0_k^T, diagonal blocks do not depend on s, and the Hessian
annihilates orbit tangents Omega W0."""
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def penalty(W, W0, a, s, lam):
    return lam / 2 * ((s * a * ((W ** 2).sum(0) - (W0 ** 2).sum(0))).sum()) ** 2


def hess(W0, a, s, lam):
    f = lambda w: penalty(w.reshape(W0.shape), W0, a, s, lam)
    return torch.autograd.functional.hessian(f, W0.reshape(-1).clone())


def test_same_proxy_blocks():
    g = torch.Generator().manual_seed(0)
    m, n = 4, 6
    W0 = torch.randn(m, n, generator=g); a = torch.rand(n, generator=g) + 0.5
    a = a / torch.sqrt((a ** 2 * (W0 ** 2).sum(0)).sum()); lam = 0.7
    s1 = torch.ones(n); s2 = torch.tensor([1., -1, 1, -1, 1, -1])
    W0r = W0.clone().requires_grad_(True)
    v = penalty(W0r, W0, a, s2, lam); v.backward()
    assert abs(v.item()) < 1e-14 and W0r.grad.abs().max() < 1e-14
    H1, H2 = hess(W0, a, s1, lam), hess(W0, a, s2, lam)
    # vec is row-major over (m, n): index j*n + i. Column-i block = entries with i fixed.
    idx = lambda i: [j * n + i for j in range(m)]
    for i in range(n):
        for k in range(n):
            B1 = H1[np.ix_(idx(i), idx(k))]; B2 = H2[np.ix_(idx(i), idx(k))]
            pred = 4 * lam * s2[i] * s2[k] * a[i] * a[k] * torch.outer(W0[:, i], W0[:, k])
            assert torch.allclose(B2, pred, atol=1e-12)
            if i == k:
                assert torch.allclose(B1, B2, atol=1e-12)
    # cross blocks differ when signs differ
    assert not torch.allclose(H1[np.ix_(idx(0), idx(1))], H2[np.ix_(idx(0), idx(1))])
    # orbit tangents are in the kernel
    Om = torch.randn(m, m, generator=g); Om = Om - Om.T
    t = (Om @ W0).reshape(-1)
    assert (H2 @ t).abs().max() < 1e-12 and (H1 @ t).abs().max() < 1e-12
    # diagonal blocks after a common hidden rotation agree too
    Q, _ = torch.linalg.qr(torch.randn(m, m, generator=g))
    for i in range(n):
        B1 = H1[np.ix_(idx(i), idx(i))]; B2 = H2[np.ix_(idx(i), idx(i))]
        assert torch.allclose(Q @ B1 @ Q.T, Q @ B2 @ Q.T, atol=1e-12)
