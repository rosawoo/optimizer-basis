import torch


def pen(W, A, G0, lam):
    return 0.5 * lam * ((A * (W.T @ W - G0)).sum()) ** 2


def test_penalty_zero_gradient_hessian_and_invariance():
    g = torch.Generator().manual_seed(0)
    m, n, lam = 4, 7, 0.3
    W0 = torch.randn(m, n, generator=g, dtype=torch.float64)
    A = torch.randn(n, n, generator=g, dtype=torch.float64); A = 0.5 * (A + A.T)
    G0 = W0.T @ W0
    W = W0.clone().requires_grad_(True)
    gr, = torch.autograd.grad(pen(W, A, G0, lam), W)
    assert gr.abs().max() < 1e-12
    H = torch.autograd.functional.hessian(lambda w: pen(w.view(m, n), A, G0, lam), W0.reshape(-1))
    v = (W0 @ A).reshape(-1)
    assert torch.allclose(H, 4 * lam * torch.outer(v, v), atol=1e-10)
    Q, _ = torch.linalg.qr(torch.randn(m, m, generator=g, dtype=torch.float64))
    W1 = W0 + 0.1 * torch.randn(m, n, generator=g, dtype=torch.float64)
    assert abs(float(pen(Q @ W1, A, G0, lam) - pen(W1, A, G0, lam))) < 1e-12
