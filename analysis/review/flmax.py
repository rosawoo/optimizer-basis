"""Geometry ceiling for feature localization: FL_max(W) = max_{Q in O(m)} FL(QW).

FL is non-smooth (a max over neurons), so we maximize a smooth surrogate,
    mean_i (sum_j r_ji^p)^(1/p),  r_ji = (QW)_ji^2 / ||W_i||^2  (represented features i),
with p annealed from 2 to 64, over Q = Q0 expm(A - A^T), from Q0 = I and `restarts` Haar starts.
The exact FL is evaluated along the way and the best value is kept, including Q = I.
The result is a numerical LOWER BOUND on the true maximum. The represented set is rotation-invariant,
so it is fixed by W.
"""
import numpy as np
import torch


def fl_np(W, rep):
    W2 = W ** 2
    return float((W2.max(0) / np.maximum(W2.sum(0), 1e-30))[rep].mean())


def fl_max(W, restarts=7, steps=400, seed=0, lr=0.05):
    m = W.shape[0]
    nr = np.linalg.norm(W, axis=0)
    rep = nr > 0.5 * nr.max()
    Wr = torch.tensor(W[:, rep], dtype=torch.float64)
    norms2 = (Wr ** 2).sum(0)
    g = torch.Generator().manual_seed(seed)
    Q0s = [torch.eye(m, dtype=torch.float64)]
    for _ in range(restarts):
        Z = torch.randn(m, m, generator=g, dtype=torch.float64)
        Q, R = torch.linalg.qr(Z)
        Q0s.append(Q * torch.sign(torch.diagonal(R))[None])
    Q0 = torch.stack(Q0s)  # (R, m, m)
    A = torch.zeros_like(Q0, requires_grad=True)
    opt = torch.optim.Adam([A], lr=lr)
    best = fl_np(W, rep)
    best_Q = np.eye(m)

    def exact(Q):
        X = (Q @ Wr) ** 2
        return (X.max(1).values / norms2).mean(1)  # (R,)

    for s in range(steps + 1):
        Q = Q0 @ torch.linalg.matrix_exp(A - A.transpose(1, 2))
        with torch.no_grad():
            e = exact(Q)
            k = int(e.argmax())
            if float(e[k]) > best:
                best, best_Q = float(e[k]), Q[k].numpy().copy()
        if s == steps:
            break
        p = 2.0 * (32.0 ** (s / steps))  # 2 -> 64
        r = (Q @ Wr) ** 2 / norms2
        sur = (r.clamp_min(1e-300) ** p).sum(1) ** (1 / p)
        loss = -sur.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return best, best_Q


if __name__ == '__main__':
    m = 6
    W = np.concatenate([np.eye(m), -np.eye(m)], 1)
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((m, m)))
    print('[Q,-Q] ceiling (expect 1):', fl_max(Q @ W)[0])
    W4 = np.concatenate([np.eye(m)] * 4, 1) + 0.0
    print('4 copies per axis, rotated (expect 1):', fl_max(Q @ W4)[0])
    Wg = rng.standard_normal((10, 40))
    print('Gaussian 10x40: FL', fl_np(Wg, np.linalg.norm(Wg, axis=0) > 0), 'ceiling', fl_max(Wg)[0])
