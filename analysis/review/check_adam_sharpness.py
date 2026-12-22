"""Counterexample to 'concavity of sqrt => the adaptive-sharpness proxy favours localized columns'.

Reconstructed in this repository from the specification in the 2026-12-22 editorial request (the companion
file named there was not available here). Tied model x_hat = ReLU(W^T W x + b), squared reconstruction loss,
uniform importance, zero bias, m=2 neurons, n=4 features, two probes. Checks with exact autodiff Hessians
(torch, float64) and, independently, finite differences of the analytic gradient (NumPy).
Run: python analysis/review/check_adam_sharpness.py
"""
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def loss_t(w, X, m, n):
    W = w.view(m, n)
    Y = torch.relu(W.T @ W @ X)
    return ((Y - X) ** 2).sum(0).mean()


def hess(W, X):
    m, n = W.shape
    w = torch.tensor(W).reshape(-1)
    Xt = torch.tensor(X)
    return torch.autograd.functional.hessian(lambda v: loss_t(v, Xt, m, n), w).numpy()


def grad_np(W, X):
    """Analytic gradient of mean_k sum_i (relu(W^T W x_k)_i - x_ik)^2."""
    P = W.T @ W @ X
    r = 2 * (np.maximum(P, 0) - X) * (P > 0) / X.shape[1]
    return W @ (r @ X.T + X @ r.T)


def fd_diag(W, X, h=1e-6):
    d = np.zeros(W.size)
    for k in range(W.size):
        E = np.zeros(W.size); E[k] = h; E = E.reshape(W.shape)
        d[k] = ((grad_np(W + E, X) - grad_np(W - E, X)).reshape(-1)[k]) / (2 * h)
    return d


def FL(W):
    W2 = W ** 2
    return float((W2.max(0) / W2.sum(0)).mean())


def report(name, X):
    W = np.hstack([np.eye(2), -np.eye(2)])
    Q = np.array([[0.8, 0.6], [-0.6, 0.8]])
    out = {}
    for lab, M in [('W', W), ('QW', Q @ W)]:
        H = hess(M, X); d = np.diag(H)
        P = M.T @ M @ X
        out[lab] = dict(loss=float(loss_t(torch.tensor(M).reshape(-1), torch.tensor(X), 2, 4)), trH=float(np.trace(H)),
                        FL=FL(M), phi=float(np.sqrt(np.clip(d, 0, None)).sum()), min_diag=float(d.min()),
                        fd_err=float(np.abs(fd_diag(M, X) - d).max()), min_abs_preact=float(np.abs(P[np.abs(P) > 1e-12]).min()),
                        hess_sym_err=float(np.abs(H - H.T).max()), min_eig=float(np.linalg.eigvalsh(H).min()))
    same_fn = np.abs(np.maximum((W.T @ W) @ X, 0) - np.maximum(((Q @ W).T @ (Q @ W)) @ X, 0)).max()
    print(f'--- {name}: same function (max diff {same_fn:.1e})')
    for lab, v in out.items():
        print(f"  {lab:3s} loss {v['loss']:.1e}  trH {v['trH']:.6f}  FL {v['FL']:.4f}  Phi {v['phi']:.6f}  "
              f"min diag {v['min_diag']:.3f}  min eig {v['min_eig']:.2e}  FD err {v['fd_err']:.1e}  "
              f"min |preact| {v['min_abs_preact']:.3f}")
    return out


if __name__ == '__main__':
    X = np.array([[0.8, 0.4, 0, 0], [0, 0, 0.8, 0.4]]).T          # features x samples
    o = report('specified probe', X)
    assert abs(o['W']['trH'] - 9.6) < 1e-9 and abs(o['QW']['trH'] - 9.6) < 1e-9
    assert abs(o['W']['phi'] - 8.377709) < 1e-6 and abs(o['QW']['phi'] - 7.904694) < 1e-6
    assert o['W']['FL'] == 1.0 and abs(o['QW']['FL'] - 0.64) < 1e-12
    print('  => rotation lowers Phi (8.377709 -> 7.904694) while lowering FL (1 -> 0.64): counterexample holds')
    # symmetrized probe: both orders of (0.8, 0.4) on every feature pair that sits on different neurons
    P = []
    for i, j in [(0, 1), (2, 3), (0, 3), (1, 2)]:
        for u, v in [(0.8, 0.4), (0.4, 0.8)]:
            x = np.zeros(4); x[i] = u; x[j] = v; P.append(x)
    o2 = report('symmetrized probe (all non-antipodal pairs, both orders)', np.array(P).T)
    assert o2['W']['phi'] < o2['QW']['phi']
    print('  => ordering reverses: the localized frame now has the lower proxy')
    # block form of the per-column Hessian at W = [I, -I] under the symmetrized probe
    H = hess(np.hstack([np.eye(2), -np.eye(2)]), np.array(P).T)
    for i in range(4):
        idx = [r * 4 + i for r in range(2)]          # entries W[0,i], W[1,i] in row-major vec
        print(f'  column {i} block:', np.round(H[np.ix_(idx, idx)], 4).tolist())
