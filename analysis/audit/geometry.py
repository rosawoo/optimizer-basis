"""Geometry diagnostics for tied L-TMS weights W (m x n), numpy, single model.

Definitions (used throughout the revised paper):
- represented feature (norm rule, as in the original paper): ||W_:,i|| > 0.5 max_k ||W_:,k||.
- functionally represented feature: the model reconstructs a unit input e_i with
  xhat_i(e_i) = ReLU((W^T W)_ii + b_i) >= 0.5 (common amplitude c = 1).
- FL (feature localization, column-wise): mean_i max_j W_ji^2 / sum_j W_ji^2 over represented i.
- NS (neuron selectivity, row-wise): mean_j max_i W_ji^2 / sum_i W_ji^2 over neurons with
  nonzero rows, using only represented features. For the linear hidden layer h = W x, the
  response of neuron j to a unit input on feature i is W_ji, so NS is a response-based
  monosemanticity score.
- signed neuron selectivity (NS+): the same, but each neuron is split into its positive and
  negative half (h_j^+ = ReLU(h_j), h_j^- = ReLU(-h_j)); a [I, -I] code has NS = 0.5, NS+ = 1.
- dominant axis of feature i: argmax_j W_ji^2. Features per axis: number of represented features
  sharing a dominant axis (for axes with >= 1 feature).
- antipodal pair: represented i, k with cos(W_i, W_k) < -0.9 (Elhage et al. 2022 call these
  antipodal pairs). Opposite-sign same-axis pair: i, k share the dominant axis and the signs of
  W_{j*,i} and W_{j*,k} differ.
"""
import numpy as np


def haar(m, rng):
    Q, R = np.linalg.qr(rng.standard_normal((m, m)))
    return Q * np.sign(np.diag(R))[None]


def rep_norm(W):
    nr = np.linalg.norm(W, axis=0)
    return nr > 0.5 * nr.max()


def fl(W, rep=None):
    rep = rep_norm(W) if rep is None else rep
    W2 = W ** 2
    f = W2.max(0) / np.maximum(W2.sum(0), 1e-30)
    return f[rep].mean() if rep.any() else np.nan


def ns(W, rep=None, signed=False):
    rep = rep_norm(W) if rep is None else rep
    Wr = W[:, rep]
    rows = [np.clip(Wr, 0, None), np.clip(-Wr, 0, None)] if signed else [Wr]
    out = []
    for X in rows:
        X2 = X ** 2
        s = X2.sum(1)
        ok = s > 1e-12 * max(s.max(), 1e-30)
        out.append((X2.max(1)[ok] / s[ok]))
    v = np.concatenate(out)
    return v.mean() if len(v) else np.nan


def null_mean(fn, W, rng, nrot=256):
    m = W.shape[0]
    return float(np.mean([fn(haar(m, rng) @ W) for _ in range(nrot)]))


# exact Haar mean of FL for any nonempty represented set of nonzero columns (analysis/theory/haar_null.py,
# 4e7-sample Monte Carlo, SE <= 2e-5): f(m) = E max_j u_j^2, u ~ Unif(S^{m-1}).
F_EXACT = {10: 0.379977, 20: 0.245823, 40: 0.152326}


def f_exact(m):
    if m not in F_EXACT:
        g = np.random.default_rng(m).standard_normal((4_000_000, m)) ** 2
        F_EXACT[m] = float((g.max(1) / g.sum(1)).mean())
    return F_EXACT[m]


def at_exact(W):
    f0 = f_exact(W.shape[0])
    return (fl(W) - f0) / (1 - f0)


def norm_score(x, x0):
    return (x - x0) / (1 - x0)


def functional_rep(W, b, c=1.0):
    G = W.T @ W
    return np.maximum(c * np.diag(G) + b.ravel(), 0) >= 0.5 * c


def pair_stats(W, rep=None):
    rep = rep_norm(W) if rep is None else rep
    idx = np.where(rep)[0]
    Wr = W[:, idx]
    nr = np.linalg.norm(Wr, axis=0)
    C = (Wr.T @ Wr) / np.outer(nr, nr)
    np.fill_diagonal(C, 0)
    iu = np.triu_indices(len(idx), 1)
    antipodal = int((C[iu] < -0.9).sum())
    feats_in_antipodal = int(((C < -0.9).any(1)).sum())
    dom = np.argmax(Wr ** 2, 0)
    sgn = np.sign(Wr[dom, np.arange(len(idx))])
    m = W.shape[0]
    per_axis = np.bincount(dom, minlength=m)
    opp = 0
    for j in range(m):
        s = sgn[dom == j]
        opp += int((s > 0).sum() * (s < 0).sum())
    return dict(antipodal_pairs=antipodal, feats_in_antipodal=feats_in_antipodal,
                opp_sign_same_axis_pairs=opp,
                feats_per_used_axis=float(per_axis[per_axis > 0].mean()),
                max_feats_per_axis=int(per_axis.max()), axes_used=int((per_axis > 0).sum()),
                per_axis=per_axis.tolist())


def ltms_loss(W, b, x, imp):
    """Per-model loss on probe x (n, N) with importance weights imp (n,)."""
    y = np.maximum(W.T @ (W @ x) + b, 0)
    return float((imp[:, None] * (y - x) ** 2).sum(0).mean())


def sample(n, S, N, rng):
    return rng.random((n, N)) * (rng.random((n, N)) > S)


def all_metrics(W, b, rng, nrot=256):
    rep = rep_norm(W)
    d = dict(FL=fl(W, rep), NS=ns(W, rep), NSs=ns(W, rep, signed=True), nrep=int(rep.sum()),
             nfunc=int(functional_rep(W, b).sum()))
    d['FL0'] = null_mean(fl, W, rng, nrot)
    d['NS0'] = null_mean(ns, W, rng, nrot)
    d['NSs0'] = null_mean(lambda X: ns(X, signed=True), W, rng, nrot)
    d['At'] = norm_score(d['FL'], d['FL0'])
    d['Ns'] = norm_score(d['NS'], d['NS0'])
    d['Nss'] = norm_score(d['NSs'], d['NSs0'])
    d.update(pair_stats(W, rep))
    return d
