"""Untied (v6b) sensitivity of encoder/decoder localization to the feature set used as denominator.
Sets: adaptive represented set (as in the paper), represented set fixed at the start, features functionally
covered at the start, and all nonzero columns. Contrast is Adam minus norm-matched joint removal,
averaged over the 4 copies within a checkpoint; checkpoint bootstrap. Exploratory (rev7 audit).
Usage: python analysis/review/untied_denominators.py"""
import glob, json
import numpy as np, pandas as pd
from analysis.audit.geometry import f_exact

f = f_exact(20)


def fl(X, S):
    X2 = X[:, S] ** 2
    return (((X2.max(0) / X2.sum(0)).mean()) - f) / (1 - f)


def rep(X):
    nr = np.linalg.norm(X, axis=0); return nr > 0.5 * nr.max()


rows = []
for p in sorted(glob.glob('results/untied_rm_final/s*.npz')):
    Z = np.load(p); arm = list(Z['arm']); T = len(Z['t']) - 1
    for k in range(len(arm)):
        E0, D0, b0 = [Z[q][0, k] for q in 'EDb']; E, D, b = [Z[q][T, k] for q in 'EDb']
        cov0 = np.maximum(np.diag(D0 @ E0) + b0.ravel(), 0) >= 0.5
        cov1 = np.maximum(np.diag(D @ E) + b.ravel(), 0) >= 0.5
        r = dict(seed=int(Z['seed'][k]), arm=arm[k], copy=int(Z['rot'][k]), ncov0=int(cov0.sum()), ncov1=int(cov1.sum()),
                 cov_lost=int((cov0 & ~cov1).sum()), cov_gained=int((~cov0 & cov1).sum()))
        for name, X0, X in [('enc', E0, E), ('dec', D0.T, D.T)]:
            R0, R1 = rep(X0), rep(X)
            nz = (np.linalg.norm(X0, axis=0) > 1e-8) & (np.linalg.norm(X, axis=0) > 1e-8)
            r[f'n_rep0_{name}'], r[f'n_rep1_{name}'] = int(R0.sum()), int(R1.sum())
            r[f'dA_adaptive_{name}'] = fl(X, R1) - fl(X0, R0)
            r[f'dA_fixed_{name}'] = fl(X, R0) - fl(X0, R0)
            r[f'dA_cov0_{name}'] = fl(X, cov0) - fl(X0, cov0) if cov0.any() else np.nan
            r[f'dA_all_{name}'] = fl(X, nz) - fl(X0, nz)
        rows.append(r)
c = pd.DataFrame(rows)
s = c.groupby(['seed', 'arm']).mean(numeric_only=True).reset_index()
P = lambda a: s[s.arm == a].set_index('seed').sort_index()


def boot(x, nb=10000):
    g = np.random.default_rng(0); b = x[g.integers(0, len(x), (nb, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


out = {}
for name in ['enc', 'dec']:
    for d in ['adaptive', 'fixed', 'cov0', 'all']:
        k = f'dA_{d}_{name}'; v = (P('adam')[k] - P('tanrm_n')[k]).values
        out[f'adam_minus_rm_{d}_{name}'] = dict(mean=float(v.mean()), ci95=boot(v), n_pos=int((v > 0).sum()),
                                                adam=float(P('adam')[k].mean()), rm=float(P('tanrm_n')[k].mean()))
for a in sorted(s.arm.unique()):
    q = P(a)
    out[f'counts_{a}'] = {k: float(q[k].mean()) for k in ['ncov0', 'ncov1', 'cov_lost', 'cov_gained', 'n_rep0_enc', 'n_rep1_enc', 'n_rep0_dec', 'n_rep1_dec']}
c.to_csv('results/untied_rm_final_analysis/denominators_copies.csv', index=False)
json.dump(out, open('results/untied_rm_final_analysis/denominators.json', 'w'), indent=1)
for k, v in out.items():
    print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
