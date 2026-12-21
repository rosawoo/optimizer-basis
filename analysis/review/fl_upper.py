"""Upper certificate for the geometry ceiling FL_max(W) = max_{Q in O(m)} FL(QW).

Let u_1..u_r be the normalised represented columns (the represented set is rotation-invariant) and
mu = max_{i != k} |u_i . u_k|. For any Q, assign column i to its maximising axis j(i) and group the
columns by axis. For a group G of size k,
    sum_{i in G} (e_j . Q u_i)^2 = e_j^T Q (sum_{i in G} u_i u_i^T) Q^T e_j <= lambda_max(U_G^T U_G)
                                   <= max row sum of |U_G^T U_G| <= 1 + (k - 1) mu.
At most g <= min(m, r) groups are nonempty, so
    r FL(QW) <= sum_groups [1 + (k_G - 1) mu] = g (1 - mu) + r mu,
    FL_max(W) <= mu + (1 - mu) min(m, r) / r.                                   (*)
Normalised: A_upper = (UB - f(m)) / (1 - f(m)). With antipodal or duplicate columns mu = 1 and (*) is
trivially 1. The 32-start ascent (analysis/review/flmax.py) gives a LOWER bound A_lower. For A > 0 the
fraction of the attainable alignment reached, A / A_max, lies in [A / A_upper, A / A_lower].

Usage: python analysis/review/fl_upper.py   -> results/review/fl_bounds.csv, fl_bounds_summary.json
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import pandas as pd
from analysis.audit.geometry import f_exact


def fl_upper(W):
    nr = np.linalg.norm(W, axis=0)
    rep = nr > 0.5 * nr.max()
    U = W[:, rep] / nr[rep]
    r, m = U.shape[1], W.shape[0]
    if r == 1:
        return 1.0, 0.0, r
    C = np.abs(U.T @ U)
    np.fill_diagonal(C, 0)
    mu = float(min(C.max(), 1.0))
    return mu + (1 - mu) * min(m, r) / r, mu, r


def norm_A(x, m):
    f = f_exact(m)
    return (x - f) / (1 - f)


def main():
    rows = []
    s2 = pd.read_csv('results/review/flmax_study2.csv')
    for p in sorted(glob.glob('results/confirm/C*__adam__T*__W.npz')):
        cid, T = os.path.basename(p).split('__')[0], int(os.path.basename(p).split('__')[2][1:])
        Z = np.load(p)
        for k in range(len(Z['W'])):
            W = Z['W'][k].astype(np.float64)
            if not np.isfinite(W).all():
                continue
            ub, mu, r = fl_upper(W)
            lo = s2[(s2.cid == cid) & (s2.arm == 'adam') & (s2['T'] == T) & (s2.B == 512) & (np.isclose(s2.lr, Z['lr'][k])) & (s2.seed == Z['seed'][k])]
            rows.append(dict(source='eta_T_sweep', cid=cid, n=W.shape[1], m=W.shape[0], lr=float(Z['lr'][k]), T=T,
                             seed=int(Z['seed'][k]), mu=mu, r=r, A_upper=norm_A(ub, W.shape[0]),
                             A_lower=float(lo.At_max.iloc[0]) if len(lo) else np.nan,
                             At=float(lo.At.iloc[0]) if len(lo) else np.nan))
    wd = pd.read_csv('results/review/flmax_width.csv')
    for p in sorted(glob.glob('results/width/*__W.npz')):
        b = os.path.basename(p)
        n, m = [int(x) for x in b.split('__')[0][1:].split('m')]
        lr, T = float(b.split('__')[1][2:]), int(b.split('__')[2][1:])
        Z = np.load(p)
        for k in range(len(Z['W'])):
            W = Z['W'][k].astype(np.float64)
            ub, mu, r = fl_upper(W)
            lo = wd[(wd.n == n) & (wd.m == m) & np.isclose(wd.lr, lr) & (wd['T'] == T) & (wd.seed == Z['seed'][k])]
            rows.append(dict(source='width', cid=f'n{n}m{m}', n=n, m=m, lr=lr, T=T, seed=int(Z['seed'][k]), mu=mu, r=r,
                             A_upper=norm_A(ub, m), A_lower=float(lo.At_max.iloc[0]) if len(lo) else np.nan,
                             At=float(lo.At.iloc[0]) if len(lo) else np.nan))
    rd = pd.read_csv('results/ratio/runs.csv')
    for p in sorted(glob.glob('results/ratio/*.npz')):
        Z = np.load(p)
        n, m = int(Z['n']), int(Z['m'])
        for i, t in enumerate(Z['t']):
            for k in range(Z['W'].shape[1]):
                W = Z['W'][i, k].astype(np.float64)
                ub, mu, r = fl_upper(W)
                lo = rd[(rd.n == n) & (rd.m == m) & (rd.t == t) & (rd.seed == Z['seed'][k])]
                rows.append(dict(source='ratio', cid=f'n{n}m{m}', n=n, m=m, lr=float(Z['lr'][k]), T=int(t), seed=int(Z['seed'][k]),
                                 mu=mu, r=r, A_upper=norm_A(ub, m),
                                 A_lower=float(lo.At_max.iloc[0]) if len(lo) and np.isfinite(lo.At_max.iloc[0]) else np.nan,
                                 At=float(lo.At.iloc[0]) if len(lo) else np.nan))
    d = pd.DataFrame(rows)
    d['frac_lo'] = np.where(d.At > 0, d.At / d.A_upper, np.nan)   # lower end of the attained fraction
    d['frac_hi'] = np.where(d.At > 0, d.At / d.A_lower, np.nan)   # upper end (A_lower is a lower bound)
    os.makedirs('results/review', exist_ok=True)
    d.to_csv('results/review/fl_bounds.csv', index=False)
    summ = {}
    for (src, c, lr, T), g in d.groupby(['source', 'cid', 'lr', 'T']):
        if src == 'eta_T_sweep' and not (lr == 0.064 and T == 24000):
            continue
        if src == 'ratio' and T != 24000:
            continue
        summ[f'{src}|{c}|{lr}|{T}'] = dict(n=len(g), At=float(g.At.mean()), A_lower=float(g.A_lower.mean()),
                                           A_upper=float(g.A_upper.mean()), A_upper_range=[float(g.A_upper.min()), float(g.A_upper.max())],
                                           mu=float(g.mu.mean()), mu_range=[float(g.mu.min()), float(g.mu.max())],
                                           frac_lo=float(g.frac_lo.mean()), frac_hi=float(g.frac_hi.mean()),
                                           trivial_upper=int((g.A_upper > 0.999).sum()))
    json.dump(summ, open('results/review/fl_bounds_summary.json', 'w'), indent=1)
    for k, v in summ.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
