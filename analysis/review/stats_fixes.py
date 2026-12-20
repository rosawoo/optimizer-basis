"""Statistical clarifications requested by the external review (post hoc; no new runs).
Writes results/review/stats_fixes.json.
1. Study I and N primaries: one-sided paired t (as reported), exact paired sign-flip, exact Wilcoxon.
   The unit is the seed; Study I copies are averaged within seed before testing.
2. Study 2 P1 contrast with a seed-paired bootstrap: seeds 3000-3011 are shared by every cell (the same
   initialization seed), so seed identities are resampled jointly across all cells and configurations.
3. Which runs enter the localization/selectivity correlation: pooled (all finite runs), Adam grid
   only, and within each configuration.
4. Antipodal-pair geometry in C2 and C6 high cells: how orthogonal the pair directions are.
"""
import itertools, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from analysis.audit.geometry import rep_norm

rng = np.random.default_rng(2027)
out = {}


def signflip_exact(x):
    x = np.asarray(x, float)
    n = len(x)
    S = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    return float(((S * x).mean(1) >= x.mean() - 1e-15).mean())


def tests(x):
    x = np.asarray(x, float)
    return dict(n=len(x), mean=float(x.mean()), n_positive=int((x > 0).sum()),
                t_one_sided=float(stats.ttest_1samp(x, 0, alternative='greater').pvalue),
                signflip_exact_one_sided=signflip_exact(x),
                wilcoxon_exact_one_sided=float(stats.wilcoxon(x, alternative='greater', method='exact').pvalue),
                min_attainable_signflip=2.0 ** -len(x))


# 1. Study I and N primaries
g = pd.read_csv('results/intervene_final/geometry.csv')
T = g.t.max()
for c in ['C1', 'C2']:
    h = g[(g.cid == c) & (g.eta_c == 0.016)]
    a = h.pivot_table(index=['seed', 'arm'], columns='t', values='At')
    r = []
    for s in sorted(h.seed.unique()):
        H = [f'reset_H{k}' for k in range(1, 5)]
        r.append(np.mean([a.loc[(s, x), T] - a.loc[(s, x), 0] for x in H]) - (a.loc[(s, 'sgd_H1'), T] - a.loc[(s, 'sgd_H1'), 0]))
    out[f'I_{c}'] = tests(r)
n = pd.read_csv('results/noise_final/runs.csv')
for c in ['C1', 'C2']:
    p = n[(n.cid == c) & (n.lr == 0.064)].pivot_table(index='seed', columns='arm', values='At')
    out[f'N_{c}'] = tests(p['lam1'] - p['lam0'])

# 2. seed-paired bootstrap for the P1 contrast
d = pd.read_csv('results/audit/confirm_runs.csv')
grid = d[(d.arm == 'adam') & (d.B == 512)]
seeds = np.array(sorted(grid.seed.unique()))
cfgs = sorted(grid.cid.unique())
lo = grid[(grid.lr == 0.004) & (grid['T'] == 1500)]
hi = grid[(grid.lr == 0.064) & (grid['T'] == 24000)]


def contrast(sel_seeds, retained):
    v = []
    for c in cfgs:
        L = lo[(lo.cid == c) & lo.seed.isin(sel_seeds)]
        H = hi[(hi.cid == c) & hi.seed.isin(sel_seeds)]
        if retained:
            L, H = L[~L.excluded], H[~H.excluded]
        # weight duplicates of a resampled seed
        wl = np.array([np.sum(sel_seeds == s) for s in L.seed])
        wh = np.array([np.sum(sel_seeds == s) for s in H.seed])
        if wl.sum() == 0 or wh.sum() == 0:
            return np.nan
        v.append(np.average(H.At, weights=wh) - np.average(L.At, weights=wl))
    return float(np.mean(v))


for retained in (True, False):
    pt = contrast(seeds, retained)
    bs = np.array([contrast(rng.choice(seeds, len(seeds)), retained) for _ in range(5000)])
    bs = bs[np.isfinite(bs)]
    out[f'P1_contrast_seed_paired_{"retained" if retained else "all"}'] = dict(
        point=pt, ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], n_boot=int(len(bs)))

# 3. correlation of normalized localization and normalized selectivity
f = d[np.isfinite(d.At) & np.isfinite(d.Ns)]
out['corr_At_Ns'] = dict(
    pooled_all=dict(n=int(len(f)), pearson=float(np.corrcoef(f.At, f.Ns)[0, 1]),
                    spearman=float(stats.spearmanr(f.At, f.Ns)[0]),
                    runs='all 720 Study 2 L-TMS runs with finite weights: 648 Adam grid (B=512), 12 Adam B=2048 fresh, '
                         '12 Adam B=2048 fixed batch, 36 rotated-frame Adam, 12 SGD-m'),
    adam_grid=dict(n=int(len(grid)), pearson=float(np.corrcoef(grid.At, grid.Ns)[0, 1])),
    within_config={c: dict(n=int(len(x)), pearson=float(np.corrcoef(x.At, x.Ns)[0, 1]),
                           spearman=float(stats.spearmanr(x.At, x.Ns)[0]))
                   for c, x in grid.groupby('cid')})

# 4. pair-direction orthogonality (C2, C6 high cell)
import glob
res = {}
for c in ['C2', 'C6']:
    Z = np.load(f'results/confirm/{c}__adam__T24000__W.npz')
    offs, maxs, nps = [], [], []
    for k in range(len(Z['lr'])):
        if abs(Z['lr'][k] - 0.064) > 1e-9:
            continue
        W = Z['W'][k].astype(float)
        rep = rep_norm(W)
        Wr = W[:, rep]
        nr = np.linalg.norm(Wr, axis=0)
        C = (Wr.T @ Wr) / np.outer(nr, nr)
        used, dirs = set(), []
        for i, j in zip(*np.where(np.triu(C < -0.9, 1))):
            if i in used or j in used:
                continue
            used |= {i, j}
            v = Wr[:, i] / nr[i] - Wr[:, j] / nr[j]
            dirs.append(v / np.linalg.norm(v))
        if len(dirs) < 2:
            continue
        D = np.array(dirs)
        G = np.abs(D @ D.T)[np.triu_indices(len(dirs), 1)]
        offs.append(G.mean()); maxs.append(G.max()); nps.append(len(dirs))
    res[c] = dict(runs=len(offs), pairs_mean=float(np.mean(nps)), mean_abs_cos_between_pair_directions=float(np.mean(offs)),
                  max_abs_cos_median_over_runs=float(np.median(maxs)), max_abs_cos_max_over_runs=float(np.max(maxs)))
out['pair_orthogonality_high_cell'] = res
os.makedirs('results/review', exist_ok=True)
json.dump(out, open('results/review/stats_fixes.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
