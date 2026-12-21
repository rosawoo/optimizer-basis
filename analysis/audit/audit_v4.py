"""Audit for the third revision (plans/PROTOCOL_v4.md, Section "Audit").
Outputs results/audit_v4/audit.json and results/audit_v4/per_copy_intervention.csv.

1. Run inventory of the eta-T sweep (results/audit/confirm_runs.csv): 720 rows = 648-run grid
   (6 configs x 3 eta x 3 T x 12 seeds, Adam, B=512) + 72 control runs; uniqueness of run keys.
2. Plug-in bias of the logged normalised alignment (64-rotation null estimate) against the exact f(m),
   on the 648-run grid and on all 720 runs.
3. Correlation of normalised localisation with normalised unsigned neuron selectivity on the 648-run grid
   (pooled and within configuration) and on all 720 runs.
4. Antipodal pairs: number of edges (pairs with cos < -0.9) vs a maximum matching, for every run.
5. Per-copy (not within-seed mean) results of the Section 4 checkpoint intervention, and the Procrustes
   endpoint decomposition per copy.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import pandas as pd
from analysis.audit.geometry import rep_norm

OUT = 'results/audit_v4'


def max_matching(edges, nv):
    """Maximum cardinality matching of a small general graph (exact, by augmenting search over subsets
    of edges; the graphs here have <= 40 vertices and are nearly perfect matchings already)."""
    adj = {v: set() for v in range(nv)}
    for i, j in edges:
        adj[i].add(j); adj[j].add(i)
    if all(len(a) <= 1 for a in adj.values()):
        return len(edges)
    # exact for small components: brute force per connected component
    seen, total = set(), 0
    for v in range(nv):
        if v in seen or not adj[v]:
            continue
        comp, stack = set(), [v]
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u); stack.extend(adj[u] - comp)
        seen |= comp
        E = [(i, j) for i, j in edges if i in comp]
        best = 0

        def rec(k, used, cnt):
            nonlocal best
            best = max(best, cnt)
            if k == len(E) or cnt + (len(E) - k) <= best:
                return
            i, j = E[k]
            if i not in used and j not in used:
                rec(k + 1, used | {i, j}, cnt + 1)
            rec(k + 1, used, cnt)
        rec(0, frozenset(), 0)
        total += best
    return total


def antipodal_edges(W):
    rep = rep_norm(W)
    idx = np.where(rep)[0]
    Wr = W[:, idx]
    nr = np.linalg.norm(Wr, axis=0)
    C = (Wr.T @ Wr) / np.outer(nr, nr)
    iu = np.triu_indices(len(idx), 1)
    sel = C[iu] < -0.9
    return [(int(a), int(b)) for a, b in zip(iu[0][sel], iu[1][sel])], len(idx)


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {}
    d = pd.read_csv('results/audit/confirm_runs.csv')
    key = ['cid', 'arm', 'B', 'lr', 'T', 'seed']
    grid = d[(d.arm == 'adam') & (d.B == 512)]
    cells = grid.groupby(['cid', 'lr', 'T']).size()
    out['inventory'] = dict(
        rows=len(d), duplicates=int(d.duplicated(key).sum()), grid_runs=len(grid), grid_cells=len(cells),
        runs_per_cell=sorted(set(cells.tolist())), grid_seeds=sorted(grid.seed.unique().tolist()),
        controls={f'{a}|B{b}': dict(n=len(g), cids=sorted(g.cid.unique().tolist()), lr=sorted(g.lr.unique().tolist()),
                                    T=sorted(g['T'].unique().tolist()), role=role)
                  for (a, b), g in d[~d.index.isin(grid.index)].groupby(['arm', 'B'])
                  for role in [{'adam_rotH': 'rotated-frame Adam (null control, frame-tracking gate)',
                                'sgdm': 'SGD-m null control (gate G1)',
                                'adam': 'fresh-batch arm of the fixed-vs-fresh batch comparison (P4)',
                                'adam_fixed': 'fixed-batch arm of the fixed-vs-fresh batch comparison (P4)'}[a]]})
    for name, x in [('grid648', grid), ('all720', d)]:
        diff = x.At_logged - x.At
        out[f'plugin_bias_{name}'] = dict(mean=float(diff.mean()), se=float(diff.std(ddof=1) / np.sqrt(len(x))),
                                          sd=float(diff.std(ddof=1)), n=len(x))
        out[f'corr_At_Ns_{name}'] = float(np.corrcoef(x.At, x.Ns)[0, 1])
    out['corr_At_Ns_within_config_grid648'] = {c: float(np.corrcoef(g.At, g.Ns)[0, 1]) for c, g in grid.groupby('cid')}
    out['corr_note'] = ('The earlier text quoted 0.995 over 720 runs and a plug-in bias of -0.00014 (SE 0.00011). '
                        'The 720-run figure included 72 control runs; the bias figure is not reproducible from any '
                        'saved analysis and is replaced by the values here.')
    # antipodal edges vs matching
    rows = []
    for p in sorted(glob.glob('results/confirm/C*__W.npz')):
        Z = np.load(p)
        for k in range(len(Z['W'])):
            W = Z['W'][k].astype(np.float64)
            if not np.isfinite(W).all():
                continue
            E, nv = antipodal_edges(W)
            rows.append(dict(job=os.path.basename(p), k=k, edges=len(E), matching=max_matching(E, nv)))
    a = pd.DataFrame(rows)
    out['antipodal'] = dict(runs=len(a), runs_edges_ne_matching=int((a.edges != a.matching).sum()),
                            max_edges=int(a.edges.max()), max_matching=int(a.matching.max()),
                            definition='pairs of represented columns with cosine < -0.9; reported number = edges; '
                                       'it equals the maximum matching in every run listed under runs_edges_ne_matching=0')
    # per-copy intervention
    g = pd.read_csv('results/intervene_final/geometry.csv')
    T = g.t.max()
    piv = g.pivot_table(index=['cid', 'eta_c', 'seed', 'arm'], columns='t', values='At')
    pc = []
    for (c, e, s), x in piv.groupby(level=[0, 1, 2]):
        sg = x.loc[(c, e, s, 'sgd_H1'), T] - x.loc[(c, e, s, 'sgd_H1'), 0]
        for k in range(1, 5):
            r = x.loc[(c, e, s, f'reset_H{k}')]
            pc.append(dict(cid=c, eta_c=e, seed=s, copy=k, A0=r[0], AT=r[T], rise=r[T] - r[0], rise_minus_sgd=r[T] - r[0] - sg))
    pc = pd.DataFrame(pc)
    dec = pd.read_csv('results/review/procrustes_decomp.csv')
    dec = dec[(dec.t == dec.t.max()) & dec.arm.str.startswith('reset_H')].copy()
    dec['copy'] = dec.arm.str[-1].astype(int)
    pc = pc.merge(dec[['cid', 'eta_c', 'seed', 'copy', 'rot_part', 'remainder', 'resid_rel']], on=['cid', 'eta_c', 'seed', 'copy'])
    pc['rot_share_copy'] = pc.rot_part / pc.rise
    pc.to_csv(f'{OUT}/per_copy_intervention.csv', index=False)
    out['per_copy'] = {}
    for (c, e), x in pc.groupby(['cid', 'eta_c']):
        out['per_copy'][f'{c}|{e}'] = dict(
            copies=len(x), copies_rise_pos=int((x.rise > 0).sum()), copies_rise_minus_sgd_pos=int((x.rise_minus_sgd > 0).sum()),
            seeds_mean_rise_minus_sgd_pos=int((x.groupby('seed').rise_minus_sgd.mean() > 0).sum()),
            rot_share_ratio_of_means=float(x.rot_part.mean() / x.rise.mean()),
            rot_share_median_of_copy_ratios=float(x.rot_share_copy.median()),
            rot_share_copy_range=[float(x.rot_share_copy.min()), float(x.rot_share_copy.max())],
            copies_rot_share_ge_0p9=int((x.rot_share_copy >= 0.9).sum()))
    out['definitions'] = dict(
        rise='per seed: mean over the 4 Haar copies of [A(T)-A(0)] minus the SGD-m Haar copy\'s change; unit = seed',
        closure='per seed: 1 - (A_I(T)-mean_k A_Hk(T)) / (A_I(0)-mean_k A_Hk(0)), then averaged over seeds (mean of ratios); '
                'A_I = unrotated copy with state RESET (reset_I), not the retained-state continuation control',
        rot_share='ratio of means over seeds of within-seed copy means: mean_s rot_s / mean_s total_s',
        relative_norms='prediction: ||yhat_t - yhat_0||_F / ||yhat_0||_F over the 32,768-sample common test set; '
                       'Gram: ||G_t-G_0||_F/||G_0||_F; Procrustes residual: min_Q ||W_t - Q W_0||_F / ||W_0||_F; '
                       'reference = the same slot at continuation step 0',
        bootstrap_unit='checkpoint seed (16), 10,000 resamples, percentile intervals',
        At_null='geometry.csv uses a 256-rotation Monte Carlo null; the v4 analysis uses the exact f(m)')
    json.dump(out, open(f'{OUT}/audit.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'definitions'}, indent=1))


if __name__ == '__main__':
    main()
