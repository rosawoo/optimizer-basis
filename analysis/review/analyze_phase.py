"""Exploratory common-schedule phase diagram and ratio sweep (review response).
phase -> results/phase/runs.csv: Ã (exact null), common-probe loss, coverage, antipodal pairs for every
         seed x eta x schedule x checkpoint.
ratio -> results/ratio/runs.csv: same plus the geometry ceiling (31 restarts) at 24k.
Usage: python analysis/review/analyze_phase.py {phase|ratio}"""
import glob, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from analysis.audit.geometry import at_exact, functional_rep, pair_stats, ltms_loss, sample, f_exact

which = sys.argv[1]
rows = []
probes = {}
for p in sorted(glob.glob(f'results/{which}/*.npz')):
    Z = np.load(p)
    n, m, S, imp = int(Z['n']), int(Z['m']), float(Z['S']), float(Z['imp'])
    key = (n, m, S, imp)
    if key not in probes:
        probes[key] = sample(n, S, 65536, np.random.default_rng(778000 + n + 1000 * m))
    iw = imp ** np.arange(n)
    name = os.path.basename(p)[:-4]
    for i, t in enumerate(Z['t']):
        for k in range(len(Z['seed'])):
            W, b = Z['W'][i, k].astype(float), Z['b'][i, k].astype(float)
            r = dict(file=name, n=n, m=m, S=S, imp=imp, ratio=n / m, cosine=bool(Z['cosine']), lr=float(Z['lr'][k]),
                     seed=int(Z['seed'][k]), t=int(t))
            if not np.isfinite(W).all():
                rows.append(dict(r, finite=False)); continue
            r.update(finite=True, At=at_exact(W), loss=ltms_loss(W, b, probes[key], iw),
                     nfunc=int(functional_rep(W, b).sum()), antipodal_pairs=pair_stats(W)['antipodal_pairs'])
            if which == 'ratio' and t == Z['t'].max():
                from analysis.review.flmax import fl_max
                f0 = f_exact(m)
                v, _ = fl_max(W, restarts=31, seed=int(Z['seed'][k]))
                r['At_max'] = (v - f0) / (1 - f0)
            rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(f'results/{which}/runs.csv', index=False)
if which == 'phase':
    d['cfg'] = np.where(d.m == 10, 'C1', 'C2')
    for (c, cos), g in d.groupby(['cfg', 'cosine']):
        print(c, 'cosine-24k' if cos else 'constant')
        print(g.pivot_table(index='lr', columns='t', values='At').round(3).to_string())
else:
    g = d[d.t == d.t.max()]
    print(g.groupby(['n', 'm'])[['ratio', 'At', 'At_max', 'antipodal_pairs', 'nfunc', 'loss']].mean().round(3).to_string())
    print(d.pivot_table(index=['n', 'm'], columns='t', values='At').round(3).to_string())
