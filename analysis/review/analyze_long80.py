"""Width-80 long schedules (exploratory, protocol v4 Part E): Adam's A~, the best alignment found over
rotations (lower bound on the ceiling, 32 starts) and the certificate (upper bound) per snapshot and seed.
Writes results/long80/summary.csv and summary.json. Also folds in the 24k run of the ratio sweep."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import pandas as pd
from analysis.audit.geometry import f_exact, at_exact
from analysis.review.flmax import fl_max
from analysis.review.fl_upper import fl_upper, norm_A

rows = []
for f in sorted(glob.glob('results/long80/n160m80__T*__s*.npz')):
    z = np.load(f)
    T = int(z['T'])
    for k, t in enumerate(z['t']):
        for j, s in enumerate(z['seed']):
            W = z['W'][k, j].astype(np.float64)
            r = dict(T=T, t=int(t), frac=float(t) / T, seed=int(s), A=at_exact(W))
            if t == z['t'][-1] or abs(t / T - 0.5) < 1e-9:
                lo, _ = fl_max(W, restarts=31, seed=int(s))
                r['ceil_lo'] = norm_A(lo, 80)
                r['ceil_hi'] = norm_A(fl_upper(W)[0], 80)
            rows.append(r)
d = pd.DataFrame(rows)
d.to_csv('results/long80/summary.csv', index=False)
out = {}
for (T, t), g in d.groupby(['T', 't']):
    v = g.A.values
    bs = np.random.default_rng(0).choice(v, (10000, len(v))).mean(1)
    out[f'T{T}_t{t}'] = dict(A=float(v.mean()), lo95=float(np.quantile(bs, .025)), hi95=float(np.quantile(bs, .975)),
                              n=len(v), ceil_lo=float(g.ceil_lo.mean()) if 'ceil_lo' in g and g.ceil_lo.notna().any() else None,
                              ceil_hi=float(g.ceil_hi.mean()) if 'ceil_hi' in g and g.ceil_hi.notna().any() else None)
json.dump(out, open('results/long80/summary.json', 'w'), indent=1)
for k, v in out.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
