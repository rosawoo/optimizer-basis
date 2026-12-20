"""Seed-level summary of the Procrustes decomposition (Haar copies averaged within seed).
Output: results/review/procrustes_summary.json"""
import json
import numpy as np
import pandas as pd

d = pd.read_csv('results/review/procrustes_decomp.csv')
f = d[(d.t == d.t.max()) & d.arm.str.startswith('reset_H')]
rng = np.random.default_rng(11)
out = {}
for (c, e), g in f.groupby(['cid', 'eta_c']):
    s = g.groupby('seed')[['rot_part', 'remainder', 'A0', 'A_T', 'resid_rel']].mean()
    tot = s.rot_part + s.remainder
    idx = rng.integers(0, len(s), (10000, len(s)))
    share = s.rot_part.values[idx].mean(1) / tot.values[idx].mean(1)
    ci = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    out[f'{c}|{e}'] = dict(n=len(s), total=float(tot.mean()), rot=float(s.rot_part.mean()), remainder=float(s.remainder.mean()),
                           remainder_ci95=ci(s.remainder.values[idx].mean(1)), rot_share=float(s.rot_part.mean() / tot.mean()),
                           rot_share_ci95=ci(share), resid_rel=float(s.resid_rel.mean()))
json.dump(out, open('results/review/procrustes_summary.json', 'w'), indent=1)
for k, v in out.items():
    print(k, {kk: (round(vv, 4) if isinstance(vv, float) else ([round(z, 4) for z in vv] if isinstance(vv, list) else vv)) for kk, vv in v.items()})
