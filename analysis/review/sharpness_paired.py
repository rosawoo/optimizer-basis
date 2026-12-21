"""Paired post-warmup contrast for the adaptive-sharpness proxy (exploratory).

Reads results/sharpness/traj.csv (written by sharpness_proxy.py) and writes results/sharpness/paired.txt:
relative change of Phi = sum sqrt(diag H) from t=200 to t=1200, Adam minus scalar-second-moment Adam,
paired by (seed, start), 95% seed-cluster bootstrap (10,000 resamples, rng 0).
"""
import numpy as np
import pandas as pd

tr = pd.read_csv('results/sharpness/traj.csv')
a = tr[tr.t == 200].set_index(['cid', 'seed', 'arm', 'start']).phi
b = tr[tr.t == 1200].set_index(['cid', 'seed', 'arm', 'start']).phi
rel = ((b - a) / a).rename('rel').reset_index()
lines = ['Post-warmup (t=200..1200) relative change in Phi = sum sqrt(diag H); paired by (seed,start); seed-cluster bootstrap']
rng = np.random.default_rng(0)
for cid in ['C1', 'C2']:
    r = rel[rel.cid == cid].pivot_table(index=['seed', 'start'], columns='arm', values='rel').dropna()
    d = (r['adam'] - r['scalv']).reset_index()
    seeds = d.seed.unique()
    boot = []
    for _ in range(10000):
        pick = rng.choice(seeds, len(seeds))
        boot.append(np.concatenate([d[d.seed == s_][0].values for s_ in pick]).mean())
    ci = np.percentile(boot, [2.5, 97.5])
    lines.append(f"{cid} adam {r['adam'].mean():.4f} scalv {r['scalv'].mean():.4f} adam-scalv {d[0].mean():.4f} "
                 f"{np.round(ci, 4)} n {len(d)} frac<0 {(d[0] < 0).mean():.2f}")
open('results/sharpness/paired.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
