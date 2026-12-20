"""Seed-level CIs for the mechanism runs (8 seeds; exploratory). Output: results/mechanism/summary.json"""
import json
import numpy as np
import pandas as pd

s = pd.read_csv('results/mechanism/summary.csv')
rng = np.random.default_rng(3)
ci = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
out = {}
for (c, cell, a), g in s.groupby(['cid', 'cell', 'arm']):
    e = {}
    for k in ['rot', 'geom', 'rot_frac_mean']:
        x = g[k].values
        e[k] = float(x.mean()); e[k + '_ci95'] = ci(x[rng.integers(0, len(x), (10000, len(x)))].mean(1))
    net = (g.AT - g.A0).values
    e['net'] = float(net.mean()); e['net_ci95'] = ci(net[rng.integers(0, len(net), (10000, len(net)))].mean(1))
    e['AT'] = float(g.AT.mean()); e['n'] = int(len(g)); e['n_net_positive'] = int((net > 0).sum())
    out[f'{c}|{cell}|{a}'] = e
json.dump(out, open('results/mechanism/summary.json', 'w'), indent=1)
for k, v in out.items():
    print(k, 'net', round(v['net'], 3), [round(z, 3) for z in v['net_ci95']], 'rot', round(v['rot'], 3), [round(z, 3) for z in v['rot_ci95']],
          'geom', round(v['geom'], 3), 'rotfrac', round(v['rot_frac_mean'], 4), 'pos', v['n_net_positive'])
