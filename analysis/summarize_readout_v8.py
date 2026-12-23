"""Summaries of results/v8_readout/rows.json (lineage = unit; paired bootstrap over lineages)."""
import json
import numpy as np
import pandas as pd

d = pd.DataFrame(json.load(open('results/v8_readout/rows.json')))
rng = np.random.default_rng(3)


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


out = {}
cols = ['R1', 'K50', 'K90', 'K90w', 'K90r', 'massK90', 'dir', 'oracle', 'sub1', 'rsub1', 'sub4', 'rsub4', 'nonmono',
        'neg', 'R1_pact', 'R1_pnot', 'abl_eff', 'abl_succ', 'abl_coll', 'abl_coll_given_succ', 'abl_joint']
for (cid, bg), g in d.groupby(['cid', 'bg']):
    key = f'{cid}_{bg}'
    out[key] = {m: {c: round(float(gg[c].mean()), 3) for c in cols if c in gg and gg[c].notna().any()}
                for m, gg in g.groupby('model')}
    p = g.pivot(index='seed', columns='model', values='K90')
    out[key]['K90_replay_minus_adam'] = ci(p['replay'] - p['adam'])
    out[key]['K90_haar_minus_adam'] = ci(p['haar'] - p['adam'])
    out[key]['K90_perm_minus_adam_maxabs'] = float((p['perm'] - p['adam']).abs().max()) if 'perm' in p else None
    a = g[g.model == 'adam']
    out[key]['adam_K90_minus_massK90'] = ci(a['K90'] - a['massK90'])
    out[key]['n_lineages'] = int(a.seed.nunique())
json.dump(out, open('results/v8_readout/summary.json', 'w'), indent=1)
for k, v in out.items():
    print(k, 'n', v['n_lineages'], 'K90 adam/replay/haar/removed', [v[m]['K90'] for m in ['adam', 'replay', 'haar', 'removed']],
          'diff', v['K90_replay_minus_adam'], 'R1', [v[m]['R1'] for m in ['adam', 'replay']],
          'mass-res', v['adam_K90_minus_massK90'], 'perm|max|', v['K90_perm_minus_adam_maxabs'])
for cid in ['C1', 'C2', 'C6']:
    v = out[f'{cid}_natural']
    for m in ['adam', 'replay', 'haar', 'removed']:
        print(cid, m, {c: v[m].get(c) for c in ['R1_pact', 'R1_pnot', 'abl_eff', 'abl_succ', 'abl_coll', 'abl_coll_given_succ', 'abl_joint', 'oracle', 'sub1', 'rsub1', 'nonmono']})
