"""Scores for protocol v8 Part F (direction forecasts). Usage: python analysis/analyze_forecast.py {v7|v8}"""
import sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PRED = ['state', 'expect', 'sign', 'prev']
NEAR0 = 1e-7


def score(g, target, rng, nb=2000):
    nz = g[g[target].abs() >= NEAR0]
    out = dict(n=int(len(g)), n_near0=int(len(g) - len(nz)), pos_frac=float((nz[target] > 0).mean()))
    out['majority'] = float(max(out['pos_frac'], 1 - out['pos_frac']))
    seeds = nz.seed.unique()
    idx = [np.where(nz.seed.values == x)[0] for x in seeds]
    T = np.sign(nz[target].values)
    draws = [np.concatenate([idx[j] for j in rng.integers(0, len(seeds), len(seeds))]) for _ in range(nb)]
    for p in PRED + ['geom']:
        P = np.sign(nz[p].values) if p != 'geom' else np.ones(len(nz))
        hit = (P == T)
        acc = float(hit.mean())
        rho = float(spearmanr(nz[p], nz[target])[0])
        bs = []
        for d in draws:
            pf = (T[d] > 0).mean()
            bs.append(hit[d].mean() - max(pf, 1 - pf))
        out[p] = dict(acc=acc, gain=acc - out['majority'], gain_ci=[float(np.percentile(bs, 2.5)),
                                                                     float(np.percentile(bs, 97.5))], rho=rho)
    return out


if __name__ == '__main__':
    ph = sys.argv[1]
    d = pd.read_csv(f'results/forecast_{ph}/rows.csv')
    rng = np.random.default_rng(5)
    res = {}
    for (cid, o, h), g in d.groupby(['cid', 'origin', 'h']):
        for tgt in ['R', 'total']:
            res[f'{cid}_o{o}_h{h}_{tgt}'] = score(g, tgt, rng, nb=2000)
    json.dump(res, open(f'results/forecast_{ph}/scores.json', 'w'), indent=1)
    for k, v in res.items():
        if ('_h250_' in k or '_h10_' in k) and k.endswith('_R'):
            print(k, 'n0', v['n_near0'], 'pos', round(v['pos_frac'], 2),
                  {p: (round(v[p]['acc'], 2), round(v[p]['rho'], 2)) for p in PRED})
