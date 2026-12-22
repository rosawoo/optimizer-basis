"""Primary outcomes of plans/PROTOCOL_v7.md.
P1: at the 6k fork, dA(adam) - dA(rm) from fork to 18k (lineage = unit).
P2: at 18k of the uninterrupted run, K90(aligned replay from step 0) - K90(adam) (needs results/v7_readout).
One-sided paired t-test, Holm over C2, C6, C1; supported if Holm p < 0.05 and 95% bootstrap lower bound > SESOI.
Usage: python analysis/primary_v7.py"""
import json, os
import numpy as np, pandas as pd
from scipy import stats

SES1 = {'C2': 0.05, 'C6': 0.05, 'C1': 0.01}


def boot(x, nb=10000):
    g = np.random.default_rng(0); b = x[g.integers(0, len(x), (nb, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def holm(ps):
    keys = sorted(ps, key=ps.get); out = {}; run = 0
    for j, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - j) * ps[k])); out[k] = run
    return out


def test(vals, ses):
    res, ps = {}, {}
    for c, x in vals.items():
        t, p = stats.ttest_1samp(x, 0); p = p / 2 if t > 0 else 1 - p / 2
        k = int((x > 0).sum()); n = len(x)
        res[c] = dict(n=n, mean=float(x.mean()), sd=float(x.std(ddof=1)), ci95=boot(x), n_pos=k,
                      sign_p=float(stats.binomtest(k, n, 0.5, alternative='greater').pvalue), t_p=float(p), sesoi=ses[c],
                      values=[float(v) for v in x])
        ps[c] = p
    h = holm(ps)
    for c in res:
        res[c]['holm_p'] = h[c]
        res[c]['verdict'] = 'supported' if h[c] < 0.05 and res[c]['ci95'][0] > res[c]['sesoi'] else 'not supported'
    return res


L = pd.read_csv('results/v7_final/lineages.csv')
q = L[(L.kind == 'Dfork') & (L.tf == 6000) & (L.horizon == 'end')]
P = lambda c, a: q[(q.cid == c) & (q.arm == a)].set_index('seed').sort_index()
v1 = {c: (P(c, 'adam')['dA'] - P(c, 'rm')['dA']).values for c in ['C2', 'C6', 'C1']}
out = {'P1': test(v1, SES1)}
rd = 'results/v7_readout/lineages.csv'
if os.path.exists(rd):
    R = pd.read_csv(rd)
    r = R[R.kind == 'Dbase']
    Q = lambda c, m: r[(r.cid == c) & (r.model == m)].set_index('seed').sort_index()
    v2 = {c: (Q(c, 'replay')['k90'] - Q(c, 'adam')['k90']).values for c in ['C2', 'C6', 'C1']}
    out['P2'] = test(v2, {'C2': 1.0, 'C6': 1.0, 'C1': 1.0})
    out['P2_source'] = rd
json.dump(out, open('results/v7_final/primary.json', 'w'), indent=1)
for P in [k for k in ('P1', 'P2') if k in out]:
  for c, r in out[P].items():
    print(P, c, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != 'values'})
