"""Registered primaries of plans/PROTOCOL_v6b.md from results/untied_rm_final_analysis/seeds.csv.
Usage: python analysis/review/untied_primary.py"""
import json
import numpy as np, pandas as pd
from scipy import stats

s = pd.read_csv('results/untied_rm_final_analysis/seeds.csv')
P = lambda arm: s[s.arm == arm].set_index('seed').sort_index()


def boot(x, nb=10000):
    g = np.random.default_rng(0); b = x[g.integers(0, len(x), (nb, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


enc = (P('adam')['dA_enc'] - P('tanrm_n')['dA_enc']).values
F = (P('tanrm_n')['pair'] - P('adam_alt')['pair']).values
t1, p1 = stats.ttest_1samp(enc, 0); p1 = p1 / 2 if t1 > 0 else 1 - p1 / 2
t2, p2 = stats.ttest_1samp(F, 0); p2 = p2 / 2 if t2 < 0 else 1 - p2 / 2
ps = sorted([(p1, 'enc'), (p2, 'F')]); h = {}; run = 0
for j, (p, k) in enumerate(ps):
    run = max(run, min(1, (2 - j) * p)); h[k] = run
out = dict(encoder=dict(mean=float(enc.mean()), ci95=boot(enc), n_pos=int((enc > 0).sum()), min=float(enc.min()),
                        p_one_sided=float(p1), p_holm=h['enc']),
           functional_F=dict(mean=float(F.mean()), ci95=boot(F), n_neg=int((F < 0).sum()), p_one_sided=float(p2),
                             p_holm=h['F']))
ci = out['encoder']['ci95']; out['encoder']['verdict'] = 'supported' if h['enc'] < 0.05 and ci[0] > 0.05 else 'not supported'
ci = out['functional_F']['ci95']
out['functional_F']['verdict'] = 'supported' if h['F'] < 0.05 and ci[1] < 0 else 'not supported'
dec = (P('adam')['dA_dec'] - P('tanrm_n')['dA_dec']).values
out['decoder_secondary'] = dict(mean=float(dec.mean()), ci95=boot(dec), n_pos=int((dec > 0).sum()))
for arm in ['tanrm_n', 'tanrm', 'tanrev_n', 'adam_alt', 'scalv']:
    out[f'pair_{arm}'] = dict(mean=float(P(arm)['pair'].mean()), ci95=boot(P(arm)['pair'].values))
json.dump(out, open('results/untied_rm_final_analysis/primary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
