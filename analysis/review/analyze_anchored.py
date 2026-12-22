"""Analysis fixed by plans/PROTOCOL_v6c.md. Usage: python analysis/review/analyze_anchored.py [dir] [out]
Unit: checkpoint (mean over its 4 starts). Primary: c = cos(T_A1 - T_A2, u_A1 - u_A2) > 0, one-sided t, Holm over C2/C6,
supported if Holm p < .05 and the 95% bootstrap lower bound > 0.10. Secondaries reported without decisions."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else 'results/anchored_final'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/anchored_final_analysis'
os.makedirs(OUT, exist_ok=True)
rows = []
for f in sorted(glob.glob(f'{D}/*.json')):
    for r in json.load(open(f))['rows']:
        nm = r['names']; i = {k: j for j, k in enumerate(nm)}
        rows.append(dict(cid=r['cid'], seed=r['seed'], copy=r['copy'], t0=r['t0'], kappa=r['kappa'],
                         c=r['cos_dT_delta'], c_rand=r['cos_TrmT0_urmu0'], c_log=r['cos_dT_delta_qlog'],
                         c_q025=r['cos_dT_delta_q0.25'], c_q2=r['cos_dT_delta_q2.0'], c_scal=r['cos_dT_scal_delta'],
                         n_dT=r['n_dT'], n_dT_scal=r['n_dT_scal'], sep_cos=r['sep_cos'], first=r['first_update_maxdiff'],
                         pred_A1=r['pred_vs_none'][i['A1']], pred_A2=r['pred_vs_none'][i['A2']],
                         pred_Ar=r['pred_vs_none'][i['Ar']], loss_none=r['loss'][i['none']],
                         loss_A1=r['loss'][i['A1']], loss_A2=r['loss'][i['A2']],
                         gram_none=r['gram_drift'][i['none']], gram_A1=r['gram_drift'][i['A1']],
                         step_none=r['step_len'][i['none']], step_A1=r['step_len'][i['A1']],
                         aniso_none=r['var_aniso'][i['none']], aniso_A1=r['var_aniso'][i['A1']]))
df = pd.DataFrame(rows)
df.to_csv(f'{OUT}/starts.csv', index=False)
ck = df.groupby(['cid', 'seed']).mean(numeric_only=True).reset_index()
ck.to_csv(f'{OUT}/checkpoints.csv', index=False)


def boot(x, nb=20000, seed=0):
    g = np.random.default_rng(seed)
    b = x[g.integers(0, len(x), (nb, len(x)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


res = {}
for c in ['C2', 'C6']:
    x = ck[ck.cid == c]['c'].values
    if len(x) < 2:
        continue
    t, p2 = stats.ttest_1samp(x, 0)
    p = p2 / 2 if t > 0 else 1 - p2 / 2
    lo, hi = boot(x)
    sec = {k: dict(mean=float(ck[ck.cid == c][k].mean()), ci=boot(ck[ck.cid == c][k].values))
           for k in ['c_rand', 'c_log', 'c_q025', 'c_q2', 'c_scal', 'n_dT', 'n_dT_scal', 'sep_cos', 'pred_A1',
                     'pred_A2', 'pred_Ar', 'loss_none', 'loss_A1', 'loss_A2', 'gram_none', 'gram_A1', 'step_none',
                     'step_A1', 'aniso_none', 'aniso_A1']}
    res[c] = dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)), ci95=[lo, hi], halfwidth=(hi - lo) / 2,
                  p_one_sided=float(p), n_positive=int((x > 0).sum()), n_above_sesoi=int((x > 0.10).sum()),
                  first_update_maxdiff=float(df[df.cid == c]['first'].abs().max()), secondary=sec)
ps = sorted([(res[c]['p_one_sided'], c) for c in res])
k = len(ps); run = 0
for j, (p, c) in enumerate(ps):
    run = max(run, min(1.0, (k - j) * p)); res[c]['p_holm'] = run
for c in res:
    r = res[c]
    r['verdict'] = ('supported' if r['p_holm'] < 0.05 and r['ci95'][0] > 0.10 else
                    'detectable, below 0.10' if r['p_holm'] < 0.05 else 'not supported')
    r['precision_met'] = r['halfwidth'] <= 0.05
json.dump(res, open(f'{OUT}/primary.json', 'w'), indent=1)
for c in res:
    r = res[c]; s = r['secondary']
    print(c, f"n={r['n']} c={r['mean']:.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] holm={r['p_holm']:.2g} {r['verdict']}"
             f" pos={r['n_positive']}/{r['n']} sep={s['sep_cos']['mean']:.3f} rand={s['c_rand']['mean']:.3f}"
             f" q2={s['c_q2']['mean']:.3f} scal={s['c_scal']['mean']:.3f} |dT|={s['n_dT']['mean']:.3f}/"
             f"{s['n_dT_scal']['mean']:.4f} pred A1={s['pred_A1']['mean']:.3f}")
