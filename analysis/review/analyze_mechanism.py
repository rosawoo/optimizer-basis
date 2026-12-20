"""Summarize the orbit-tangent mechanism runs (exploratory). Alignment changes are in normalized units
(divided by 1 - f(m)), so rot + geom = A(W_T) - A(W_0) exactly.
Output: results/mechanism/summary.csv, results/mechanism/trajectories.csv"""
import glob, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from analysis.audit.geometry import f_exact

rows, traj = [], []
for p in sorted(glob.glob('results/mechanism/*.jsonl')):
    for l in open(p):
        r = json.loads(l)
        m = 10 if r['cid'] == 'C1' else 20
        sc = 1 - f_exact(m)
        L = r['logs']
        f = L[-1]
        early = [x for x in L if 0 < x['t'] <= 1000]
        rows.append(dict(cid=r['cid'], cell=r['cell'], arm=r['arm'], seed=r['seed'],
                         A0=(L[0]['FL'] - f_exact(m)) / sc, AT=(f['FL'] - f_exact(m)) / sc,
                         rot=f['cum_rot'] / sc, geom=f['cum_geom'] / sc,
                         rot_frac_mean=float(np.mean([x['rot_frac'] for x in L[1:]])),
                         rot_frac_late=float(np.mean([x['rot_frac'] for x in L[1:] if x['t'] > 0.5 * r['T']])),
                         cos_sign_early=float(np.mean([x['cos_sign'] for x in early])),
                         cos_sign_late=float(np.mean([x['cos_sign'] for x in L[1:] if x['t'] > 0.5 * r['T']])),
                         loss=f['loss']))
        for x in L[1:]:
            traj.append(dict(cid=r['cid'], cell=r['cell'], arm=r['arm'], seed=r['seed'], t=x['t'],
                             A=(x['FL'] - f_exact(m)) / sc, cum_rot=x['cum_rot'] / sc, cum_geom=x['cum_geom'] / sc,
                             rot_frac=x['rot_frac'], cos_sign=x['cos_sign']))
d = pd.DataFrame(rows)
d.to_csv('results/mechanism/summary.csv', index=False)
pd.DataFrame(traj).to_csv('results/mechanism/trajectories.csv', index=False)
print(d.groupby(['cid', 'cell', 'arm'])[['A0', 'AT', 'rot', 'geom', 'rot_frac_mean', 'rot_frac_late', 'cos_sign_early',
                                         'cos_sign_late']].mean().round(4).to_string())
