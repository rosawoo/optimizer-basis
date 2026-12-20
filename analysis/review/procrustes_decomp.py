"""Exact decomposition of the alignment change in the checkpoint intervention (Study I, final seeds).
For each copy, with W0 its start (t=0) and WT its end:
    Q* = argmin_Q ||WT - Q W0||_F   (orthogonal Procrustes),
    A(WT) - A(W0) = [A(Q* W0) - A(W0)]   +   [A(WT) - A(Q* W0)]
                     rotation part          remainder
Q* W0 with the original bias computes exactly the original function. A uses the exact Haar null.
Also tracks the decomposition over snapshots. Output: results/review/procrustes_decomp.csv"""
import glob, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from analysis.audit.geometry import at_exact


def procrustes_Q(W0, Wt):
    U, _, Vt = np.linalg.svd(Wt @ W0.T)
    return U @ Vt


rows = []
for p in sorted(glob.glob('results/intervene_final/*__snaps.npz')):
    cid = os.path.basename(p).split('__')[0]
    eta = float(os.path.basename(p).split('__eta')[1].split('__')[0])
    Z = np.load(p)
    Ws, ts, arms, seeds = Z['W'].astype(np.float64), Z['t'], Z['arm'], Z['seed']
    for k in range(Ws.shape[1]):
        W0 = Ws[0, k]
        a0 = at_exact(W0)
        for i in sorted(set(list(range(0, len(ts), 4)) + [len(ts) - 1])):
            Wt = Ws[i, k]
            Q = procrustes_Q(W0, Wt)
            ar = at_exact(Q @ W0)
            at = at_exact(Wt)
            rows.append(dict(cid=cid, eta_c=eta, arm=str(arms[k]), seed=int(seeds[k]), t=int(ts[i]),
                             A0=a0, A_rot=ar, A_T=at, rot_part=ar - a0, remainder=at - ar,
                             resid_rel=float(np.linalg.norm(Wt - Q @ W0) / np.linalg.norm(W0))))
os.makedirs('results/review', exist_ok=True)
d = pd.DataFrame(rows)
d.to_csv('results/review/procrustes_decomp.csv', index=False)
fin = d[d.t == d.t.max()]
fin = fin[fin.arm.str.startswith('reset_H') | fin.arm.isin(['reset_I', 'cont', 'sgd_H1'])]
fin = fin.assign(armg=np.where(fin.arm.str.startswith('reset_H'), 'reset_H', fin.arm))
s = fin.groupby(['cid', 'eta_c', 'armg'])[['A0', 'A_T', 'rot_part', 'remainder', 'resid_rel']].mean()
print(s.round(4).to_string())
