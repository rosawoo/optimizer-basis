"""Width-80 orientation test (exploratory). Normalized localization of each slot over the continuation."""
import glob, json, sys
sys.path.insert(0, '.')
import numpy as np
from analysis.analyze_v7 import A_of
from analysis.audit.geometry import f_exact

rows = []
for p in sorted(glob.glob('results/w80/*.npz')):
    Z = np.load(p)
    src = p.split('/')[-1].split('__')[0]
    W = Z['W'].astype(np.float64)
    f = f_exact(80)
    best = (float(Z['best_found']) - f) / (1 - f)
    rep0 = None
    for k, (o, a) in enumerate(zip(Z['orient'], Z['arm'])):
        rows.append(dict(src=src, seed=p.split('__s')[1][:4], orient=str(o), arm=str(a), best=best,
                         A=[float(A_of(W[i, k], 80)) for i in range(len(Z['t']))],
                         tshare=float(Z['tsq'][k] / Z['lensq'][k])))
t = list(np.load(sorted(glob.glob('results/w80/*.npz'))[0])['t'])
json.dump(dict(t=[int(x) for x in t], rows=rows), open('results/w80/summary.json', 'w'))
import pandas as pd
d = pd.DataFrame(rows)
d['A0'] = d.A.str[0]; d['Aend'] = d.A.str[-1]; d['dA'] = d.Aend - d.A0
print(d.groupby(['src', 'orient', 'arm'])[['A0', 'Aend', 'dA', 'best', 'tshare']].mean().round(3), d.seed.nunique())
