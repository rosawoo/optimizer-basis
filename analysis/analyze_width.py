"""Exploratory Study W (plans/PROTOCOL_v3.md §6): width vs compression ratio. Writes results/width/analysis.json, runs.csv"""
import glob, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.audit.geometry import at_exact, functional_rep, pair_stats, ltms_loss, sample


def main():
    rows = []
    for p in sorted(glob.glob('results/width/*.jsonl')):
        Z = np.load(p.replace('.jsonl', '__W.npz'))
        for k, l in enumerate(open(p)):
            r = json.loads(l)
            W, b = Z['W'][k].astype(float), Z['b'][k].astype(float)
            n, m = r['n'], r['m']
            x = sample(n, 0.99, 32768, np.random.default_rng(20 + n))
            ps = pair_stats(W)
            rows.append(dict(n=n, m=m, ratio=n / m, lr=r['lr'], T=r['T'], seed=r['seed'], At=float(at_exact(W)),
                             loss=ltms_loss(W, b, x, np.ones(n)), nfunc=int(functional_rep(W, b).sum()),
                             antipodal_pairs=ps['antipodal_pairs'], feats_per_axis=ps['feats_per_used_axis']))
    d = pd.DataFrame(rows)
    d.to_csv('results/width/runs.csv', index=False)
    rng = np.random.default_rng(3)
    out = {}
    for (n, m, lr, T), g in d.groupby(['n', 'm', 'lr', 'T']):
        x = g.At.values
        b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        out[f'n{n}m{m}|{lr}|{T}'] = dict(ratio=n / m, m=m, At=float(x.mean()), ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                                         antipodal=float(g.antipodal_pairs.mean()), nfunc=float(g.nfunc.mean()),
                                         loss=float(g.loss.median()), feats_per_axis=float(g.feats_per_axis.mean()))
    json.dump(out, open('results/width/analysis.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, (int, float)) else [round(z, 3) for z in vv]) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
