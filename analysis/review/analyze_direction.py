"""Analysis of the direction experiments (exploratory; plans/PROTOCOL_v4.md Parts A and B).
Usage: python analysis/review/analyze_direction.py {early|late}  -> results/direction/{early,late}_summary.json

early: per (config, init scale), over Adam's first 300 steps and eligible columns (represented, unique
  dominant coordinate): agreement of the sign of the actual change in phi with (i) the exact first-order
  formula using the actual step and (ii) the +-sign(w) approximation; the majority-class baseline; mean
  cos(d, sign(w)); and per seed the total change in FL vs its tangent (rotational) part. Seed = unit.
late: per checkpoint, rotation start and arm: starting A, change after 1 step, over warmup [0, 200] and
  after warmup [200, 1200]. Linear fit of change vs starting A per arm, seed-cluster bootstrap.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import pandas as pd
from analysis.audit.geometry import f_exact

M = {'C1': 10, 'C2': 20}


def ci(v, rng, nb=10000):
    v = np.asarray(v, float)
    b = v[rng.integers(0, len(v), (nb, len(v)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def early():
    rng = np.random.default_rng(1)
    out = {}
    for p in sorted(glob.glob('results/direction/early__*.npz')):
        Z = np.load(p)
        cid, sc = os.path.basename(p)[:-4].split('__')[1:]
        f = f_exact(M[cid])
        ok = Z['col_ok'] > 0
        act, lin, sgn, cs = Z['col_act'], Z['col_lin'], Z['col_sgn'], Z['col_cos']
        per = []
        for k in range(ok.shape[1]):
            o = ok[:, k, :]
            a, l, s = act[:, k, :][o], lin[:, k, :][o], sgn[:, k, :][o]
            nz = a != 0
            maj = max((a[nz] < 0).mean(), (a[nz] > 0).mean())
            per.append(dict(agree_lin=float((np.sign(a[nz]) == np.sign(l[nz])).mean()),
                            agree_sign=float((np.sign(a[nz]) == np.sign(s[nz])).mean()), majority=float(maj),
                            frac_neg=float((a[nz] < 0).mean()), cos=float(cs[:, k, :][o].mean()),
                            corr_sign=float(np.corrcoef(a, s)[0, 1]),
                            frac_growth=float((cs[:, k, :][o] > 0).mean()),
                            dA_total=float(Z['step_dFL'][:, k].sum() / (1 - f)), dA_tangent=float(Z['step_rot'][:, k].sum() / (1 - f)),
                            dA_total_first50=float(Z['step_dFL'][:50, k].sum() / (1 - f)),
                            dA_tangent_first50=float(Z['step_rot'][:50, k].sum() / (1 - f))))
        d = pd.DataFrame(per)
        out[f'{cid}|{sc}'] = {c: dict(mean=float(d[c].mean()), ci95=ci(d[c].values, rng)) for c in d.columns}
        out[f'{cid}|{sc}']['n_seeds'] = len(d)
    json.dump(out, open('results/direction/early_summary.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, {kk: round(vv['mean'], 4) for kk, vv in v.items() if isinstance(vv, dict)})


def late():
    rng = np.random.default_rng(2)
    rows = []
    for p in sorted(glob.glob('results/direction/late__*.npz')):
        Z = np.load(p)
        cid = os.path.basename(p).split('__')[1]
        m = M[cid]
        f = f_exact(m)
        t = list(Z['t'])
        W = Z['W'].astype(np.float64)
        for k in range(len(Z['arm'])):
            def A(i):
                X = W[i, k]
                nr = np.linalg.norm(X, axis=0)
                rep = nr > 0.5 * nr.max()
                X2 = X ** 2
                return ((X2.max(0) / X2.sum(0))[rep].mean() - f) / (1 - f)
            a0, a1, a200, aT = A(0), A(t.index(1)), A(t.index(200)), A(len(t) - 1)
            rows.append(dict(cid=cid, seed=int(Z['seed'][k]), arm=str(Z['arm'][k]), start=int(Z['rot'][k]),
                             s=float(Z['s_grid'][Z['rot'][k] - 1]) if Z['rot'][k] > 0 else 0.0, A0=a0,
                             d1=a1 - a0, d_warm=a200 - a0, d_post=aT - a200, d_tot=aT - a0,
                             tanfrac=float(Z['acc_tsq'][-1, k] / Z['acc_lensq'][-1, k])))
    d = pd.DataFrame(rows)
    d.to_csv('results/direction/late_runs.csv', index=False)
    out = {}
    for (cid, arm), g in d.groupby(['cid', 'arm']):
        rec = {}
        for y in ['d1', 'd_warm', 'd_post', 'd_tot']:
            seeds = g.seed.unique()
            sl = []
            for _ in range(2000):
                ss = rng.choice(seeds, len(seeds))
                gg = pd.concat([g[g.seed == s] for s in ss])
                sl.append(np.polyfit(gg.A0, gg[y], 1))
            sl = np.array(sl)
            fit = np.polyfit(g.A0, g[y], 1)
            rec[y] = dict(slope=float(fit[0]), intercept=float(fit[1]),
                          slope_ci95=[float(np.percentile(sl[:, 0], 2.5)), float(np.percentile(sl[:, 0], 97.5))],
                          intercept_ci95=[float(np.percentile(sl[:, 1], 2.5)), float(np.percentile(sl[:, 1], 97.5))],
                          mean_low_start=float(g[g.A0 < 0.2][y].mean()), mean_high_start=float(g[g.A0 > 0.6][y].mean()),
                          frac_pos_low_start=float((g[g.A0 < 0.2][y] > 0).mean()))
        rec['A0_range'] = [float(g.A0.min()), float(g.A0.max())]
        rec['tanfrac'] = float(g.tanfrac.mean())
        out[f'{cid}|{arm}'] = rec
    json.dump(out, open('results/direction/late_summary.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, 'A0', np.round(v['A0_range'], 2), 'tanfrac %.4f' % v['tanfrac'],
              {y: (round(v[y]['slope'], 4), round(v[y]['intercept'], 4), round(v[y]['mean_low_start'], 4)) for y in ['d1', 'd_warm', 'd_post']})


if __name__ == '__main__':
    {'early': early, 'late': late}[sys.argv[1]]()
