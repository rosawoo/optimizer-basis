"""Analysis of Study N (matched-objective noise intervention; plans/PROTOCOL_v3.md §4-5).
Usage: python analysis/analyze_noise.py {pilot|final}. Writes results/noise_<phase>/analysis.json
and runs.csv. Final Ã uses the exact Haar null on saved final weights."""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.audit.geometry import at_exact, functional_rep, pair_stats

NB = 10000
SESOI = {'C1': 0.03, 'C2': 0.10}


def boot_ci(x, rng, lev=0.95):
    b = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    a = (1 - lev) / 2
    return [float(np.quantile(b, a)), float(np.quantile(b, 1 - a))]


def paired(x, rng):
    x = np.asarray(x, float)
    t = stats.ttest_1samp(x, 0, alternative='greater')
    tci = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=int(len(x)), boot_ci95=boot_ci(x, rng),
                t_ci95=[float(tci[0]), float(tci[1])], p_one_sided=float(t.pvalue))


def load(phase):
    D = f'results/noise_{phase}'
    rows = []
    for p in sorted(glob.glob(f'{D}/*.jsonl')):
        Z = np.load(p.replace('.jsonl', '__W.npz'))
        recs = [json.loads(l) for l in open(p)]
        for k, r in enumerate(recs):
            assert Z['seed'][k] == r['seed'] and str(Z['arm'][k]) == r['arm']
            W, b = Z['W'][k].astype(float), Z['b'][k].astype(float)
            L = r['logs']
            f = L[-1]
            mid = [x for x in L if x['t'] == 3000][0]
            ps = pair_stats(W)
            rows.append(dict(cid=r['cid'], lr=r['lr'], arm=r['arm'], seed=r['seed'], At=float(at_exact(W)),
                             At_log=f['At'], At3000_log=mid['At'], test_loss=f['test_loss'], train_loss=f['train_loss'],
                             nfunc=int(functional_rep(W, b).sum()), antipodal_pairs=ps['antipodal_pairs'],
                             noise_rms=float(np.mean([x['noise_rms'] for x in L])),
                             gfull_rms=float(np.mean([x['gfull_rms'] for x in L])),
                             upd_mean=float(np.mean([x['upd_mean'] for x in L])),
                             upd_late=float(np.mean([x['upd_mean'] for x in L if x['t'] > 3000])),
                             noise_late=float(np.mean([x['noise_rms'] for x in L if x['t'] > 3000])),
                             finite=bool(np.isfinite(f['test_loss']))))
    return pd.DataFrame(rows), [json.loads(l) for p in sorted(glob.glob(f'{D}/*.jsonl')) for l in open(p)]


def main(phase):
    rng = np.random.default_rng(777)
    d, recs = load(phase)
    D = f'results/noise_{phase}'
    d.to_csv(f'{D}/runs.csv', index=False)
    out = dict(n_excluded_nonfinite=int((~d.finite).sum()), primary={}, secondary={}, cells={})
    for (c, lr, arm), g in d.groupby(['cid', 'lr', 'arm']):
        out['cells'][f'{c}|{lr}|{arm}'] = {k: float(g[k].mean()) for k in
                                           ['At', 'test_loss', 'train_loss', 'nfunc', 'antipodal_pairs', 'noise_rms',
                                            'gfull_rms', 'upd_mean', 'upd_late', 'noise_late']}
        out['cells'][f'{c}|{lr}|{arm}']['At_ci95'] = boot_ci(g.At.values, rng)
    piv = d.pivot_table(index=['cid', 'lr', 'seed'], columns='arm', values='At')
    pv = {}
    for c in ['C1', 'C2']:
        x = (piv.loc[(c, 0.064)]['lam1'] - piv.loc[(c, 0.064)]['lam0']).values
        s = paired(x, rng)
        s['sesoi'] = SESOI[c]
        s['ci_above_sesoi'] = bool(s['boot_ci95'][0] > SESOI[c])
        out['primary'][f'N_{c}'] = s
        pv[f'N_{c}'] = s['p_one_sided']
        for lr in [0.004, 0.064]:
            P = piv.loc[(c, lr)]
            out['secondary'][f'{c}|{lr}'] = dict(
                lam1_minus_lam0=paired(P['lam1'] - P['lam0'], rng),
                lam05_minus_lam0=paired(P['lam0.5'] - P['lam0'], rng),
                lam1_minus_lam05=paired(P['lam1'] - P['lam0.5'], rng),
                online_minus_lam1=paired(P['online'] - P['lam1'], rng),
                lam0_over_lam1_ratio=float(P['lam0'].mean() / P['lam1'].mean()))
    # late change from the common checkpoint at step 3000 (logged Ã, 64-rotation null, same for all arms)
    late = d.copy()
    late['late'] = late.At_log - late.At3000_log
    lp = late.pivot_table(index=['cid', 'lr', 'seed'], columns='arm', values='late')
    for c in ['C1', 'C2']:
        for lr in [0.004, 0.064]:
            P = lp.loc[(c, lr)]
            out['secondary'][f'{c}|{lr}']['late_change'] = dict(
                lam1=paired(P['lam1'], rng), branch_lam0=paired(P['branch_lam0'], rng),
                branch_lam05=paired(P['branch_lam0.5'], rng),
                lam1_minus_branch_lam0=paired(P['lam1'] - P['branch_lam0'], rng))
    out['pvals'] = pv
    json.dump(out, open(f'{D}/analysis.json', 'w'), indent=1)
    return out, d


if __name__ == '__main__':
    o, d = main(sys.argv[1])
    print(json.dumps(o['primary'], indent=1))
    for k, v in o['secondary'].items():
        print(k, {kk: (round(vv['mean'], 3), [round(z, 3) for z in vv['boot_ci95']]) for kk, vv in v.items() if isinstance(vv, dict) and 'mean' in vv})
