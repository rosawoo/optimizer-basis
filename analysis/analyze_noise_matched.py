"""Analysis of the update-size-matched noise study (plans/PROTOCOL_v3.1.md).
Usage: python analysis/analyze_noise_matched.py {pilot|final}
Writes results/noise_matched_<phase>/analysis.json and runs.csv. Final Ã uses the exact Haar null
on saved final weights. Unit of analysis: the seed; all contrasts are paired within seed."""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.audit.geometry import at_exact, functional_rep, pair_stats
from analysis.stats import holm

NB = 10000
SESOI = {'C1': 0.03, 'C2': 0.10}  # same practical thresholds as Study N


def boot_ci(x, rng, lev=0.95):
    b = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    a = (1 - lev) / 2
    return [float(np.quantile(b, a)), float(np.quantile(b, 1 - a))]


def paired(x, rng):
    x = np.asarray(x, float)
    tci = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=int(len(x)),
                boot_ci95=boot_ci(x, rng), boot_ci90=boot_ci(x, rng, 0.90),
                t_ci95=[float(tci[0]), float(tci[1])],
                p_greater=float(stats.ttest_1samp(x, 0, alternative='greater').pvalue),
                p_two_sided=float(stats.ttest_1samp(x, 0).pvalue))


def signflip_p(x):
    """Exact one-sided paired sign-flip permutation p (H1: mean > 0); Monte Carlo with 2^20 draws if n > 20."""
    x = np.asarray(x, float); n = len(x); obs = x.mean()
    if n <= 20:
        S = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        return float(((S * x).mean(1) >= obs - 1e-15).mean())
    r = np.random.default_rng(99)
    S = r.integers(0, 2, (2 ** 20, n)) * 2 - 1
    return float((1 + ((S * x).mean(1) >= obs - 1e-15).sum()) / (2 ** 20 + 1))


def load(phase):
    D = f'results/noise_matched_{phase}'
    rows = []
    for p in sorted(glob.glob(f'{D}/*.jsonl')):
        Z = np.load(p.replace('.jsonl', '__W.npz'))
        for k, l in enumerate(open(p)):
            r = json.loads(l)
            assert Z['seed'][k] == r['seed'] and str(Z['arm'][k]) == r['arm']
            W, b = Z['W'][k].astype(float), Z['b'][k].astype(float)
            L = r['logs']
            f = L[-1]
            rows.append(dict(cid=r['cid'], arm=r['arm'], seed=r['seed'], At=float(at_exact(W)), At_log=f['At'],
                             test_loss=f['test_loss'], train_loss=f['train_loss'],
                             nfunc=int(functional_rep(W, b).sum()), antipodal_pairs=pair_stats(W)['antipodal_pairs'],
                             noise_rms=float(np.mean([x['noise_rms'] for x in L])),
                             upd_mean=float(np.mean([x['upd_mean'] for x in L])),
                             cum_D=f.get('cum_D', np.nan), cum_V=f.get('cum_V', np.nan),
                             finite=bool(np.isfinite(f['test_loss']) and np.isfinite(W).all())))
    return pd.DataFrame(rows), D


def main(phase):
    rng = np.random.default_rng(778)
    d, D = load(phase)
    d.to_csv(f'{D}/runs.csv', index=False)
    out = dict(n_nonfinite=int((~d.finite).sum()), cells={}, primary={}, secondary={})
    for (c, arm), g in d.groupby(['cid', 'arm']):
        e = {k: float(g[k].mean()) for k in ['At', 'test_loss', 'train_loss', 'nfunc', 'antipodal_pairs',
                                              'noise_rms', 'upd_mean', 'cum_D', 'cum_V']}
        e['At_ci95'] = boot_ci(g.At.values, rng)
        e['n'] = int(len(g))
        out['cells'][f'{c}|{arm}'] = e
    piv = d.pivot_table(index=['cid', 'seed'], columns='arm', values='At')
    pv = {}
    for c in ['C1', 'C2']:
        P = piv.loc[c]
        R = paired(P['lam1'] - P['lam0_mag1'], rng)  # residual noise effect at lam1's update sizes
        R['sesoi'] = SESOI[c]
        R['signflip_p'] = signflip_p((P['lam1'] - P['lam0_mag1']).values)
        R['equivalent_within_sesoi_tost90'] = bool(-SESOI[c] < R['boot_ci90'][0] and R['boot_ci90'][1] < SESOI[c])
        R['ci95_above_zero'] = bool(R['boot_ci95'][0] > 0)
        R['ci95_above_sesoi'] = bool(R['boot_ci95'][0] > SESOI[c])
        out['primary'][f'R_{c}'] = R
        pv[f'R_{c}'] = R['p_greater']
        Dn = P['lam1'] - P['lam0']
        M = P['lam0_mag1'] - P['lam0']
        idx = rng.integers(0, len(Dn), (NB, len(Dn)))
        frac = M.values[idx].mean(1) / Dn.values[idx].mean(1)
        out['secondary'][c] = dict(
            D_total=paired(Dn, rng), M_size_effect=paired(M, rng),
            R_at_lam0_sizes=paired(P['lam1_mag0'] - P['lam0'], rng),
            size_effect_with_noise=paired(P['lam1'] - P['lam1_mag0'], rng),
            **({'iso_minus_lam1': paired(P['iso1'] - P['lam1'], rng),
                'iso_minus_lam0': paired(P['iso1'] - P['lam0'], rng)} if 'iso1' in P else {}),
            fraction_explained_by_size=dict(point=float(M.mean() / Dn.mean()),
                                            boot_ci95=[float(np.quantile(frac, .025)), float(np.quantile(frac, .975))]))
    out['pvals'] = pv
    out['holm'] = holm(pv)
    for c in ['C1', 'C2']:
        R = out['primary'][f'R_{c}']
        sig = out['holm'][f'R_{c}'] < 0.05 and R['ci95_above_zero']
        R['verdict'] = ('noise effect beyond update size' + (' (practically relevant)' if R['ci95_above_sesoi'] else ' (below SESOI)')
                        if sig else 'update size accounts for the effect within SESOI'
                        if R['equivalent_within_sesoi_tost90'] else 'inconclusive')
    json.dump(out, open(f'{D}/analysis.json', 'w'), indent=1)
    return out, d


if __name__ == '__main__':
    o, d = main(sys.argv[1])
    for k, v in o['cells'].items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != 'At_ci95'})
    for k, v in o['primary'].items():
        print(k, round(v['mean'], 3), [round(z, 3) for z in v['boot_ci95']], v['verdict'], 'holm', o['holm'][k])
    for c, v in o['secondary'].items():
        print(c, {kk: (round(vv.get('mean', vv.get('point')), 3)) for kk, vv in v.items()})
