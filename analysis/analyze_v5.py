"""Analysis exactly as specified in plans/PROTOCOL_v5.md. Writes results/v5_final/{checkpoints.csv, summary.json}."""
import csv, glob, json, os
import numpy as np
from scipy import stats

D = 'results/v5_final'
DR = 'results/v5_final_r4'   # deviation D-v5-1: bit-identical rerun that adds cos(T_win, r4); read from here
SET = ['C2', 'C6', 'C1']
OUT = ['cosw_T_P_gn', 'cosw_T_r_gn', 'cosw_T_L', 'cosw_T_P_ex', 'cosw_T_r_ex', 'cosw_T_L4', 'cos_T_P_gn', 'cos_T_L',
       'cos_P_L_gn', 'nr_over_nP_gn', 'dphiw_T_gn', 'dphiw_rev_gn', 'dphiw_T_ex', 'dFL_win', 'FL', 'nneg_ex', 'negmass_ex',
       'cosw_T_r4_gn']
SESOI = 0.10


def boot(x, B=10000, seed=0):
    g = np.random.default_rng(seed)
    mu = x[g.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))]


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj.tolist()


def main(include_failed=False):
    rows, checks, ck = [], [], []
    maxdiff = 0.0
    for f in sorted(glob.glob(f'{D}/C*__s*.json')):
        d = json.load(open(f)); d2 = json.load(open(f.replace(D, DR)))
        for x, y in zip(d['rows'], d2['rows']):
            maxdiff = max([maxdiff] + [abs(v - y[k]) for k, v in x.items() if isinstance(v, float) and not np.isnan(v)])
        rows += d2['rows']; checks += d2['checks']
    errs = [v for c in checks for k, v in c.items() if 'err' in k]
    failed = sorted({(c['cid'], c['seed']) for c in checks if any(v > 1e-5 for k, v in c.items() if 'err' in k)})
    nan_count = {}
    for c in SET:
        for s in sorted({r['seed'] for r in rows if r['cid'] == c}):
            if (c, s) in failed and not include_failed: continue
            A = [r for r in rows if r['cid'] == c and r['seed'] == s and r['arm'] == 'adam']
            Z = [r for r in rows if r['cid'] == c and r['seed'] == s and r['arm'] == 'scalv']
            rec = dict(cid=c, seed=s, ncells=len(A))
            for k in OUT:
                v = np.array([np.nan if r.get(k) is None else r[k] for r in A], float)
                nan_count[k] = nan_count.get(k, 0) + int(np.isnan(v).sum())
                rec[k] = float(np.nanmean(v))
            rec['collinear_frac'] = float(np.mean([abs(r['cos_P_L_gn']) > 0.95 for r in A]))
            rec['pred_rate'] = float(np.mean([r['cos_P_L_gn'] * r['nL'] for r in A]))
            rec['scalv_max_nTwin'] = float(max(r['nTwin'] for r in Z))
            ck.append(rec)
    S = dict(rerun_max_abs_diff=maxdiff, include_failed=include_failed, n_checks=len(checks), max_check_err=float(max(errs)), failed_checks=failed, nan_skipped=nan_count)
    for tag in ['primary', 'secondary_r']:
        key = 'cosw_T_P_gn' if tag == 'primary' else 'cosw_T_r_gn'
        res, ps = {}, []
        for c in SET:
            x = np.array([r[key] for r in ck if r['cid'] == c])
            t = stats.ttest_1samp(x, 0, alternative='greater')
            res[c] = dict(n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)), ci95=boot(x), p=float(t.pvalue),
                          n_pos=int((x > 0).sum()), sign_p=float(stats.binomtest(int((x > 0).sum()), len(x), 0.5, 'greater').pvalue))
            ps.append(t.pvalue)
        for c, a in zip(SET, holm(ps)):
            res[c]['p_holm'] = a
            res[c]['supported'] = bool(a < 0.05 and res[c]['ci95'][0] > SESOI)
        S[tag] = res
    S['diff_P_minus_L'] = {}
    S['secondary'] = {}
    for c in SET:
        C = [r for r in ck if r['cid'] == c]
        d = np.array([r['cosw_T_P_gn'] - r['cosw_T_L'] for r in C])
        S['diff_P_minus_L'][c] = dict(mean=float(d.mean()), ci95=boot(d), n_pos=int((d > 0).sum()))
        g = lambda k: np.array([r[k] for r in C])
        dT, dR = g('dphiw_T_gn'), g('dphiw_rev_gn')
        S['secondary'][c] = dict(
            dphi_win_adam=float(dT.mean()), dphi_win_reversed=float(dR.mean()), n_adam_decreases=int((dT < 0).sum()),
            cosw_T_P_ex=float(g('cosw_T_P_ex').mean()), cosw_T_P_ex_ci=boot(g('cosw_T_P_ex')),
            cosw_T_r_ex=float(g('cosw_T_r_ex').mean()),
            cosw_T_L=float(g('cosw_T_L').mean()), cosw_T_L4=float(g('cosw_T_L4').mean()),
            cosw_T_r4_gn=float(g('cosw_T_r4_gn').mean()), cosw_T_r4_ci=boot(g('cosw_T_r4_gn')),
            single_step_cos_T_P=float(g('cos_T_P_gn').mean()), single_step_ci=boot(g('cos_T_P_gn')),
            cos_P_L=float(g('cos_P_L_gn').mean()), collinear_frac=float(g('collinear_frac').mean()),
            r_over_P=float(g('nr_over_nP_gn').mean()), clipped_entries_mean=float(g('nneg_ex').mean()),
            clipped_mass_mean=float(g('negmass_ex').mean()), scalv_max_nTwin=float(g('scalv_max_nTwin').max()),
            spearman_gain_vs_startFL=float(stats.spearmanr(g('dFL_win'), g('FL'))[0]),
            spearman_gain_vs_predrate=float(stats.spearmanr(g('dFL_win'), g('pred_rate'))[0]))
    sfx = '_allruns' if include_failed else ''
    with open(f'{D}/checkpoints{sfx}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ck[0])); w.writeheader(); w.writerows(ck)
    json.dump(S, open(f'{D}/summary{sfx}.json', 'w'), indent=1)
    return S


if __name__ == '__main__':
    S = main()
    A = main(include_failed=True)
    for c in SET:
        p, r = S['primary'][c], S['secondary_r'][c]
        print(c, f"n={p['n']} cos(Twin,P)={p['mean']:.3f} {p['ci95']} holm={p['p_holm']:.1e} sup={p['supported']} | "
              f"cos(Twin,r)={r['mean']:.3f} {r['ci95']} sup={r['supported']} | all-runs P={A['primary'][c]['mean']:.3f} n={A['primary'][c]['n']}")
        print('   ', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in S['secondary'][c].items()})
    print('rerun max abs diff', S['rerun_max_abs_diff'], 'failed', S['failed_checks'], 'max err', S['max_check_err'])
