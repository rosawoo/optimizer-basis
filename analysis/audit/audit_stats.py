"""AUDIT statistics (post hoc). Reads original confirmatory logs + results/audit/confirm_runs.csv.
Writes results/audit/confirm_audit.json. Nothing here changes a preregistered verdict."""
import glob, json, os, sys, itertools, math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

OUT = 'results/audit'
NB = 10000
CIDS = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
CONFIGS = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C3': (80, 20, 0.99, 0.97),
           'C4': (40, 10, 0.95, 0.97), 'C5': (40, 10, 0.99, 1.0), 'C6': (40, 20, 0.95, 1.0)}


def ci(b, lev=0.95):
    a = (1 - lev) / 2
    return [float(np.quantile(b, a)), float(np.quantile(b, 1 - a))]


def boot(x, rng, nb=NB):
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), (nb, len(x)))].mean(1)


def summ(x, rng):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), ci95=ci(boot(x, rng)), n=int(len(x)))


def exclusion_flags(d):
    """Reproduce the preregistered rule on the logged (per-slot probe) loss."""
    ref = d[(d.arm == 'adam') & (d.lr == 0.004) & (d.B == 512)].groupby(['cid', 'T']).loss_logged.median()
    thr = d.apply(lambda r: 3 * ref[(r.cid, r['T'])], axis=1)
    return (d.loss_logged > thr) | ~np.isfinite(d.loss_logged)


def p1_variants(d, rng):
    A = d[(d.arm == 'adam') & (d.B == 512)]
    out = {}

    def contrast(cids, use):
        hi = {c: A[(A.cid == c) & (A.lr == 0.064) & (A['T'] == 24000) & use].At_logged.values for c in cids}
        lo = {c: A[(A.cid == c) & (A.lr == 0.004) & (A['T'] == 1500) & use].At_logged.values for c in cids}
        st = np.mean([hi[c].mean() - lo[c].mean() for c in cids])
        bs = np.mean([boot(hi[c], rng) - boot(lo[c], rng) for c in cids], 0)
        per = {c: dict(hi=float(hi[c].mean()), lo=float(lo[c].mean()), n_hi=int(len(hi[c])), n_lo=int(len(lo[c])),
                       diff=float(hi[c].mean() - lo[c].mean())) for c in cids}
        return dict(stat=float(st), ci95=ci(bs), weights={c: 1 / len(cids) for c in cids}, per_cfg=per)

    keep = ~A.excluded
    allr = pd.Series(True, index=A.index)
    out['retained_runs_as_reported'] = contrast(CIDS, keep)
    out['all_runs'] = contrast(CIDS, allr)
    out['leave_C2_out_all_runs'] = contrast([c for c in CIDS if c != 'C2'], allr)
    out['ratio4_only_all_runs'] = contrast(['C1', 'C3', 'C4', 'C5'], allr)
    out['ratio2_only_all_runs'] = contrast(['C2', 'C6'], allr)
    # paired-by-seed version (same seed ids appear in both cells; different trajectories)
    return out


def c2_table(d):
    c = d[(d.cid == 'C2')].copy()
    cols = ['arm', 'lr', 'T', 'seed', 'At_logged', 'loss_logged', 'loss_common', 'nrep', 'nfunc', 'antipodal_pairs',
            'excluded']
    return c[cols].sort_values(['arm', 'lr', 'T', 'seed']).to_dict('records')


def spearman_perm_exact(x, y):
    """Exact one-sided permutation p for Spearman rho >= observed: permute y over all n! orders."""
    rx, ry = rankdata(x), rankdata(y)
    r0 = spearmanr(x, y)[0]
    cnt = tot = 0
    for p in itertools.permutations(range(len(y))):
        r = np.corrcoef(rx, ry[list(p)])[0, 1]
        cnt += r >= r0 - 1e-12
        tot += 1
    return float(r0), cnt / tot, tot


def p5_audit(rng):
    rows = []
    for p in glob.glob('results/confirm/RAE__*.jsonl'):
        for l in open(p):
            r = json.loads(l)
            rows.append(dict(arm='adam_rotH' if r['rot'] else 'adam', lr=r['lr'], T=r['cfg']['T'], seed=r['seed'],
                             MS=r['logs'][-1]['MS'], loss=r['logs'][-1]['loss'], dead=r['logs'][-1]['dead'],
                             nrep=r['logs'][-1]['nrep'], MS250=r['logs'][0]['MS']))
    R = pd.DataFrame(rows)
    P = R.pivot_table(index=['lr', 'T', 'seed'], columns='arm', values=['MS', 'loss', 'nrep', 'MS250']).reset_index()
    P['gap'] = P[('MS', 'adam')] - P[('MS', 'adam_rotH')]
    P['gap250'] = P[('MS250', 'adam')] - P[('MS250', 'adam_rotH')]
    cells = []
    for (lr, T), g in P.groupby(['lr', 'T']):
        cells.append(dict(lr=lr, T=T, etaT=lr * T, eta2T=lr * lr * T, gap=float(g.gap.mean()),
                          gap_paired_ci95=ci(boot(g.gap.values, rng)), gap250=float(g.gap250.mean()),
                          loss_adam=float(g[('loss', 'adam')].median()), loss_rotH=float(g[('loss', 'adam_rotH')].median()),
                          nrep_adam=float(g[('nrep', 'adam')].mean()), nrep_rotH=float(g[('nrep', 'adam_rotH')].mean())))
    C = pd.DataFrame(cells)
    out = dict(cells=cells)
    for clock in ['etaT', 'eta2T']:
        x = np.log(C[clock].values)
        r0, p, tot = spearman_perm_exact(x, C.gap.values)
        out[f'spearman_{clock}'] = dict(rho=r0, exact_perm_p_one_sided=p, n_perms=tot,
                                        x_ties=int(len(x) - len(np.unique(np.round(x, 9)))))
    # what the original reported p was: one-sided bootstrap p of the contrast (unpaired), 10k resamples
    hi = P[(P.lr == 0.016) & (P['T'] == 24000)]
    lo = P[(P.lr == 0.001) & (P['T'] == 1500)]
    # unpaired (as preregistered), and with seed-paired blocks (Adam and rotH share seed, init and data stream)
    def unpaired_contrast():
        bh = boot(hi[('MS', 'adam')].values, rng) - boot(hi[('MS', 'adam_rotH')].values, rng)
        bl = boot(lo[('MS', 'adam')].values, rng) - boot(lo[('MS', 'adam_rotH')].values, rng)
        return bh - bl
    def paired_contrast():
        return boot(hi.gap.values, rng) - boot(lo.gap.values, rng)
    bu, bp = unpaired_contrast(), paired_contrast()
    est = float(hi.gap.mean() - lo.gap.mean())
    out['contrast'] = dict(estimate=est, unpaired_ci95=ci(bu), paired_seed_block_ci95=ci(bp),
                           unpaired_boot_p_one_sided=float((bu <= 0).mean()),
                           paired_boot_p_one_sided=float((bp <= 0).mean()), n_boot=NB,
                           note='The originally reported "Holm p<1e-4" is this one-sided bootstrap p (0 of 10,000 '
                                'resamples <= 0), Holm-adjusted over 5 tests; it is not a p-value for the Spearman rho.')
    end = hi.gap.values
    be = boot(end, rng)
    out['endpoint_0.016_24k'] = dict(mean=float(end.mean()), ci95=ci(be), ci90=ci(be, 0.90),
                                     tost_equiv_pm003=bool(ci(be, 0.90)[0] > -0.03 and ci(be, 0.90)[1] < 0.03))
    out['matched_loss_note'] = ('L*=0.0517 is first reached at logged step 250-750 in every R-AE run (all 216 reach it), '
                                'so the matched-loss readout measures MS during the early transient.')
    out['gap_at_step250_by_eta'] = {str(lr): float(P[P.lr == lr].gap250.mean()) for lr in sorted(P.lr.unique())}
    return out


def eps_audit():
    t2 = json.load(open('results/A/tuned2.json'))['eps']
    t1 = json.load(open('results/A/tuned.json'))['ltms']['adam']
    pr = json.load(open('results/A/prereg_A.json'))['A1']['A-P6']['per_eps']
    nu = json.load(open('results/A/eps_nu.json'))['nu']
    rows = []
    for e, v in t2.items():
        grid = sorted(float(k) for k in v['median_final_loss'])
        rows.append(dict(eps=float(e), selected_lr=v['lr'], grid=grid, selected_is_grid_min=bool(abs(v['lr'] - grid[0]) < 1e-12),
                         lr_over_eps=v['lr'] / float(e), At=pr[e]['mean'], ci95=pr[e]['ci95'], loss=pr[e]['loss']))
    vals = [r['At'] for r in rows]
    mono = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
    return dict(rows=rows, strictly_monotone=bool(mono), nu_median_sqrt_vhat=nu,
                main_tuning=dict(rule='argmin median final probe loss over seeds 0-7, grid 5e-4..0.032 (x2)',
                                 selected=t1['lr'], At_eval=-0.0047),
                eps_tuning=dict(rule='argmin median final probe loss over seeds 0-7, grid lr_A*max(1,eps/nu)*{1/4,1/2,1,2,4}',
                                note='every eps selected the smallest grid lr; for eps<=1e-4 that is 0.008, 4x below the main tuned 0.032'))


def main():
    rng = np.random.default_rng(20261221)
    d = pd.read_csv(f'{OUT}/confirm_runs.csv')
    d['excluded'] = exclusion_flags(d)
    d.to_csv(f'{OUT}/confirm_runs.csv', index=False)
    out = {}
    # config table with common-probe loss and coverage
    tab = []
    for c in CIDS:
        n, m, S, imp = CONFIGS[c]
        for (lr, T), g in d[(d.cid == c) & (d.arm == 'adam') & (d.B == 512)].groupby(['lr', 'T']):
            tab.append(dict(cid=c, n=n, m=m, S=S, imp=imp, B=512, lr=lr, T=T, n_runs=len(g), n_excl=int(g.excluded.sum()),
                            At=summ(g.At_logged, rng), At_retained=float(g[~g.excluded].At_logged.mean()),
                            loss_common_median=float(g.loss_common.median()),
                            loss_common_iqr=[float(g.loss_common.quantile(.25)), float(g.loss_common.quantile(.75))],
                            nfunc_mean=float(g.nfunc.mean()), nfunc_min=int(g.nfunc.min()),
                            antipodal_pairs_mean=float(g.antipodal_pairs.mean()), Nss=float(g.Nss.mean()), Ns=float(g.Ns.mean())))
    out['config_table'] = tab
    out['P1_variants'] = p1_variants(d, rng)
    out['C2_runs'] = c2_table(d)
    out['P5'] = p5_audit(rng)
    out['eps'] = eps_audit()
    # width vs ratio using existing configs (all runs)
    hi = d[(d.arm == 'adam') & (d.lr == 0.064) & (d['T'] == 24000) & (d.B == 512)]
    out['width_vs_ratio_existing'] = {c: dict(n=CONFIGS[c][0], m=CONFIGS[c][1], ratio=CONFIGS[c][0] / CONFIGS[c][1],
                                              At=summ(hi[hi.cid == c].At_logged, rng),
                                              antipodal_pairs=float(hi[hi.cid == c].antipodal_pairs.mean())) for c in CIDS}
    json.dump(out, open(f'{OUT}/confirm_audit.json', 'w'), indent=1, default=float)
    v = out['P1_variants']
    print({k: (round(x['stat'], 3), [round(y, 3) for y in x['ci95']]) for k, x in v.items()})
    print(json.dumps({k: out['P5'][k] for k in ['spearman_etaT', 'spearman_eta2T', 'contrast', 'endpoint_0.016_24k', 'gap_at_step250_by_eta']}, indent=1))
    print(json.dumps(out['eps'], indent=0)[:1500])


if __name__ == '__main__':
    main()
