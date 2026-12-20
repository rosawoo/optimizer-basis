"""CONFIRMATORY analysis (plans/CONFIRMATORY.md section 4-5). Pure function of results/confirm/*.jsonl.
Writes results/confirm_analysis.json and prints the verdicts."""
import glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.stats import holm

D = 'results/confirm'
CIDS = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
ETAS = [0.004, 0.016, 0.064]
TS = [1500, 6000, 24000]
RAE_ETAS = [0.001, 0.004, 0.016]
NB = 10000
LSTAR_RAE = 0.051706548593938355  # Paper A tuned.json rae Lstar (secondary matched-loss readout)


def load_all(d=D):
    R = []
    for p in sorted(glob.glob(f'{d}/*.jsonl')):
        R += [json.loads(l) for l in open(p)]
    return R


def key(r):
    arm = r['arm'] + ('_rotH' if r['rot'] else '') + ('_fixed' if r.get('fixed') else '')
    return (r['cid'], arm, r['lr'], r['cfg']['T'], r['cfg']['B'])


def build_cells(R, exclude=True):
    """Returns cells: key -> dict(vals per metric arrays over *included* runs, n_total, n_excl, NA)."""
    raw = {}
    for r in R:
        raw.setdefault(key(r), []).append(r)
    # exclusion references: median final probe loss of eta=0.004 cell, same config(+arm for RAE) and T
    def ref(k):
        cid, arm, lr, T, B = k
        if cid == 'RAE':
            rk = (cid, arm, 0.004, T, 512)
        else:  # L-TMS: Adam neuron-frame 0.004 cell of same config and T (B=2048 arm uses B=512 ref)
            rk = (cid, 'adam', 0.004, T, 512)
        ls = [x['logs'][-1]['loss'] for x in raw[rk]]
        return float(np.median(ls))
    cells = {}
    for k, rs in raw.items():
        thr = 3 * ref(k)
        inc = [x for x in rs if np.isfinite(x['logs'][-1]['loss']) and (x['logs'][-1]['loss'] <= thr or not exclude)]
        cells[k] = dict(runs=inc, n_total=len(rs), n_excl=len(rs) - len(inc),
                        NA=(len(rs) - len(inc)) > 0.25 * len(rs), thr=thr)
    return cells


def vals(cell, m):
    out = []
    for x in cell['runs']:
        v = x[m] if m in x else x['logs'][-1][m]
        out.append(v)
    return np.array(out, float)


def boot(x, rng, nb=NB):
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), (nb, len(x)))].mean(1)


def ci(b):
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def S(x, b):
    return dict(mean=float(np.mean(x)), ci95=ci(b), n=int(len(x)))


def analyze(cells, nb=NB, seed=20261220, nb_a=1000, cids=None):
    CIDS = list(cids or globals()['CIDS'])  # sensitivity analysis may drop C6
    need = len(CIDS) - 1  # '>=5 of 6' (scaled to '>=4 of 5' without C6; plans/DEVIATIONS.md)
    rng = np.random.default_rng(seed)
    out = dict(gates={}, P={}, secondary={}, table={}, excl={})
    A = lambda c, e, T: cells[(c, 'adam', e, T, 512)]
    for k, c in cells.items():
        if c['n_excl']:
            out['excl'][str(k)] = [c['n_excl'], c['n_total'], c['NA']]
    # ---------------- per-config table ----------------
    for c in CIDS:
        row = {}
        for e in ETAS:
            for T in TS:
                cl = A(c, e, T)
                x = vals(cl, 'At'); z = vals(cl, 'z_phi')
                row[f'{e}_{T}'] = dict(At=S(x, boot(x, rng, nb)), z_phi=float(np.nanmean(z)),
                                       loss=float(np.median(vals(cl, 'loss'))), NA=cl['NA'])
        out['table'][c] = row
    # ---------------- gates ----------------
    g1 = {}
    for c in ['C1', 'C2', 'C3']:
        g1[c] = float(np.mean(vals(cells[(c, 'adam_rotH', 0.064, 24000, 512)], 'At')))
    g1['sgdm_C1'] = float(np.mean(vals(cells[('C1', 'sgdm', 3.2, 6000, 512)], 'At')))
    g2 = {c: float(np.mean(vals(cells[(c, 'adam_rotH', 0.064, 24000, 512)], 'At_R'))
                   - np.mean(vals(A(c, 0.064, 24000), 'At'))) for c in ['C1', 'C2', 'C3']}
    out['gates'] = dict(G1=g1, G1_pass=all(abs(v) <= 0.02 for v in g1.values()),
                        G2=g2, G2_pass=all(abs(v) <= 0.03 for v in g2.values()))
    pvals = {}
    # ---------------- P1 ----------------
    hi = {c: vals(A(c, 0.064, 24000), 'At') for c in CIDS}
    lo = {c: vals(A(c, 0.004, 1500), 'At') for c in CIDS}
    bh = {c: boot(hi[c], rng, nb) for c in CIDS}
    bl = {c: boot(lo[c], rng, nb) for c in CIDS}
    stat = np.mean([hi[c].mean() - lo[c].mean() for c in CIDS])
    bstat = np.mean([bh[c] - bl[c] for c in CIDS], 0)
    gen = {}
    for c in CIDS:
        okh = hi[c].mean() >= 0.05 and ci(bh[c])[0] > 0
        okl = lo[c].mean() <= -0.03 and ci(bl[c])[1] < 0
        gen[c] = dict(hi=S(hi[c], bh[c]), lo=S(lo[c], bl[c]), hi_ok=bool(okh), lo_ok=bool(okl),
                      NA=bool(A(c, 0.064, 24000)['NA'] or A(c, 0.004, 1500)['NA']),
                      ok=bool(okh and okl and not (A(c, 0.064, 24000)['NA'] or A(c, 0.004, 1500)['NA'])))
    ngen = sum(v['ok'] for v in gen.values())
    pvals['P1'] = float((bstat <= 0).mean())
    out['P']['P1'] = dict(stat=float(stat), ci95=ci(bstat), n_per_cell=[int(len(hi[c])) for c in CIDS],
                          point_ok=bool(stat >= 0.10 and ci(bstat)[0] > 0), gen=gen, n_gen=int(ngen),
                          gen_ok=bool(ngen >= need))
    # ---------------- P2 ----------------
    pts = []  # (cfg idx, eta, T, At, seed)
    for i, c in enumerate(CIDS):
        for e in ETAS:
            for T in TS:
                for x in A(c, e, T)['runs']:
                    pts.append((i, e, T, x['logs'][-1]['At'], x['seed']))
    pts = np.array(pts)
    AG = np.round(np.arange(0.5, 3.5 + 1e-9, 0.025), 3)

    def sse_tab(P):
        """SSE of a per-config cubic in x = a ln(eta) + ln(T), for every a in AG. Returns (nA,)."""
        x = AG[:, None] * np.log(P[:, 1])[None] + np.log(P[:, 2])[None]  # (nA, N)
        x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)    # affine reparam: same fit
        X = np.stack([x ** 3, x ** 2, x, np.ones_like(x)], 2)          # (nA, N, 4)
        y = P[:, 3]
        coef = np.linalg.solve(X.transpose(0, 2, 1) @ X, (X.transpose(0, 2, 1) @ y)[..., None])[..., 0]
        return ((np.einsum("anj,aj->an", X, coef) - y) ** 2).sum(1)

    def ahat(P, per_cfg=False):
        tab = np.array([sse_tab(P[P[:, 0] == i]) for i in range(len(CIDS))])  # (6, nA)
        if per_cfg:
            return [float(AG[np.argmin(t)]) for t in tab]
        return float(AG[np.argmin(tab.sum(0))])

    a0 = ahat(pts)
    seeds = np.unique(pts[:, 4])
    brng = np.random.default_rng(seed + 1)
    ba = []
    for _ in range(nb_a):
        s = brng.choice(seeds, len(seeds))
        ba.append(ahat(np.concatenate([pts[pts[:, 4] == q] for q in s])))
    ba = np.array(ba)
    pvals['P2'] = float((ba <= 1).mean())
    per = ahat(pts, per_cfg=True)
    # matched pairs: eta^2T-matched vs eta T-matched
    e2 = [((0.004, 24000), (0.016, 1500)), ((0.016, 24000), (0.064, 1500))]
    e1 = [((0.004, 24000), (0.016, 6000)), ((0.016, 24000), (0.064, 6000))]

    def pairdiff(pairs):
        d, bd = [], []
        for c in CIDS:
            for (p, q) in pairs:
                x, y = vals(A(c, *p), 'At'), vals(A(c, *q), 'At')
                d.append(abs(x.mean() - y.mean())); bd.append(np.abs(boot(x, rng, nb) - boot(y, rng, nb)))
        return float(np.mean(d)), np.mean(bd, 0)
    d1, bd1 = pairdiff(e1)
    d2, bd2 = pairdiff(e2)
    out['P']['P2'] = dict(a_hat=a0, ci95=ci(ba), per_cfg=dict(zip(CIDS, per)),
                          point_ok=bool(1.4 <= a0 <= 2.6 and ci(ba)[0] > 1.25),
                          per_cfg_ok=bool(sum(1.25 <= a <= 3 for a in per) >= need),
                          etaT_matched_absdiff=d1, eta2T_matched_absdiff=d2,
                          pair_diff=dict(mean=d1 - d2, ci95=ci(bd1 - bd2)),
                          pair_ok=bool(d1 > d2 and ci(bd1 - bd2)[0] > 0), n_runs=int(len(pts)))
    # ---------------- P3 ----------------
    sp = {}
    for c in CIDS:
        xs, ys = [], []
        for e in ETAS:
            for T in TS:
                xs.append(np.log(e * e * T)); ys.append(np.nanmean(vals(A(c, e, T), 'z_phi')))
        sp[c] = float(spearmanr(xs, ys)[0])
    zh = {c: vals(A(c, 0.064, 24000), 'z_phi') for c in CIDS}
    bz = np.mean([boot(zh[c], rng, nb) for c in CIDS], 0)
    zm = float(np.mean([zh[c].mean() for c in CIDS]))
    pvals['P3'] = float((bz >= 0).mean())
    nsp = sum(v <= -0.6 for v in sp.values())
    out['P']['P3'] = dict(spearman=sp, n_spearman_ok=int(nsp), spearman_ok=bool(nsp >= need),
                          z_hi=dict(mean=zm, ci95=ci(bz)), z_hi_per_cfg={c: float(zh[c].mean()) for c in CIDS},
                          pooled_ok=bool(zm < 0 and ci(bz)[1] < 0))
    # ---------------- P4 ----------------
    fx = cells[('C1', 'adam_fixed', 0.064, 6000, 2048)]; fr = cells[('C1', 'adam', 0.064, 6000, 2048)]
    xf, xr = vals(fx, 'At'), vals(fr, 'At')
    bf, br = boot(xf, rng, nb), boot(xr, rng, nb)
    dd = bf - br
    pvals['P4'] = float((dd >= 0).mean())
    out['P']['P4'] = dict(fixed=S(xf, bf), fresh=S(xr, br), diff=dict(mean=float(xf.mean() - xr.mean()), ci95=ci(dd)),
                          NA=bool(fx['NA'] or fr['NA']),
                          diff_ok=bool(xf.mean() - xr.mean() <= -0.04 and ci(dd)[1] < 0),
                          fixed_ok=bool(xf.mean() <= 0.01),
                          loss_fixed=float(np.median(vals(fx, 'loss'))), loss_fresh=float(np.median(vals(fr, 'loss'))))
    # ---------------- P5 ----------------
    gap, bgap, gtab, ml = {}, {}, {}, {}
    for e in RAE_ETAS:
        for T in TS:
            a_, r_ = cells[('RAE', 'adam', e, T, 512)], cells[('RAE', 'adam_rotH', e, T, 512)]
            xa, xr_ = vals(a_, 'MS'), vals(r_, 'MS')
            xa, xr_ = xa[np.isfinite(xa)], xr_[np.isfinite(xr_)]
            bgap[(e, T)] = boot(xa, rng, nb) - boot(xr_, rng, nb)
            gap[(e, T)] = float(xa.mean() - xr_.mean())
            # secondary: matched-loss MS
            def mlv(cell):
                o = []
                for x in cell['runs']:
                    for l in x['logs']:
                        if np.isfinite(l['loss']) and l['loss'] <= LSTAR_RAE:
                            o.append(l['MS']); break
                return o
            ma, mr = mlv(a_), mlv(r_)
            ml[f'{e}_{T}'] = dict(gap=float(np.nanmean(ma) - np.nanmean(mr)) if ma and mr else None,
                                  n=[len(ma), len(mr)])
            gtab[f'{e}_{T}'] = dict(gap=dict(mean=gap[(e, T)], ci95=ci(bgap[(e, T)]), n=[len(xa), len(xr_)]),
                                    MS_adam=float(xa.mean()), MS_rotH=float(xr_.mean()),
                                    NA=bool(a_['NA'] or r_['NA']))
    rho5 = float(spearmanr([np.log(e * e * T) for (e, T) in gap], list(gap.values()))[0])
    b5 = bgap[(0.016, 24000)] - bgap[(0.001, 1500)]
    pvals['P5'] = float((b5 <= 0).mean())
    out['P']['P5'] = dict(cells=gtab, spearman=rho5, matched_loss_secondary=ml,
                          low_ok=bool(gap[(0.001, 1500)] <= -0.02 and ci(bgap[(0.001, 1500)])[1] < 0),
                          high_ok=bool(gap[(0.016, 24000)] >= -0.01), spearman_ok=bool(rho5 >= 0.7),
                          contrast=dict(mean=gap[(0.016, 24000)] - gap[(0.001, 1500)], ci95=ci(b5)),
                          NA=any(v['NA'] for v in gtab.values()))
    # ---------------- Holm + verdicts ----------------
    # pre-registered: 'Any test that needs an NA cell counts as failed'
    ltms_grid = [(c, 'adam', e, T, 512) for c in CIDS for e in ETAS for T in TS]
    need = {'P1': [(c, 'adam', e, T, 512) for c in CIDS for (e, T) in [(0.064, 24000), (0.004, 1500)]],
            'P2': ltms_grid, 'P3': ltms_grid,
            'P4': [('C1', 'adam_fixed', 0.064, 6000, 2048), ('C1', 'adam', 0.064, 6000, 2048)],
            'P5': [('RAE', a, e, T, 512) for a in ('adam', 'adam_rotH') for e in RAE_ETAS for T in TS]}
    for k in pvals:
        na = [str(x) for x in need[k] if cells[x]['NA']]
        out['P'][k]['NA_cells'] = na
        if na:
            pvals[k] = 1.0  # counts as failed; enters Holm as p = 1
    gate_cells = [(c, a, 0.064, 24000, 512) for c in ['C1', 'C2', 'C3'] for a in ('adam', 'adam_rotH')] + \
                 [('C1', 'sgdm', 3.2, 6000, 512)]
    out['gates']['NA_cells'] = [str(x) for x in gate_cells if cells[x]['NA']]
    adj = holm(pvals)
    for k in pvals:
        out['P'][k]['p'] = pvals[k]; out['P'][k]['p_holm'] = adj[k]
    out['verdict'] = verdicts(out)
    # ---------------- secondary ----------------
    s1 = vals(A('C2', 0.064, 24000), 'At')
    allA, allz = [], []
    for c in CIDS:
        for e in ETAS:
            for T in TS:
                for x in A(c, e, T)['runs']:
                    if np.isfinite(x['z_phi']):
                        allA.append(x['logs'][-1]['At']); allz.append(-x['z_phi'])
    sgn = lambda c: [int(np.sign(np.nan_to_num(out['table'][c][f'{e}_{T}']['At']['mean']))) for e in ETAS for T in TS]
    s4 = abs(gap[(0.004, 24000)] - gap[(0.016, 1500)])
    out['secondary'] = dict(
        S1=dict(At=float(s1.mean()), ok=bool(s1.mean() >= 0.3)),
        S2=dict(spearman=float(spearmanr(allA, allz)[0]), n=len(allA), ok=bool(spearmanr(allA, allz)[0] >= 0.5)),
        S3=dict(sign_agree_C5_vs_C1=int(np.sum(np.array(sgn('C5')) == np.array(sgn('C1')))),
                sign_agree_C6_vs_C2=int(np.sum(np.array(sgn('C6')) == np.array(sgn('C2')))) if 'C6' in CIDS else None,
                signs={c: sgn(c) for c in CIDS}, of=9),
        S4=dict(absdiff=float(s4), ok=bool(s4 <= 0.015)))
    return out


def verdicts(out):
    """CONFIRMED: every pre-registered condition met and Holm-adjusted p < 0.05.
    REFUTED: a pre-registered point/threshold condition fails.
    INCONCLUSIVE: all point conditions met but a CI / Holm significance condition fails.
    A needed NA cell counts as failed (REFUTED for kill-criterion purposes, flagged NA)."""
    P, V = out['P'], {}
    V0 = _verdicts_raw(P)
    for k in P:
        V[k] = 'FAILED (NA cell; counts as refuted)' if P[k].get('NA_cells') else V0[k]
    return V


def _verdicts_raw(P):
    V = {}
    sig = lambda k: P[k]['p_holm'] < 0.05
    p1 = P['P1']
    pt1 = p1['stat'] >= 0.10
    V['P1'] = ('CONFIRMED' if p1['point_ok'] and p1['gen_ok'] and sig('P1') else
               'REFUTED' if (not pt1 or not p1['gen_ok']) else 'INCONCLUSIVE')
    p2 = P['P2']
    V['P2'] = ('CONFIRMED' if p2['point_ok'] and sig('P2') else
               'REFUTED' if not (1.4 <= p2['a_hat'] <= 2.6) or p2['ci95'][0] <= 1.25 else 'INCONCLUSIVE')
    # note: plan defines CI lower bound <= 1.25 as a kill => treated as REFUTED
    p3 = P['P3']
    V['P3'] = ('CONFIRMED' if p3['spearman_ok'] and p3['pooled_ok'] and sig('P3') else
               'REFUTED' if not p3['spearman_ok'] or p3['z_hi']['mean'] >= 0 else 'INCONCLUSIVE')
    p4 = P['P4']
    pt4 = p4['diff']['mean'] <= -0.04 and p4['fixed_ok'] and not p4['NA']
    V['P4'] = ('CONFIRMED' if p4['diff_ok'] and p4['fixed_ok'] and not p4['NA'] and sig('P4') else
               'REFUTED' if not pt4 else 'INCONCLUSIVE')
    p5 = P['P5']
    c5 = P['P5']['cells']
    pt5 = (c5['0.001_1500']['gap']['mean'] <= -0.02 and p5['high_ok'] and p5['spearman_ok'] and not p5['NA'])
    V['P5'] = ('CONFIRMED' if p5['low_ok'] and pt5 and sig('P5') else 'REFUTED' if not pt5 else 'INCONCLUSIVE')
    return V


def main():
    cells = build_cells(load_all())
    out = analyze(cells)
    sens = analyze(cells, cids=CIDS[:5])
    out['sensitivity_noC6'] = dict(verdict=sens['verdict'], P={k: {kk: vv for kk, vv in v.items() if kk not in ('gen', 'cells', 'matched_loss_secondary')} for k, v in sens['P'].items() if k in ('P1', 'P2', 'P3')})
    # NON-BINDING descriptive variant: no exclusion rule at all (all 12 runs per cell)
    allc = analyze(build_cells(load_all(), exclude=False))
    keep = lambda P: {k: {kk: vv for kk, vv in v.items() if kk not in ('gen', 'cells', 'matched_loss_secondary')} for k, v in P.items()}
    out['descriptive_no_exclusion'] = dict(verdict=allc['verdict'], gates=allc['gates'], P=keep(allc['P']),
                                           gen={c: dict(ok=g['ok'], hi=g['hi']['mean'], lo=g['lo']['mean']) for c, g in allc['P']['P1']['gen'].items()})
    json.dump(out, open('results/confirm_analysis.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(gates=out['gates'], verdict=out['verdict'],
                          p={k: (v['p'], v['p_holm']) for k, v in out['P'].items()}, sens=out['sensitivity_noC6']['verdict'], noexcl=out['descriptive_no_exclusion']['verdict'], na=[(k, v['NA_cells']) for k, v in out['P'].items()]), indent=1))
    return out


if __name__ == '__main__':
    main()
