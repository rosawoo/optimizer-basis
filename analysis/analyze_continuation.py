"""Analysis of the tangent-removal continuation study (plans/PROTOCOL_v4.md).
Usage: python analysis/analyze_continuation.py {pilot|final}
Outputs results/continuation_{phase}/slots.csv (every slot x snapshot), copies.csv (endpoint per copy),
seeds.csv (per checkpoint, copy-averaged), analysis.json (primary and secondary contrasts).

Definitions (all relative quantities use the slot's own continuation step 0 as reference):
  A        normalised localisation (FL - f(m)) / (1 - f(m)) with the exact f(m), represented set re-evaluated
           at each snapshot (norm rule); A_fixed uses the represented set at step 0.
  dA       A(T) - A(0) for one copy.
  pred     ||yhat_t - yhat_0||_F / ||yhat_0||_F over the common probe (16,384 samples, Generator(424242)).
  predmax  max over probe samples of max_i |yhat_t(x)_i - yhat_0(x)_i| (absolute; inputs lie in [0, 1]).
  gram     ||G_t - G_0||_F / ||G_0||_F with G = W^T W.     bias  ||b_t - b_0|| / ||b_0||.
  procres  min_Q ||W_t - Q W_0||_F / ||W_0||_F.              raw   ||W_t - W_0||_F / ||W_0||_F.
  rotpart  A(Q* W_0) - A(W_0) with Q* the Procrustes rotation; remainder = dA - rotpart.
  perfeat  per-feature mean squared error on the probe (vector of n); worst = max over features.
  nfunc    features with xhat_i(e_i) >= 0.5 (unit input, c = 1).
Primary contrast per checkpoint: mean over the 4 Haar copies of [dA(adam) - dA(tanrm_n)], each copy paired by
its rotation; unit = checkpoint seed; one-sided paired t-test, Holm over configurations; seed bootstrap.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from scipy import stats
from analysis.audit.geometry import f_exact

CONF = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
SESOI = {'C2': 0.05, 'C1': 0.01, 'C6': 0.05}
MARGIN_PRED = 0.02     # stability margin: |pred(tanrm_n) - pred(adam)| (90% CI) within +-0.02
NB = 10000


def fl_np(W, rep):
    W2 = W ** 2
    return float((W2.max(0) / np.maximum(W2.sum(0), 1e-300))[rep].mean())


def rep_of(W):
    nr = np.linalg.norm(W, axis=0)
    return nr > 0.5 * nr.max()


def A_of(W, rep=None):
    f = f_exact(W.shape[0])
    return (fl_np(W, rep_of(W) if rep is None else rep) - f) / (1 - f)


def boot(x, rng, nb=NB):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], [float(np.percentile(b, 5)), float(np.percentile(b, 95))]


def summarize(x, rng):
    x = np.asarray(x, float)
    c95, c90 = boot(x, rng)
    t = stats.ttest_1samp(x, 0.0, alternative='greater') if len(x) > 1 and x.std() > 0 else None
    sgn = int((x > 0).sum())
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else np.nan, n=len(x), ci95=c95, ci90=c90,
                p_t_greater=float(t.pvalue) if t is not None else np.nan, n_pos=sgn,
                p_signflip_exact=float(stats.binomtest(sgn, len(x), 0.5, alternative='greater').pvalue) if len(x) else np.nan)


def read_one(p):
    probe = {}
    rows, cop = [], []
    Z = np.load(p)
    cid = str(Z['cid'])
    n, m, S, imp = CONF[cid]
    if cid not in probe:
        g = np.random.default_rng(424242)
        probe[cid] = g.random((n, 16384)) * (g.random((n, 16384)) > S)
    x = probe[cid]
    iw = imp ** np.arange(n)
    Wt, bt, ts = Z['W'].astype(np.float64), Z['b'].astype(np.float64), Z['t']
    arms, rots, seeds = Z['arm'], Z['rot'], Z['seed']
    accT = {k[4:]: Z[k][-1] for k in Z.files if k.startswith('acc_')}
    for k in range(len(arms)):
        W0, b0 = Wt[0, k], bt[0, k]
        rep0 = rep_of(W0)
        y0 = np.maximum(W0.T @ (W0 @ x) + b0, 0)
        G0 = W0.T @ W0
        A0 = A_of(W0)
        for i, t in enumerate(ts):
            W, b = Wt[i, k], bt[i, k]
            y = np.maximum(W.T @ (W @ x) + b, 0)
            G = W.T @ W
            U, _, Vh = np.linalg.svd(W @ W0.T)
            Qs = U @ Vh
            pf = ((y - x) ** 2).mean(1)
            r = dict(cid=cid, seed=int(seeds[k]), arm=str(arms[k]), copy=int(rots[k]), t=int(t),
                     A=A_of(W), A_fixed=A_of(W, rep0), loss=float((iw * pf).sum()), worst_feat=float(pf.max()),
                     nfunc=int((np.maximum(np.diag(G) + b.ravel(), 0) >= 0.5).sum()), nrep=int(rep_of(W).sum()),
                     pred=float(np.linalg.norm(y - y0) / np.linalg.norm(y0)), predmax=float(np.abs(y - y0).max()),
                     gram=float(np.linalg.norm(G - G0) / np.linalg.norm(G0)),
                     bias=float(np.linalg.norm(b - b0) / max(np.linalg.norm(b0), 1e-12)),
                     raw=float(np.linalg.norm(W - W0) / np.linalg.norm(W0)),
                     procres=float(np.linalg.norm(W - Qs @ W0) / np.linalg.norm(W0)),
                     rotpart=A_of(Qs @ W0) - A0)
            rows.append(r)
        last = rows[-1]
        f = f_exact(m)
        c = dict(last, dA=last['A'] - A0, dA_fixed=last['A_fixed'] - A_of(W0, rep0), A0=A0,
                 remainder=last['A'] - A0 - last['rotpart'],
                 cum_rot=accT['rot'][k] / (1 - f), cum_geom=accT['geom'][k] / (1 - f),
                 cum_rot_rev=accT['rot_r'][k] / (1 - f), cum_geom_rev=accT['geom_r'][k] / (1 - f),
                 absdis=accT['absdis'][k] / (1 - f), frac_rep_change=accT['nrepchg'][k] / ts[-1],
                 frac_arg_change=accT['nargchg'][k] / ts[-1], path_len=accT['len'][k], path_sq=accT['lensq'][k],
                 tan_frac_applied=accT['tsq'][k] / max(accT['lensq'][k], 1e-300),
                 tan_frac_proposed=accT['tsq_prop'][k] / max(accT['sq_prop'][k], 1e-300))
        for wi in range(3):
            c[f'w{wi}_rot'] = Z[f'w{wi}_rot'][k] / (1 - f)
            c[f'w{wi}_geom'] = Z[f'w{wi}_geom'][k] / (1 - f)
            c[f'w{wi}_tfrac'] = Z[f'w{wi}_tsq'][k] / max(Z[f'w{wi}_sq'][k], 1e-300)
        c['first10_rot'] = Z['first_rot'][:10, k].sum() / (1 - f)
        c['first10_tfrac'] = float(np.mean(Z['first_tfrac'][:10, k]))
        cop.append(c)
    print('read', p, flush=True)
    return rows, cop


def main(phase):
    D = f'results/continuation_{phase}'
    probe = {}
    rows, cop = [], []
    import multiprocessing as mp
    with mp.get_context('fork').Pool(int(os.environ.get('NPROC', 3))) as pool:
        res = pool.map(read_one, sorted(glob.glob(f'{D}/C*__s*.npz')))
    for r_, c_ in res:
        rows += r_
        cop += c_
    s = pd.DataFrame(rows)
    s.to_csv(f'{D}/slots.csv', index=False)
    c = pd.DataFrame(cop)
    c.to_csv(f'{D}/copies.csv', index=False)
    rng = np.random.default_rng(2027)
    H = c[c['copy'] > 0]
    metrics = ['dA', 'dA_fixed', 'loss', 'worst_feat', 'nfunc', 'pred', 'predmax', 'gram', 'bias', 'procres', 'raw', 'rotpart',
               'remainder', 'cum_rot', 'cum_geom', 'cum_rot_rev', 'cum_geom_rev', 'absdis', 'frac_rep_change',
               'frac_arg_change', 'path_len', 'path_sq', 'tan_frac_applied', 'tan_frac_proposed', 'w0_rot', 'w0_geom', 'w1_rot',
               'w1_geom', 'w2_rot', 'w2_geom', 'w0_tfrac', 'w1_tfrac', 'w2_tfrac', 'first10_rot', 'first10_tfrac']
    seedtab = H.groupby(['cid', 'arm', 'seed'])[metrics].mean().reset_index()
    seedtab.to_csv(f'{D}/seeds.csv', index=False)
    out = dict(primary={}, arms={}, contrasts={}, unrotated={}, copies_check={})
    pvals = {}
    for cid, g in H.groupby('cid'):
        pv = g.pivot_table(index=['seed', 'copy'], columns='arm', values='dA')
        diff = (pv['adam'] - pv['tanrm_n']).groupby('seed').mean()
        sm = summarize(diff.values, rng)
        adam_rise = pv['adam'].groupby('seed').mean()
        sm['adam_rise'] = summarize(adam_rise.values, rng)
        sm['share_removed'] = float(diff.mean() / adam_rise.mean())
        sm['copies_adam_gt_tanrm_n'] = int(((pv['adam'] - pv['tanrm_n']) > 0).sum())
        sm['copies'] = int(len(pv))
        # stability: prediction drift difference (tanrm_n - adam), 90% CI within +-margin
        pp = g.pivot_table(index=['seed', 'copy'], columns='arm', values='pred')
        dpred = (pp['tanrm_n'] - pp['adam']).groupby('seed').mean()
        sp = summarize(dpred.values, rng)
        sm['pred_diff_tanrm_n_minus_adam'] = sp
        sm['pred_equivalent_within_margin'] = bool(-MARGIN_PRED < sp['ci90'][0] and sp['ci90'][1] < MARGIN_PRED)
        out['primary'][cid] = sm
        pvals[cid] = sm['p_t_greater']
        out['arms'][cid] = {a: {k: summarize(x[k].values, rng)['mean'] if k not in ('dA', 'pred', 'gram', 'procres', 'loss', 'nfunc', 'predmax', 'path_len')
                                else dict(mean=float(x[k].mean()), ci95=boot(x[k].values, rng)[0])
                                for k in metrics}
                            for a, x in seedtab[seedtab.cid == cid].groupby('arm')}
        out['contrasts'][cid] = {}
        for a in ['tanrm', 'proc', 'proc_m', 'scalv', 'scalv_n', 'b1zero', 'sgdm']:
            if a in pv:
                dd = (pv['adam'] - pv[a]).groupby('seed').mean()
                out['contrasts'][cid][f'adam_minus_{a}'] = summarize(dd.values, rng)
        u = c[(c['copy'] == 0) & (c.cid == cid)]
        out['unrotated'][cid] = {a: dict(dA=float(x.dA.mean()), pred=float(x.pred.mean())) for a, x in u.groupby('arm')}
    # Holm over configurations present
    ks = sorted(pvals, key=lambda k: pvals[k])
    run = 0.0
    for i, k in enumerate(ks):
        adj = min(1.0, max(run, (len(ks) - i) * pvals[k]))
        run = adj
        pm = out['primary'][k]
        pm['p_holm'] = adj
        pm['sesoi'] = SESOI[k]
        pm['verdict'] = ('tangent removal reduces localization by more than the SESOI'
                         if adj < 0.05 and pm['ci95'][0] > SESOI[k] else
                         'reduction detected, but CI not above SESOI' if adj < 0.05 and pm['ci95'][0] > 0 else
                         'no detected reduction')
    json.dump(out, open(f'{D}/analysis.json', 'w'), indent=1, default=float)
    for cid, pm in out['primary'].items():
        print(cid, 'diff %.4f %s sd %.4f holm %.2g | adam rise %.4f | share %.2f | pred diff %.4f %s equiv=%s | %s' % (
            pm['mean'], pm['ci95'], pm['sd'], pm.get('p_holm', np.nan), pm['adam_rise']['mean'], pm['share_removed'],
            pm['pred_diff_tanrm_n_minus_adam']['mean'], pm['pred_diff_tanrm_n_minus_adam']['ci90'],
            pm['pred_equivalent_within_margin'], pm.get('verdict')))
        for a, v in out['arms'][cid].items():
            print('   %-8s dA %.4f pred %.4f gram %.4f procres %.4f loss %.5f nfunc %.1f len %.2f tanfrac %.4f/%.4f rot %.3f geom %.3f' % (
                a, v['dA']['mean'], v['pred']['mean'], v['gram']['mean'], v['procres']['mean'], v['loss']['mean'],
                v['nfunc']['mean'], v['path_len']['mean'], v['tan_frac_applied'], v['tan_frac_proposed'], v['cum_rot'], v['cum_geom']))


if __name__ == '__main__':
    main(sys.argv[1])
