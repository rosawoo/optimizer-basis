"""Analysis for protocol v4.1. Usage: python analysis/analyze_v41.py {pilot|final}
Writes results/v41_{phase}/{copies.csv, seeds.csv, traj.csv, analysis.json}.

Per Haar copy k of checkpoint s (arms share the start W0 = Q_k W*):
  dA        change in A~ over 12k steps (exact f(m), represented set re-evaluated)
  dA_replay change in A~ of the exact replay Z of the adam arm (adam slots only)
Direct comparisons with the adam arm of the same copy at 12k (probe: 16,384 samples, default_rng(424242)):
  pair      ||Y_arm - Y_adam||_F / ||Y_0||_F           (prediction disagreement)
  gram_pair ||G_arm - G_adam||_F / ||G_0||_F
  cosdisp   cos(Y_arm - Y_0, Y_adam - Y_0)              (direction of prediction displacement)
  feat_max  max_i |yhat_arm(e_i)_i - yhat_adam(e_i)_i|  (per-feature reconstruction, unit input)
  coact     ||Yc_arm - Yc_adam||_F / ||Yc_0||_F on all pairs e_i + e_j (feature co-activation inputs)
  pred      ||Y_arm - Y_0||_F / ||Y_0||_F                (own drift, as in v4)
Checkpoint seed = unit: copy values are averaged within checkpoint before any bootstrap (10,000 resamples)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from scipy import stats
from analysis.audit.geometry import f_exact

CONF = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
SESOI = {'C2': 0.05, 'C1': 0.01, 'C6': 0.05}
NB = 10000


def A_of(W, m):
    nr = np.linalg.norm(W, axis=0)
    rep = nr > 0.5 * nr.max()
    W2 = W ** 2
    f = f_exact(m)
    return ((W2.max(0) / np.maximum(W2.sum(0), 1e-300))[rep].mean() - f) / (1 - f)


def fwd(W, b, x):
    return np.maximum(W.T @ (W @ x) + b, 0)


def read_one(p):
    Z = np.load(p)
    cid = str(Z['cid'])
    n, m, S, imp = CONF[cid]
    g = np.random.default_rng(424242)
    x = g.random((n, 16384)) * (g.random((n, 16384)) > S)
    E = np.eye(n)
    iu = np.triu_indices(n, 1)
    Xc = E[:, iu[0]] + E[:, iu[1]]
    iw = imp ** np.arange(n)
    W, B, ZZ, ts = Z['W'].astype(np.float64), Z['b'].astype(np.float64), Z['Z'].astype(np.float64), Z['t']
    arms, rots, seeds = list(Z['arm']), Z['rot'], Z['seed']
    acc = {k[4:]: Z[k][-1] for k in Z.files if k.startswith('acc_')}
    ref = {int(rots[k]): k for k in range(len(arms)) if arms[k] == 'adam'}
    rows, traj = [], []
    for k, a in enumerate(arms):
        r0 = int(rots[k]); ka = ref[r0]
        W0, b0, WT, bT = W[0, k], B[0, k], W[-1, k], B[-1, k]
        WA, bA = W[-1, ka], B[-1, ka]
        y0, yT, yA = fwd(W0, b0, x), fwd(WT, bT, x), fwd(WA, bA, x)
        c0, cT, cA = fwd(W0, b0, Xc), fwd(WT, bT, Xc), fwd(WA, bA, Xc)
        fT, fA = np.diag(fwd(WT, bT, E)), np.diag(fwd(WA, bA, E))
        G0, GT, GA = W0.T @ W0, WT.T @ WT, WA.T @ WA
        dT, dA_ = (yT - y0).ravel(), (yA - y0).ravel()
        A0 = A_of(W0, m)
        r = dict(cid=cid, seed=int(seeds[k]), arm=a, copy=r0, A0=A0, dA=A_of(WT, m) - A0,
                 pred=np.linalg.norm(yT - y0) / np.linalg.norm(y0),
                 pair=np.linalg.norm(yT - yA) / np.linalg.norm(y0),
                 gram_pair=np.linalg.norm(GT - GA) / np.linalg.norm(G0),
                 cosdisp=float(dT @ dA_ / max(np.linalg.norm(dT) * np.linalg.norm(dA_), 1e-300)),
                 feat_max=float(np.abs(fT - fA).max()),
                 coact=np.linalg.norm(cT - cA) / np.linalg.norm(c0),
                 loss=float((iw * ((yT - x) ** 2).mean(1)).sum()),
                 nfunc=int((np.maximum(np.diag(GT) + bT.ravel(), 0) >= 0.5).sum()),
                 path_len=float(acc['len'][k]), tfrac_applied=float(acc['tsq'][k] / acc['lensq'][k]),
                 tfrac_proposed=float(acc['tsq_prop'][k] / acc['sq_prop'][k]))
        if a == 'adam':
            ZT = ZZ[-1, k]
            r['dA_replay'] = A_of(ZT, m) - A0
            r['replay_pair'] = np.linalg.norm(fwd(ZT, bT, x) - yT) / np.linalg.norm(y0)
            r['replay_gram'] = np.linalg.norm(ZT.T @ ZT - GT) / np.linalg.norm(G0)
            for i, t in enumerate(ts):
                traj.append(dict(cid=cid, seed=int(seeds[k]), copy=r0, t=int(t), arm='replay', A=A_of(ZZ[i, k], m)))
        for i, t in enumerate(ts):
            traj.append(dict(cid=cid, seed=int(seeds[k]), copy=r0, t=int(t), arm=a, A=A_of(W[i, k], m)))
        rows.append(r)
    print('read', p, flush=True)
    return rows, traj


def summ(x, rng):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    t = stats.ttest_1samp(x, 0, alternative='greater') if len(x) > 1 else None
    npos = int((x > 0).sum())
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=len(x),
                ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
                p_t_greater=float(t.pvalue) if t is not None else None, n_pos=npos,
                p_sign_greater=float(stats.binomtest(npos, len(x), 0.5, alternative='greater').pvalue),
                p_sign_less=float(stats.binomtest(npos, len(x), 0.5, alternative='less').pvalue))


def main(phase):
    import multiprocessing as mp
    D = f'results/v41_{phase}'
    with mp.get_context('fork').Pool(int(os.environ.get('NPROC', 3))) as pool:
        res = pool.map(read_one, sorted(glob.glob(f'{D}/C*__s*.npz')))
    c = pd.DataFrame([r for rr, _ in res for r in rr]); c.to_csv(f'{D}/copies.csv', index=False)
    pd.DataFrame([r for _, tt in res for r in tt]).to_csv(f'{D}/traj.csv', index=False)
    mets = ['dA', 'pred', 'pair', 'gram_pair', 'cosdisp', 'feat_max', 'coact', 'loss', 'nfunc', 'path_len',
            'tfrac_applied', 'tfrac_proposed', 'dA_replay', 'replay_pair', 'replay_gram']
    s = c.groupby(['cid', 'arm', 'seed'])[[m_ for m_ in mets if m_ in c]].mean().reset_index()
    s.to_csv(f'{D}/seeds.csv', index=False)
    rng = np.random.default_rng(2028)
    out = dict(primary={}, functional={}, arms={}, replay={}, secondary={})
    pv, pf = {}, {}
    for cid, g in s.groupby('cid'):
        P = g.pivot(index='seed', columns='arm')
        prim = P['dA']['adam'] - P['dA']['tanrm_n']
        out['primary'][cid] = summ(prim.values, rng)
        out['primary'][cid]['copies_pos'] = int(((c[(c.cid == cid) & (c.arm == 'adam')].set_index(['seed', 'copy']).dA
                                                 - c[(c.cid == cid) & (c.arm == 'tanrm_n')].set_index(['seed', 'copy']).dA) > 0).sum())
        pv[cid] = out['primary'][cid]['p_t_greater']
        F = P['pair']['tanrm_n'] - P['pair']['adam_alt']
        out['functional'][cid] = dict(diff=summ(F.values, rng), pair_tanrm=summ(P['pair']['tanrm_n'].values, rng),
                                      pair_alt=summ(P['pair']['adam_alt'].values, rng),
                                      pair_sgdm=summ(P['pair']['sgdm'].values, rng),
                                      ratio_of_means=float(P['pair']['tanrm_n'].mean() / P['pair']['adam_alt'].mean()),
                                      gram_tanrm=float(P['gram_pair']['tanrm_n'].mean()), gram_alt=float(P['gram_pair']['adam_alt'].mean()),
                                      coact_tanrm=float(P['coact']['tanrm_n'].mean()), coact_alt=float(P['coact']['adam_alt'].mean()),
                                      feat_tanrm=float(P['feat_max']['tanrm_n'].mean()), feat_alt=float(P['feat_max']['adam_alt'].mean()),
                                      cos_tanrm=float(P['cosdisp']['tanrm_n'].mean()), cos_alt=float(P['cosdisp']['adam_alt'].mean()))
        pf[cid] = stats.ttest_1samp(F.values, 0, alternative='less').pvalue
        out['functional'][cid]['p_t_less'] = float(pf[cid])
        out['arms'][cid] = {a: {m_: float(P[m_][a].mean()) for m_ in ['dA', 'pred', 'pair', 'gram_pair', 'loss', 'nfunc', 'path_len', 'tfrac_applied']}
                            for a in P['dA'].columns}
        out['replay'][cid] = dict(dA_adam=summ(P['dA']['adam'].values, rng), dA_replay=summ(P['dA_replay']['adam'].values, rng),
                                  max_pair=float(c[(c.cid == cid) & (c.arm == 'adam')].replay_pair.max()),
                                  max_gram=float(c[(c.cid == cid) & (c.arm == 'adam')].replay_gram.max()))
        out['secondary'][cid] = dict(rev_dA=summ(P['dA']['tanrev_n'].values, rng),
                                     rand_minus_rm=summ((P['dA']['tanrand_n'] - P['dA']['tanrm_n']).values, rng),
                                     alt_minus_adam=summ((P['dA']['adam_alt'] - P['dA']['adam']).values, rng))
    for fam, pvals, key in [('primary', pv, 'p_holm'), ('functional', pf, 'p_holm')]:
        ks = sorted(pvals, key=pvals.get)
        run = 0
        for i, k in enumerate(ks):
            run = max(run, min(1.0, (len(ks) - i) * pvals[k]))
            out[fam][k][key] = run
    for cid, pm in out['primary'].items():
        lo = pm['ci95'][0]
        pm['verdict'] = ('tangent removal reduces localization by more than the SESOI' if pm['p_holm'] < 0.05 and lo > SESOI[cid]
                         else 'reduction detected, below or overlapping the SESOI' if pm['p_holm'] < 0.05 and lo > 0
                         else 'no detected reduction')
        fm = out['functional'][cid]
        fm['verdict'] = ('removal changes predictions less than resampling the minibatch stream'
                         if fm['p_holm'] < 0.05 and fm['diff']['ci95'][1] < 0 else 'not shown')
    json.dump(out, open(f'{D}/analysis.json', 'w'), indent=1)
    for cid in out['primary']:
        pm, fm, rp = out['primary'][cid], out['functional'][cid], out['replay'][cid]
        print(cid, 'PRIMARY %.4f %s holm %.1e copies+ %d | %s' % (pm['mean'], np.round(pm['ci95'], 4), pm['p_holm'], pm['copies_pos'], pm['verdict']))
        print('   FUNCTIONAL pair(tanrm)=%.4f pair(alt)=%.4f pair(sgdm)=%.4f diff %.4f %s | %s' % (
            fm['pair_tanrm']['mean'], fm['pair_alt']['mean'], fm['pair_sgdm']['mean'], fm['diff']['mean'], np.round(fm['diff']['ci95'], 4), fm['verdict']))
        print('   gram tanrm/alt %.4f/%.4f coact %.4f/%.4f feat %.4f/%.4f cos %.3f/%.3f' % (fm['gram_tanrm'], fm['gram_alt'], fm['coact_tanrm'], fm['coact_alt'], fm['feat_tanrm'], fm['feat_alt'], fm['cos_tanrm'], fm['cos_alt']))
        print('   REPLAY dA adam %.4f replay %.4f max pair %.1e max gram %.1e' % (rp['dA_adam']['mean'], rp['dA_replay']['mean'], rp['max_pair'], rp['max_gram']))
        sc = out['secondary'][cid]
        print('   rev dA %.4f %s | rand-rm %.4f %s | alt-adam %.4f' % (sc['rev_dA']['mean'], np.round(sc['rev_dA']['ci95'], 4), sc['rand_minus_rm']['mean'], np.round(sc['rand_minus_rm']['ci95'], 4), sc['alt_minus_adam']['mean']))
        for a, v in out['arms'][cid].items():
            print('     %-10s' % a, {k: round(x, 4) for k, x in v.items()})


if __name__ == '__main__':
    main(sys.argv[1])
