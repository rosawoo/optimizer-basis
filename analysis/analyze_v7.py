"""Analysis for protocol v7 (plans/PROTOCOL_v7.md). Usage: python analysis/analyze_v7.py {pilot|final}
Writes results/v7_{phase}/{slots.csv, lineages.csv, dbase.csv, analysis.json}.

Per slot (end of its run, and 1,500 steps after its start), on the common probe (16,384 inputs, rng 424242):
  A0, A1, dA    normalized localization, adaptive represented set (exact f(m))
  dA_fix        same with the represented set frozen at the slot's start
  ds4           change in the normalized fourth-power score (Haar mean 3/(m+2))
  pair          ||Y_arm - Y_adam||_F / ||Y_0||_F   against the adam arm of the same start
  pred, gram    drift from the start (predictions, Gram matrix)
  loss, nfunc   probe loss (importance-weighted) and functional coverage at the end
  tfrac         applied tangent share of the squared path; tfrac_prop the proposed share
Lineage (independent unit): copies averaged within condition. Paired bootstrap over lineages (10,000)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from scipy import stats
from analysis.audit.geometry import f_exact

CONF = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
NB = 10000


def rep_of(W):
    nr = np.linalg.norm(W, axis=0)
    return nr > 0.5 * nr.max()


def A_of(W, m, rep=None):
    rep = rep_of(W) if rep is None else rep
    W2 = W ** 2
    f = f_exact(m)
    return ((W2.max(0) / np.maximum(W2.sum(0), 1e-300))[rep].mean() - f) / (1 - f)


def s4_of(W, m, rep=None):
    rep = rep_of(W) if rep is None else rep
    U = W[:, rep] / np.linalg.norm(W[:, rep], axis=0)
    h = 3 / (m + 2)
    return ((U ** 4).sum(0).mean() - h) / (1 - h)


def fwd(W, b, x):
    return np.maximum(W.T @ (W @ x) + b, 0)


def probe(n, S):
    g = np.random.default_rng(424242)
    return g.random((n, 16384)) * (g.random((n, 16384)) > S)


def endpoint_rows(cid, seed, kind, tf, ts, W, B, arms, cond, copy, acc, horizon_idx):
    n, m, S, imp = CONF[cid]
    x = probe(n, S)
    iw = imp ** np.arange(n)
    rows = []
    groups = {}
    for k in range(len(arms)):
        groups.setdefault((cond[k], copy[k]), {})[arms[k]] = k
    for (c, cp), d in groups.items():
        ka = d.get('adam')
        for a, k in d.items():
            W0, b0 = W[0, k], B[0, k]
            rep0 = rep_of(W0)
            y0 = fwd(W0, b0, x)
            G0 = W0.T @ W0
            for hname, i in horizon_idx.items():
                WT, bT = W[i, k], B[i, k]
                yT = fwd(WT, bT, x)
                GT = WT.T @ WT
                r = dict(cid=cid, seed=seed, kind=kind, tf=tf, cond=c, copy=cp, arm=a, horizon=hname, t=int(ts[i]),
                         A0=A_of(W0, m), A1=A_of(WT, m), dA_fix=A_of(WT, m, rep0) - A_of(W0, m, rep0),
                         ds4=s4_of(WT, m) - s4_of(W0, m),
                         pred=np.linalg.norm(yT - y0) / np.linalg.norm(y0),
                         gram=np.linalg.norm(GT - G0) / np.linalg.norm(G0),
                         loss=float((iw * ((yT - x) ** 2).mean(1)).sum()),
                         nfunc=int((np.maximum(np.diag(GT) + bT.ravel(), 0) >= 0.5).sum()),
                         tfrac=float(acc['tsq'][i, k] / max(acc['lensq'][i, k], 1e-300)),
                         tfrac_prop=float(acc['tsq_prop'][i, k] / max(acc['sq_prop'][i, k], 1e-300)),
                         path=float(acc['len'][i, k]), fallback=float(acc['fallback'][i, k]))
                r['dA'] = r['A1'] - r['A0']
                if ka is not None:
                    yA = fwd(W[i, ka], B[i, ka], x)
                    r['pair'] = np.linalg.norm(yT - yA) / np.linalg.norm(y0)
                rows.append(r)
    return rows


def read_one(p):
    Z = np.load(p)
    cid, seed, kind = str(Z['cid']), int(Z['seed']), str(Z['kind'])
    ts = list(Z['t'])
    W, B = Z['W'].astype(np.float64), Z['b'].astype(np.float64)
    arms = [str(a) for a in Z['arm']]
    acc = {k[4:]: Z[k] for k in Z.files if k.startswith('acc_')}
    n, m, S, imp = CONF[cid]
    if kind == 'Dbase':
        x = probe(n, S)
        iw = imp ** np.arange(n)
        rows = []
        for k, a in enumerate(arms):
            for i, t in enumerate(ts):
                y = fwd(W[i, k], B[i, k], x)
                rows.append(dict(cid=cid, seed=seed, arm=a, t=int(t), A=A_of(W[i, k], m),
                                 loss=float((iw * ((y - x) ** 2).mean(1)).sum()),
                                 nfunc=int((np.maximum(np.diag(W[i, k].T @ W[i, k]) + B[i, k].ravel(), 0) >= 0.5).sum())))
        return 'dbase', rows
    if kind == 'AC':
        cond, copy, tf = [str(c) for c in Z['cond']], list(Z['copy']), -1
    else:
        tf = int(Z['tf'])
        cond, copy = ['D' if kind == 'Dfork' else 'R'] * len(arms), [0] * len(arms)
    hz = {'end': len(ts) - 1, 'h1500': ts.index(1500)}
    rows = endpoint_rows(cid, seed, kind, tf, ts, W, B, arms, cond, copy, acc, hz)
    # alt-stream disagreement with adam (same start) as its own column on the adam rows
    return 'slots', rows


def boot(x, rng):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    bs = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    npos = int((x > 0).sum())
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None, n=len(x),
                ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], n_pos=npos,
                p_sign_greater=float(stats.binomtest(npos, len(x), 0.5, alternative='greater').pvalue),
                p_t_greater=float(stats.ttest_1samp(x, 0, alternative='greater').pvalue) if len(x) > 1 else None)


def main(phase):
    import multiprocessing as mp
    D = f'results/v7_{phase}'
    files = sorted(glob.glob(f'{D}/C*__*.npz'))
    with mp.get_context('fork').Pool(int(os.environ.get('NPROC', 3))) as pool:
        res = pool.map(read_one, files)
    sl = pd.DataFrame([r for k, rr in res if k == 'slots' for r in rr])
    db = pd.DataFrame([r for k, rr in res if k == 'dbase' for r in rr])
    sl.to_csv(f'{D}/slots.csv', index=False)
    db.to_csv(f'{D}/dbase.csv', index=False)
    num = ['A0', 'A1', 'dA', 'dA_fix', 'ds4', 'pred', 'gram', 'loss', 'nfunc', 'tfrac', 'tfrac_prop', 'path',
           'fallback', 'pair']
    lin = sl.groupby(['cid', 'seed', 'kind', 'tf', 'cond', 'arm', 'horizon'])[num].mean().reset_index()
    lin.to_csv(f'{D}/lineages.csv', index=False)
    rng = np.random.default_rng(2031)
    out = {}
    for (cid, kind, tf, cond, hz), g in lin.groupby(['cid', 'kind', 'tf', 'cond', 'horizon']):
        P = g.pivot(index='seed', columns='arm')
        key = f'{cid}|{kind}|{tf}|{cond}|{hz}'
        o = dict(arms={a: {mm: float(P[mm][a].mean()) for mm in num if a in P[mm]} for a in P['dA'].columns})
        for other in ['rm', 'rev', 'rand', 'rm_u', 'half', 'neghalf']:
            if other in P['dA']:
                o[f'adam_minus_{other}'] = boot((P['dA']['adam'] - P['dA'][other]).values, rng)
                o[f'adam_minus_{other}_fix'] = boot((P['dA_fix']['adam'] - P['dA_fix'][other]).values, rng)
                o[f'adam_minus_{other}_s4'] = boot((P['ds4']['adam'] - P['ds4'][other]).values, rng)
        if 'rand' in P['dA']:
            o['rand_minus_rm'] = boot((P['dA']['rand'] - P['dA']['rm']).values, rng)
        if 'adam_alt' in P['pair']:
            o['pair_rm'] = boot(P['pair']['rm'].values, rng)
            o['pair_alt'] = boot(P['pair']['adam_alt'].values, rng)
            o['pair_rm_minus_alt'] = boot((P['pair']['rm'] - P['pair']['adam_alt']).values, rng)
        o['A0'] = boot(P['A0']['adam'].values, rng)
        out[key] = o
    # interactions between conditions (lineage-paired), end horizon
    E = lin[(lin.horizon == 'end') & (lin.kind == 'AC')]
    for cid, g in E.groupby('cid'):
        c = {}
        for cond in ['A', 'B', 'C']:
            h = g[g.cond == cond].pivot(index='seed', columns='arm')['dA']
            c[cond] = h['adam'] - h['rm']
        out[f'{cid}|interaction|A-B'] = boot((c['A'] - c['B']).values, rng)
        out[f'{cid}|interaction|B-C'] = boot((c['B'] - c['C']).values, rng)
    json.dump(out, open(f'{D}/analysis.json', 'w'), indent=1)
    print('ANALYSIS DONE', phase, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
