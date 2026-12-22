"""Fifth-revision audit of the v4 / v4.1 tangent-removal records (post hoc; no new runs).

Writes results/v5_audit/:
  table2.csv          seed-level (checkpoint) means, paired contrasts vs the adam arm with 95% bootstrap CIs, n = 16
  checkpoints.csv     one row per (config, arm, checkpoint): copy-averaged values used for every inference
  robustness.csv/json primary contrast under (i) A~ with the represented set re-evaluated (as published),
                      (ii) A~ with the t=0 represented set held fixed, (iii) smooth concentration s4 = mean_i sum_j u_ji^4,
                      recentred on its exact Haar mean 3/(m+2); represented-set changes; coverage; loss; worst-decile error
  shares.json         tangent share of the proposed squared step: mean of per-copy ratios vs ratio of pooled sums (v4, v4.1)
  fallbacks.json      step-length fallback activations inferred from applied vs proposed squared lengths
  late_starts.txt     the actual rotation list and arm counts of the late-drift runs (52 vs 48)
Inference unit: checkpoint (copies averaged within checkpoint first). Bootstrap: 10,000 resamples, rng 2029.
Run: NPROC=4 python analysis/review/audit_v5.py
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import pandas as pd
from analysis.audit.geometry import f_exact

CONF = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
OUT = 'results/v5_audit'
NB = 10000


def fwd(W, b, x):
    return np.maximum(W.T @ (W @ x) + b, 0)


def rep_of(W):
    nr = np.linalg.norm(W, axis=0)
    return nr > 0.5 * nr.max()


def A_fl(W, rep):
    m = W.shape[0]; f = f_exact(m); W2 = W ** 2
    return ((W2.max(0) / np.maximum(W2.sum(0), 1e-300))[rep].mean() - f) / (1 - f)


def A_s4(W, rep):
    m = W.shape[0]; base = 3.0 / (m + 2)
    U = W[:, rep] / np.linalg.norm(W[:, rep], axis=0)
    return ((U ** 4).sum(0).mean() - base) / (1 - base)


def read_one(p):
    Z = np.load(p)
    cid = str(Z['cid']); n, m, S, imp = CONF[cid]
    g = np.random.default_rng(424242)
    x = g.random((n, 16384)) * (g.random((n, 16384)) > S)          # the probe used by analyze_v41.py
    iw = imp ** np.arange(n)
    W, B = Z['W'].astype(np.float64), Z['b'].astype(np.float64)
    arms, rots, seeds = list(Z['arm']), Z['rot'], Z['seed']
    ref = {int(rots[k]): k for k in range(len(arms)) if arms[k] == 'adam'}
    lensq, sqp = Z['acc_lensq'][-1], Z['acc_sq_prop'][-1]
    rows = []
    for k, a in enumerate(arms):
        ka = ref[int(rots[k])]
        W0, b0, WT, bT, WA, bA = W[0, k], B[0, k], W[-1, k], B[-1, k], W[-1, ka], B[-1, ka]
        r0, rT = rep_of(W0), rep_of(WT)
        y0, yT, yA = fwd(W0, b0, x), fwd(WT, bT, x), fwd(WA, bA, x)
        per_in = np.linalg.norm(yT - yA, axis=0)                     # per-input disagreement
        rows.append(dict(cid=cid, seed=int(seeds[k]), arm=a, copy=int(rots[k]),
                         dA=A_fl(WT, rT) - A_fl(W0, r0), dA_fixed=A_fl(WT, r0) - A_fl(W0, r0),
                         dS4=A_s4(WT, r0) - A_s4(W0, r0), A0=A_fl(W0, r0),
                         nrep0=int(r0.sum()), nrepT=int(rT.sum()), rep_changed=int((r0 != rT).any()),
                         nfunc0=int((np.maximum(np.diag(W0.T @ W0) + b0.ravel(), 0) >= 0.5).sum()),
                         nfuncT=int((np.maximum(np.diag(WT.T @ WT) + bT.ravel(), 0) >= 0.5).sum()),
                         loss=float((iw * ((yT - x) ** 2).mean(1)).sum()),
                         pair=np.linalg.norm(yT - yA) / np.linalg.norm(y0),
                         pair_p90=float(np.quantile(per_in, 0.9)), pair_max=float(per_in.max()),
                         pair_worstdec=float(np.sqrt((np.sort(per_in ** 2)[-len(per_in) // 10:]).sum()) / np.linalg.norm(y0)),
                         gram_pair=np.linalg.norm(WT.T @ WT - WA.T @ WA) / np.linalg.norm(W0.T @ W0),
                         feat_err=np.abs(np.diag(fwd(WT, bT, np.eye(n))) - np.diag(fwd(WA, bA, np.eye(n)))).tolist(),
                         lensq=float(lensq[k]), sq_prop=float(sqp[k]),
                         tsq_prop=float(Z['acc_tsq_prop'][-1][k])))
    print('read', p, flush=True)
    return rows


def boot(x, rng):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    import multiprocessing as mp
    os.makedirs(OUT, exist_ok=True)
    with mp.get_context('fork').Pool(int(os.environ.get('NPROC', 3))) as pool:
        res = pool.map(read_one, sorted(glob.glob('results/v41_final/C*__s*.npz')))
    c = pd.DataFrame([r for rr in res for r in rr])
    fe = c.pop('feat_err')
    c['feat_err_max'] = [max(v) for v in fe]
    c['feat_err_p90'] = [float(np.quantile(v, 0.9)) for v in fe]
    c.to_csv(f'{OUT}/copies.csv', index=False)
    num = [k for k in c.columns if k not in ('cid', 'arm', 'seed', 'copy')]
    s = c.groupby(['cid', 'arm', 'seed'])[num].mean().reset_index()
    s.to_csv(f'{OUT}/checkpoints.csv', index=False)
    rng = np.random.default_rng(2029)
    T, R = [], {}
    for cid, g in s.groupby('cid'):
        P = g.pivot(index='seed', columns='arm')
        assert len(P) == 16
        for a in ['adam', 'tanrm_n', 'tanrand_n', 'tanrev_n', 'sgdm', 'adam_alt']:
            row = dict(cid=cid, arm=a, n=len(P))
            for met in ['dA', 'pair', 'gram_pair', 'loss']:
                row[met], row[met + '_lo'], row[met + '_hi'] = boot(P[met][a], rng)
            if a != 'adam':
                row['dA_minus_adam'], row['dA_minus_adam_lo'], row['dA_minus_adam_hi'] = boot(P['dA'][a] - P['dA']['adam'], rng)
                row['adam_minus_arm'], row['adam_minus_arm_lo'], row['adam_minus_arm_hi'] = boot(P['dA']['adam'] - P['dA'][a], rng)
                row['loss_minus_adam'], _, _ = boot(P['loss'][a] - P['loss']['adam'], rng)
            T.append(row)
        rob = {}
        for met in ['dA', 'dA_fixed', 'dS4']:
            rob[met] = dict(adam=boot(P[met]['adam'], rng), removed=boot(P[met]['tanrm_n'], rng),
                            adam_minus_removed=boot(P[met]['adam'] - P[met]['tanrm_n'], rng),
                            reversed=boot(P[met]['tanrev_n'], rng),
                            n_pos=int(((P[met]['adam'] - P[met]['tanrm_n']) > 0).sum()))
        cc = c[c.cid == cid]
        rob['rep_changed_copies'] = {a: int(v) for a, v in cc.groupby('arm').rep_changed.sum().items()}
        rob['nrep0_range'] = [int(cc.nrep0.min()), int(cc.nrep0.max())]
        rob['nfunc0_below40'] = sorted({(int(r.seed), int(r.copy), int(r.nfunc0)) for r in cc.itertuples() if r.nfunc0 < 40})
        rob['nfuncT_by_arm'] = {a: [int(v.min()), float(v.mean())] for a, v in cc.groupby('arm').nfuncT}
        rob['worst_decile_share'] = {a: float(v.mean()) for a, v in cc.groupby('arm').pair_worstdec}
        rob['feat_err_max'] = {a: float(v.mean()) for a, v in cc.groupby('arm').feat_err_max}
        R[cid] = rob
    pd.DataFrame(T).to_csv(f'{OUT}/table2.csv', index=False)
    json.dump(R, open(f'{OUT}/robustness.json', 'w'), indent=1)
    # tangent share of the proposed squared step
    sh = {}
    for tag, path, arm in [('v4.1', f'{OUT}/copies.csv', 'adam')]:
        d = pd.read_csv(path); d = d[d.arm == arm]
        for cid, g in d.groupby('cid'):
            sh[f'{tag}|{cid}'] = dict(mean_of_copy_ratios=float((g.tsq_prop / g.sq_prop).mean()),
                                      ratio_of_pooled_sums=float(g.tsq_prop.sum() / g.sq_prop.sum()), n_copies=int(len(g)))
    v4 = pd.read_csv('results/continuation_final/copies.csv')
    for cid, g in v4[(v4.arm == 'adam') & (v4['copy'] > 0)].groupby('cid'):
        sh[f'v4|{cid}'] = dict(mean_of_copy_ratios=float(g.tan_frac_proposed.mean()), n_copies=int(len(g)),
                               note='per-copy ratio of sums over 12k steps, averaged over Haar copies; pooled sums not stored in copies.csv')
    json.dump(sh, open(f'{OUT}/shares.json', 'w'), indent=1)
    fb = {}
    for (cid, a), g in c.groupby(['cid', 'arm']):
        if a in ('tanrm_n', 'tanrev_n', 'tanrand_n'):
            rel = (g.lensq - g.sq_prop).abs() / g.sq_prop
            fb[f'{cid}|{a}'] = dict(max_rel_diff_applied_vs_proposed_sq=float(rel.max()), n_copies=int(len(g)))
    json.dump(fb, open(f'{OUT}/fallbacks.json', 'w'), indent=1)
    print(pd.DataFrame(T)[['cid', 'arm', 'dA', 'dA_minus_adam', 'dA_minus_adam_lo', 'dA_minus_adam_hi', 'pair', 'loss']].round(4).to_string())
    print(json.dumps(R, indent=0)[:3000]); print(sh); print(fb)


if __name__ == '__main__':
    main()
