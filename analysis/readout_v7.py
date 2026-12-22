"""Neuron-readout test (protocol v7, part R). Usage: python analysis/readout_v7.py {pilot|final}

What would an analyst reading single neurons conclude, for models that compute the same function?
Models compared at the end of continuation, for each Haar copy:
  adam     the Adam arm's weights W_T and bias b_T
  replay   the exact replay Z_T with the same bias: Z_T^T Z_T = W_T^T W_T, so identical predictions
  haar     Q W_T for an independent Haar Q (same function)
  perm     P W_T for a random signed permutation P (same function; readout must be unchanged up to labels)
  removed  the tangent-removed arm's own endpoint (a different, nearby function)
Data: calibration 50,000 and evaluation 100,000 fresh samples from the training law (disjoint seeds);
label y_i = 1[x_i > 0]; representation h = W x.
Detectors for feature i:
  signed    s * h_j with (j, s) maximizing the calibration correlation with y_i over 2m candidates
  unsigned  |h_j| with j maximizing the calibration correlation
  dense     ridge regression of y on [h, 1] (penalty 1e-3 * trace(H^T H)/m on the weights only, rotation-invariant)
  prevalence  AP of a constant score (= positive rate)
Outcome: average precision on evaluation examples, macro-averaged over features; also on the single-active stratum
(no other feature active; positives and negatives restricted to it) and the co-active stratum (>= 1 other active).
Ablation: zero the selected coordinate j of h on the input c e_i (c = 0.7); effect = relative drop of output i;
collateral = largest relative drop of output k != i on its own input c e_k under the same ablation.
Label stability: after matching copy k's Adam endpoint to copy 1's by the best signed permutation (Hungarian on
|W_k W_1^T|), the share of features whose selected neuron agrees.
Patching (activation patching on the hidden layer): for feature i, 512 calibration and 512 evaluation pairs. Baseline:
one distractor feature k != i active with amplitude U(0.2, 1); source: baseline + a e_i, a ~ U(0.2, 1). Patching a set S
copies the source's h_j (j in S) into the baseline's h. Recovery R(S) = 1 - sum||y_patch - y_src||^2 / sum||y_base - y_src||^2
(sums over pairs; outputs ReLU(W^T h + b)). Coordinates are ordered by greedy forward selection on calibration pairs
(outcome-based); single-neuron recovery = evaluation R of the first coordinate; K90 = smallest k whose evaluation R along
that order reaches 0.9 (R = 1 with all m coordinates). A weight-ranked order (by |W_ji|) is reported as a secondary.
Independent unit: checkpoint lineage (copies averaged)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

CONF = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
C_AMP = 0.7


def draw(n, S, N, seed):
    g = np.random.default_rng(seed)
    return g.random((N, n)) * (g.random((N, n)) > S)


def haar(m, g):
    Q, R = np.linalg.qr(g.standard_normal((m, m)))
    return Q * np.sign(np.diag(R))


def signed_perm(m, g):
    P = np.eye(m)[g.permutation(m)]
    return P * g.choice([-1.0, 1.0], m)[:, None]


def corr_cols(A, Y):
    A = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
    Y = (Y - Y.mean(0)) / np.maximum(Y.std(0), 1e-12)
    return A.T @ Y / len(A)            # (cand, features)


def ap(y, s):
    """Average precision (non-interpolated): mean over positives of the precision at their rank; ties broken
    pessimistically (negatives first)."""
    y = np.asarray(y, float)
    P = y.sum()
    if not 0 < P < len(y):
        return np.nan
    o = np.lexsort((y, -np.asarray(s, float)))
    yo = y[o]
    prec = np.cumsum(yo) / np.arange(1, len(yo) + 1)
    return float((prec * yo).sum() / P)


def readout(W, b, Xc, Xe, n, m):
    Hc, He = Xc @ W.T, Xe @ W.T
    Yc, Ye = (Xc > 0).astype(float), (Xe > 0).astype(float)
    Cs = corr_cols(np.hstack([Hc, -Hc]), Yc)                  # signed candidates
    Cu = corr_cols(np.abs(Hc), Yc)
    js, ju = Cs.argmax(0), Cu.argmax(0)
    Sse = np.hstack([He, -He])[:, js]
    Sue = np.abs(He)[:, ju]
    A1 = np.hstack([Hc, np.ones((len(Hc), 1))])
    lam = 1e-3 * np.trace(Hc.T @ Hc) / m
    Reg = lam * np.eye(m + 1); Reg[-1, -1] = 0
    beta = np.linalg.solve(A1.T @ A1 + Reg, A1.T @ Yc)
    Sde = np.hstack([He, np.ones((len(He), 1))]) @ beta
    nact = Ye.sum(1)
    out = dict(sel=js, selu=ju, beta=beta)
    for name, Sc in [('signed', Sse), ('unsigned', Sue), ('dense', Sde)]:
        a_all, a_one, a_co = [], [], []
        for i in range(n):
            y = Ye[:, i]
            others = nact - y
            a_all.append(ap(y, Sc[:, i]))
            m1, m2 = others == 0, others >= 1
            a_one.append(ap(y[m1], Sc[m1, i]))
            a_co.append(ap(y[m2], Sc[m2, i]))
        out[name] = np.array(a_all); out[name + '_one'] = np.array(a_one); out[name + '_co'] = np.array(a_co)
    out['prev'] = Ye.mean(0)
    # ablation of the selected signed coordinate
    E = C_AMP * np.eye(n)
    base = np.maximum(E @ W.T @ W + b.ravel(), 0)            # row i = output on input c e_i
    eff, col = [], []
    for i in range(n):
        j = js[i] % m
        Wz = W.copy(); Wz[j] = 0
        abl = np.maximum(E @ Wz.T @ Wz + b.ravel(), 0)
        d = (np.diag(base) - np.diag(abl)) / np.maximum(np.diag(base), 1e-12)
        live = np.diag(base) > 1e-3
        eff.append(d[i] if live[i] else np.nan)
        dk = np.where(live, d, np.nan); dk[i] = np.nan
        col.append(np.nanmax(dk) if np.isfinite(dk).any() else np.nan)
    out['abl_eff'], out['abl_col'] = np.array(eff), np.array(col)
    return out


def patch_pairs(n, i, N, g):
    k = (i + 1 + g.integers(0, n - 1, N)) % n
    xb = np.zeros((N, n)); xb[np.arange(N), k] = g.uniform(0.2, 1, N)
    xs = xb.copy(); xs[:, i] += g.uniform(0.2, 1, N)
    return xb, xs


def recovery(W, b, hb, hs, ys, yb_err, S):
    hp = hb.copy(); hp[:, S] = hs[:, S]
    yp = np.maximum(hp @ W + b, 0)
    return 1 - ((yp - ys) ** 2).sum() / yb_err


def patching(W, b, n, m, seed, feats):
    g = np.random.default_rng(seed)
    out = dict(rec1=[], k90=[], k90_w=[], curve=[])
    for i in range(n):
        cal, ev = patch_pairs(n, i, 512, g), patch_pairs(n, i, 512, g)
        if i not in feats:
            continue
        H = {}
        for name, (xb, xs) in [('cal', cal), ('ev', ev)]:
            hb, hs = xb @ W.T, xs @ W.T
            yb, ys = np.maximum(hb @ W + b, 0), np.maximum(hs @ W + b, 0)
            H[name] = (hb, hs, ys, ((yb - ys) ** 2).sum())
        if H['cal'][3] < 1e-12 or H['ev'][3] < 1e-12:
            continue
        order, rest = [], list(range(m))
        for _ in range(m):
            best = max(rest, key=lambda j: recovery(W, b, *H['cal'], order + [j]))
            order.append(best); rest.remove(best)
        cur = [recovery(W, b, *H['ev'], order[:k]) for k in range(1, m + 1)]
        ow = list(np.argsort(-np.abs(W[:, i])))
        curw = [recovery(W, b, *H['ev'], ow[:k]) for k in range(1, m + 1)]
        out['rec1'].append(cur[0])
        out['k90'].append(next((k + 1 for k, r in enumerate(cur) if r >= 0.9), m))
        out['k90_w'].append(next((k + 1 for k, r in enumerate(curw) if r >= 0.9), m))
        out['curve'].append(cur)
    return out


def models_v41(p):
    """Protocol v4.1 endpoints (rotated starts, restart): adam, its aligned replay, Haar, signed permutation, removed."""
    Z = np.load(p)
    cid = str(Z['cid'])
    arms, rots = list(Z['arm']), Z['rot']
    W, B, ZZ = Z['W'].astype(np.float64), Z['b'].astype(np.float64), Z['Z'].astype(np.float64)
    for k, a in enumerate(arms):
        if a != 'adam':
            continue
        r = int(rots[k])
        krm = [q for q in range(len(arms)) if arms[q] == 'tanrm_n' and int(rots[q]) == r][0]
        bA = B[-1, k, :, 0]
        yield cid, int(Z['seed'][k]), r, dict(adam=(W[-1, k], bA), replay=(ZZ[-1, k], bA),
                                              removed=(W[-1, krm], B[-1, krm, :, 0]))


def models_v7(p):
    """Protocol v7 uninterrupted training. Dbase: end of the 18k run from initialization (adam, its aligned and
    reversed replays from step 0, and the run with the tangent removed from step 0). Dfork: end of the suffix from
    the primary fork (adam, aligned and reversed replays from the fork, removed, reversed, other stream)."""
    Z = np.load(p)
    cid, kind = str(Z['cid']), str(Z['kind'])
    arms = [str(a) for a in Z['arm']]
    W, B = Z['W'].astype(np.float64), Z['b'].astype(np.float64)
    ZZ, YY = Z['Z'].astype(np.float64), Z['Y'].astype(np.float64)
    ka = arms.index('adam')
    bA = B[-1, ka, :, 0]
    mods = dict(adam=(W[-1, ka], bA), replay=(ZZ[-1, ka], bA), replay_rev=(YY[-1, ka], bA))
    for a in arms:
        if a in ('rm', 'rev', 'adam_alt'):
            k = arms.index(a)
            mods['removed' if a == 'rm' else a] = (W[-1, k], B[-1, k, :, 0])
    yield cid, int(Z['seed']), 0, mods


def one_file(args):
    p, src = args
    rows, sel = [], {}
    gen = models_v41 if src == 'v41' else models_v7
    for cid, seed, copy, models in gen(p):
        n, m, S, imp = CONF[cid]
        Xc, Xe = draw(n, S, 50_000, 10_000 + seed), draw(n, S, 100_000, 20_000 + seed)
        g = np.random.default_rng(30_000 + 100 * seed + copy)
        Q, P = haar(m, g), signed_perm(m, g)
        WA, bA = models['adam']
        models = dict(models, haar=(Q @ WA, bA), perm=(P @ WA, bA))
        for name, (W, b) in models.items():
            o = readout(W, b, Xc, Xe, n, m)
            nr = np.linalg.norm(W, axis=0)
            repr_ = nr > 0.5 * nr.max()
            pt = patching(W, b, n, m, 40_000 + seed, set(np.where(repr_)[0]))
            r = dict(cid=cid, seed=seed, copy=copy, model=name, src=src, n_rep=int(repr_.sum()))
            for k in ['signed', 'unsigned', 'dense', 'signed_one', 'unsigned_one', 'dense_one', 'signed_co',
                      'unsigned_co', 'dense_co', 'prev', 'abl_eff', 'abl_col']:
                r[k] = float(np.nanmean(o[k][repr_]))
            r['good_signed'] = float(np.mean(o['signed'][repr_] >= 0.9))
            r['good_unsigned'] = float(np.mean(o['unsigned'][repr_] >= 0.9))
            r['nonspecific'] = float(np.nanmean((o['abl_eff'][repr_] >= 0.5) & (o['abl_col'][repr_] >= 0.5)))
            r['distinct_neurons'] = int(len(set((o['sel'] % m)[repr_])))
            r['rec1'] = float(np.mean(pt['rec1'])); r['k90'] = float(np.mean(pt['k90']))
            r['k90_frac'] = r['k90'] / m; r['k90_w'] = float(np.mean(pt['k90_w']))
            r['rec_curve'] = ';'.join(f'{v:.4f}' for v in np.mean(pt['curve'], 0))
            nrm = (W ** 2).max(0) / np.maximum((W ** 2).sum(0), 1e-300)
            from analysis.audit.geometry import f_exact
            r['At'] = float((nrm[repr_].mean() - f_exact(m)) / (1 - f_exact(m)))
            rows.append(r)
            if name == 'adam':
                sel[(cid, seed, copy)] = (W, o['sel'] % m, repr_)
        oa = readout(WA, bA, Xc[:5000], Xe[:5000], n, m)
        oq = readout(Q @ WA, bA, Xc[:5000], Xe[:5000], n, m)
        la = np.hstack([Xe[:5000] @ WA.T, np.ones((5000, 1))]) @ oa['beta']
        lq = np.hstack([Xe[:5000] @ (Q @ WA).T, np.ones((5000, 1))]) @ oq['beta']
        for r in rows:
            if r['seed'] == seed and r['copy'] == copy and r['model'] == 'adam':
                r['dense_invariance_maxdiff'] = float(np.abs(la - lq).max())
                Wr, br = models['replay']
                r['replay_pred_maxdiff'] = float(np.abs(np.maximum(Xe[:5000] @ Wr.T @ Wr + br, 0)
                                                        - np.maximum(Xe[:5000] @ WA.T @ WA + bA, 0)).max())
                if 'replay_rev' in models:
                    Wv, bv = models['replay_rev']
                    r['replay_rev_pred_maxdiff'] = float(np.abs(np.maximum(Xe[:5000] @ Wv.T @ Wv + bv, 0)
                                                                - np.maximum(Xe[:5000] @ WA.T @ WA + bA, 0)).max())
    print('readout', p, flush=True)
    return rows, sel


def stability(sel):
    out = []
    by = {}
    for (cid, seed, copy), v in sel.items():
        by.setdefault((cid, seed), {})[copy] = v
    for (cid, seed), d in by.items():
        ks = sorted(d)
        W1, s1, r1 = d[ks[0]]
        for k in ks[1:]:
            Wk, sk, rk = d[k]
            ri, ci = linear_sum_assignment(-np.abs(Wk @ W1.T))
            mp_ = dict(zip(ri, ci))
            rep = r1 & rk
            out.append(dict(cid=cid, seed=seed, copy=k,
                            label_agree=float(np.mean([mp_[sk[i]] == s1[i] for i in np.where(rep)[0]]))))
    return out


MODELS_CMP = ['replay', 'replay_rev', 'haar', 'perm', 'removed', 'rev', 'adam_alt']
METS = ['signed', 'unsigned', 'dense', 'signed_one', 'signed_co', 'unsigned_one', 'unsigned_co', 'dense_one',
        'dense_co', 'prev', 'good_signed', 'good_unsigned', 'abl_eff', 'abl_col', 'nonspecific', 'distinct_neurons',
        'rec1', 'k90', 'k90_frac', 'k90_w', 'At']


def summarize(rows, D):
    rows.to_csv(f'{D}/copies.csv', index=False)
    lin = rows.groupby(['src', 'kind', 'cid', 'seed', 'model'])[METS].mean().reset_index()
    lin.to_csv(f'{D}/lineages.csv', index=False)
    rng = np.random.default_rng(2032)
    out = {}
    for (src, kind, cid), g in lin.groupby(['src', 'kind', 'cid']):
        P = g.pivot(index='seed', columns='model')
        o = {'n_lineages': int(len(P)), 'means': {mm: {md: float(P[mm][md].mean()) for md in P[mm].columns} for mm in METS}}
        for mm in ['signed', 'unsigned', 'dense', 'good_signed', 'signed_co', 'nonspecific', 'rec1', 'k90', 'At']:
            for other in MODELS_CMP:
                if other not in P[mm]:
                    continue
                d = (P[mm]['adam'] - P[mm][other]).values
                bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
                o[f'{mm}_adam_minus_{other}'] = dict(mean=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)),
                                                     float(np.percentile(bs, 97.5))], n=len(d), n_pos=int((d > 0).sum()),
                                                     n_neg=int((d < 0).sum()))
        sub = rows[(rows.src == src) & (rows.kind == kind) & (rows.cid == cid) & (rows.model == 'adam')]
        for c in ['dense_invariance_maxdiff', 'replay_pred_maxdiff', 'replay_rev_pred_maxdiff']:
            if c in sub:
                o[c] = float(sub[c].max())
        out[f'{src}|{kind}|{cid}'] = o
    return out


def main(phase):
    import multiprocessing as mp
    if phase == 'pilot':
        files = [(p, 'v7') for p in sorted(glob.glob('results/v7_pilot2/C*__D*__s*.npz'))]
        D = 'results/v7_pilot_readout'
    elif phase == 'final_v41':
        files = [(p, 'v41') for p in sorted(glob.glob('results/v41_final/C*__s*.npz'))]
        D = 'results/v7_readout_v41'
    else:
        files = [(p, 'v7') for p in sorted(glob.glob('results/v7_final/C*__Dbase__s*.npz'))
                 + sorted(glob.glob('results/v7_final/C*__Dfork6000__s*.npz'))]
        D = 'results/v7_readout'
    os.makedirs(D, exist_ok=True)
    with mp.get_context('fork').Pool(int(os.environ.get('NPROC', 4))) as pool:
        res = pool.map(one_file, files)
    allrows = []
    for (p, _), (rr, _) in zip(files, res):
        kind = 'v41' if '__s' in p and '__D' not in p else ('Dbase' if 'Dbase' in p else 'Dfork')
        for r in rr:
            r['kind'] = kind
            allrows.append(r)
    rows = pd.DataFrame(allrows)
    sel = {}
    for _, s_ in res:
        sel.update(s_)
    st = pd.DataFrame(stability(sel))
    st.to_csv(f'{D}/label_stability.csv', index=False)
    out = summarize(rows, D)
    if len(st):
        for key in out:
            cid = key.split('|')[2]
            out[key]['label_agree'] = float(st[st.cid == cid].groupby('seed').label_agree.mean().mean())
    json.dump(out, open(f'{D}/analysis.json', 'w'), indent=1)
    print('READOUT DONE', phase, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
