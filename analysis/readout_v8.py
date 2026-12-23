"""Revision-8 patching study on the stored protocol-v7 models (exploratory re-analysis; no new training).

Models: end of the uninterrupted 18k run (results/v7_final/*__Dbase__*): adam (W_T, b_T); its rotation-removed
replay Z_T (consecutive Procrustes alignment; identical predictions); its reversed replay Y_T; a Haar copy Q W_T; a
signed permutation P W_T (all with b_T, hence the same function); and the run with the tangent removed from step 1
(a different function).
For feature i: calibration and evaluation sets of source/baseline pairs, disjoint draws. Backgrounds:
  one     original v7 slice: exactly one distractor, amplitudes U(0.2, 1) (replication)
  natural baseline from the training law with x_i = 0; source = baseline + a e_i, a ~ U(0, 1)
  nat_k   natural amplitudes, exactly k in {0, 2, 5} other features active (uniformly chosen)
Recovery R(S) = 1 - sum ||y_patch - y_src||^2 / sum ||y_base - y_src||^2 (pooled over pairs; outputs ReLU(W^T h + b)).
Patching methods (all choices made on calibration pairs only, scored on evaluation pairs):
  greedy   coordinates by greedy forward selection; K50, K90 (smallest k reaching the level on the evaluation curve;
           m + 1 if never), R1 = evaluation R of the first coordinate
  weight   coordinates ranked by |W_ji|
  random   uniformly random coordinate order (mean of 5 orders)
  massK90  K90 predicted by the sorted column mass curve sum_{top k} W_ji^2/||w_i||^2 (Proposition 1 in the ideal
           frame), compared with the greedy K90
  dir      rank-one patch along the normalized mean calibration contrast mean(h_s - h_b) (a fixed learned direction)
  sub_k    patch the span of the top-k principal directions of calibration contrasts (k = 1, 2, 4); matched random
           k-dimensional subspaces as control
  oracle   rank-one patch along u_i = w_i/||w_i|| (privileged; exact recovery by Proposition 2)
Ablation specificity (natural single-feature input c e_i, c = 0.7): for the calibration-chosen best signed neuron,
target effect = relative drop of output i; success = effect >= 0.5; collateral = largest relative drop of another
represented feature's output on its own input; reported unconditionally and conditional on success, with counts.
Antipodal partner: feature k with cos(w_i, w_k) < -0.9 on the model's Gram matrix; the 'natural' recovery is also
split by whether the partner is active in the baseline.
Unit: lineage (16 per configuration); features averaged within lineage over represented features of the adam model."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from analysis.readout_v7 import haar, signed_perm

CONF = {'C1': (40, 10, 0.99, 0.97), 'C2': (40, 20, 0.99, 0.97), 'C6': (40, 20, 0.95, 1.0)}
NP = 512


def pairs(kind, n, S, i, N, g):
    if kind == 'one':
        k = (i + 1 + g.integers(0, n - 1, N)) % n
        xb = np.zeros((N, n)); xb[np.arange(N), k] = g.uniform(0.2, 1, N)
        a = g.uniform(0.2, 1, N)
    elif kind == 'natural':
        xb = g.random((N, n)) * (g.random((N, n)) > S); xb[:, i] = 0
        a = g.uniform(0, 1, N)
    else:
        kk = int(kind.split('_')[1]); xb = np.zeros((N, n))
        others = [j for j in range(n) if j != i]
        for r in range(N):
            if kk:
                js = g.choice(others, kk, replace=False); xb[r, js] = g.uniform(0, 1, kk)
        a = g.uniform(0, 1, N)
    xs = xb.copy(); xs[:, i] += a
    return xb, xs


def prep(W, b, xb, xs):
    hb, hs = xb @ W.T, xs @ W.T
    yb, ys = np.maximum(hb @ W + b, 0), np.maximum(hs @ W + b, 0)
    return hb, hs, ys, ((yb - ys) ** 2).sum()


def rec_coords(W, b, H, S):
    hb, hs, ys, den = H
    hp = hb.copy(); hp[:, S] = hs[:, S]
    return 1 - ((np.maximum(hp @ W + b, 0) - ys) ** 2).sum() / den


def rec_proj(W, b, H, U):
    hb, hs, ys, den = H
    hp = hb + (hs - hb) @ U @ U.T
    return 1 - ((np.maximum(hp @ W + b, 0) - ys) ** 2).sum() / den


def kcross(cur, lev, m):
    return next((k + 1 for k, r in enumerate(cur) if r >= lev), m + 1)


def feature_patch(W, b, i, cal, ev, m, g):
    Hc, He = prep(W, b, *cal), prep(W, b, *ev)
    if Hc[3] < 1e-12 or He[3] < 1e-12:
        return None
    order, rest = [], list(range(m))
    for _ in range(m):
        best = max(rest, key=lambda j: rec_coords(W, b, Hc, order + [j]))
        order.append(best); rest.remove(best)
    cur = [rec_coords(W, b, He, order[:k]) for k in range(1, m + 1)]
    ow = list(np.argsort(-np.abs(W[:, i])))
    curw = [rec_coords(W, b, He, ow[:k]) for k in range(1, m + 1)]
    currs = []
    for _ in range(5):
        orr = list(g.permutation(m))
        currs.append([rec_coords(W, b, He, orr[:k]) for k in range(1, m + 1)])
    curr = list(np.mean(currs, 0))
    mass = np.cumsum(np.sort(W[:, i] ** 2)[::-1]) / max((W[:, i] ** 2).sum(), 1e-300)
    C = Hc[1] - Hc[0]
    d = C.mean(0); d = d / max(np.linalg.norm(d), 1e-300)
    _, _, Vt = np.linalg.svd(C - 0 * C.mean(0), full_matrices=False)
    out = dict(R1=cur[0], K50=kcross(cur, 0.5, m), K90=kcross(cur, 0.9, m), K90w=kcross(curw, 0.9, m),
               K90r=kcross(curr, 0.9, m), R1r=curr[0], massK90=kcross(list(mass), 0.9, m),
               nonmono=int(np.any(np.diff(cur) < -1e-9)), neg=int(min(cur) < 0),
               dir=rec_proj(W, b, He, d[:, None]),
               oracle=rec_proj(W, b, He, (W[:, i] / np.linalg.norm(W[:, i]))[:, None]), curve=cur)
    for k in (1, 2, 4):
        out[f'sub{k}'] = rec_proj(W, b, He, Vt[:k].T)
        Qr, _ = np.linalg.qr(g.standard_normal((m, k)))
        out[f'rsub{k}'] = rec_proj(W, b, He, Qr)
    return out


def ablation(W, b, rep, Xc, n):
    h = Xc @ W.T
    c = 0.7
    res = []
    for i in np.where(rep)[0]:
        y = (Xc[:, i] > 0).astype(float)
        cand = np.concatenate([h, -h], 1)
        cc = [np.corrcoef(cand[:, j], y)[0, 1] if cand[:, j].std() > 0 else -1 for j in range(cand.shape[1])]
        j = int(np.nanargmax(cc)) % W.shape[0]
        def drop(k):
            hk = c * W[:, k]; y0 = max(hk @ W[:, k] + b[k], 0)
            ha = hk.copy(); ha[j] = 0; y1 = max(ha @ W[:, k] + b[k], 0)
            return (y0 - y1) / y0 if y0 > 1e-9 else np.nan
        eff = drop(i)
        coll = np.nanmax([drop(k) for k in np.where(rep)[0] if k != i] + [-np.inf])
        res.append((eff, coll))
    r = np.array(res)
    succ = r[:, 0] >= 0.5
    return dict(abl_eff=float(np.nanmean(r[:, 0])), abl_succ=float(succ.mean()), abl_n_succ=int(succ.sum()),
                abl_coll=float(np.nanmean(r[:, 1])),
                abl_coll_given_succ=float(np.nanmean(r[succ, 1])) if succ.any() else np.nan,
                abl_joint=float((succ & (r[:, 1] >= 0.5)).mean()))


def one(path):
    Z = np.load(path)
    cid, s = str(Z['cid']), int(Z['seed'])
    n, m, S, _ = CONF[cid]
    arms = [str(a) for a in Z['arm']]
    ka, kr = arms.index('adam'), arms.index('rm')
    W = Z['W'][-1].astype(np.float64); B = Z['b'][-1].astype(np.float64)
    bA = B[ka, :, 0]
    g = np.random.default_rng(s + 91)
    Q, P = haar(m, g), signed_perm(m, g)
    WA = W[ka]
    mods = dict(adam=(WA, bA), replay=(Z['Z'][-1, ka].astype(np.float64), bA),
                replay_rev=(Z['Y'][-1, ka].astype(np.float64), bA), haar=(Q @ WA, bA), perm=(P @ WA, bA),
                removed=(W[kr], B[kr, :, 0]))
    nrm = np.linalg.norm(WA, axis=0)
    rep = nrm > 0.5 * nrm.max()
    feats = list(np.where(rep)[0])
    Gn = (WA / np.maximum(nrm, 1e-300)).T @ (WA / np.maximum(nrm, 1e-300))
    partner = {i: [k for k in range(n) if k != i and Gn[i, k] < -0.9] for i in feats}
    Xc = np.random.default_rng(s + 92).random((50000, n)) * (np.random.default_rng(s + 93).random((50000, n)) > S)
    rows = []
    for kind in ['one', 'natural', 'nat_0', 'nat_2', 'nat_5']:
        gd = np.random.default_rng(s * 7 + hash(kind) % 1000)
        data = {i: (pairs(kind, n, S, i, NP, gd), pairs(kind, n, S, i, NP, gd)) for i in feats}
        for name, (Wm, bm) in mods.items():
            if kind != 'natural' and kind != 'one' and name in ('perm', 'replay_rev'):
                continue
            gg = np.random.default_rng(s + 5)
            fs = []
            for i in feats:
                cal, ev = data[i]
                r = feature_patch(Wm, bm, i, cal, ev, m, gg)
                if r is None:
                    continue
                if kind == 'natural' and partner[i]:
                    xb, xs = ev
                    pa = (xb[:, partner[i]] > 0).any(1)
                    for lab, msk in [('pact', pa), ('pnot', ~pa)]:
                        if msk.sum() >= 20:
                            r[f'R1_{lab}'] = rec_coords(Wm, bm, prep(Wm, bm, xb[msk], xs[msk]), [int(np.argmax(np.abs(Wm[:, i])))])
                fs.append(r)
            row = dict(cid=cid, seed=s, bg=kind, model=name, n_feat=len(fs))
            for k in fs[0]:
                if k == 'curve':
                    continue
                vals = [f[k] for f in fs if k in f]
                row[k] = float(np.mean(vals)) if vals else np.nan
            row['curve'] = list(np.mean([f['curve'] for f in fs], 0))
            if kind == 'natural':
                row.update(ablation(Wm, bm, rep, Xc[:20000], n))
            rows.append(row)
    return rows


def main():
    from multiprocessing import Pool
    files = sorted(glob.glob('results/v7_final/*__Dbase__*.npz'))
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    with Pool(w) as p:
        out = p.map(one, files, chunksize=1)
    rows = [r for o in out for r in o]
    json.dump(rows, open('results/v8_readout/rows.json', 'w'))
    print('READOUT8 DONE', len(rows))


if __name__ == '__main__':
    main()
