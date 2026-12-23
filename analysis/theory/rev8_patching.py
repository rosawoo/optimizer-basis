"""Task 4: rank-one patching identity and Proposition 1 (ideal frame), float64 checks.
Writes rev8_patching.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import itertools
import numpy as np
import rev8_common as C


def haar(m, rng):
    Q, R = np.linalg.qr(rng.normal(size=(m, m)))
    return Q * np.sign(np.diag(R))


def recovery(yp, ys, yb):
    return 1 - np.sum((yp - ys) ** 2) / np.sum((yb - ys) ** 2)


def rank_one_checks(rng, trials=500):
    worst = dict(tied=0.0, tied_rotated=0.0, untied=0.0, R_tied=0.0)
    relu_enc = []
    for _ in range(trials):
        m, n = int(rng.integers(2, 12)), int(rng.integers(3, 40))
        W = rng.normal(size=(m, n)); b = rng.normal(size=n) * 0.3
        xb = rng.random(n) * (rng.random(n) < 0.3)
        i = int(rng.integers(n)); a = rng.uniform(0.1, 1)
        xs = xb.copy(); xs[i] += a
        u = W[:, i] / np.linalg.norm(W[:, i])
        hb, hs = W @ xb, W @ xs
        hp = hb + np.outer(u, u) @ (hs - hb)
        worst['tied'] = max(worst['tied'], np.abs(hp - hs).max() / np.abs(hs).max())
        dec = lambda h: np.maximum(W.T @ h + b, 0)
        worst['R_tied'] = max(worst['R_tied'], abs(1 - recovery(dec(hp), dec(hs), dec(hb))) if np.any(dec(hs) != dec(hb)) else 0)
        Q = haar(m, rng)                         # exact change of basis: h' = Q h, W' = Q W
        uq = Q @ u
        hpq = Q @ hb + np.outer(uq, uq) @ (Q @ hs - Q @ hb)
        worst['tied_rotated'] = max(worst['tied_rotated'], np.abs(hpq - Q @ hs).max() / np.abs(hs).max())
        E = rng.normal(size=(m, n))              # untied linear encoder
        ue = E[:, i] / np.linalg.norm(E[:, i])
        hpe = E @ xb + np.outer(ue, ue) @ (E @ xs - E @ xb)
        worst['untied'] = max(worst['untied'], np.abs(hpe - E @ xs).max() / np.abs(E @ xs).max())
        # counterexample: ReLU encoder h = ReLU(E x + c); rank-one patch along E[:,i] is not exact
        c = rng.normal(size=m) * 0.5
        enc = lambda x: np.maximum(E @ x + c, 0)
        hpr = enc(xb) + np.outer(ue, ue) @ (enc(xs) - enc(xb))
        if np.linalg.norm(enc(xs) - enc(xb)) > 0:
            relu_enc.append(np.linalg.norm(hpr - enc(xs)) / np.linalg.norm(enc(xs) - enc(xb)))
    relu_enc = np.array(relu_enc)
    return worst, dict(relu_frac_inexact=float(np.mean(relu_enc > 1e-12)), relu_median_relerr=float(np.median(relu_enc)),
                       relu_max_relerr=float(relu_enc.max()))


def prop1_checks(rng):
    rows = []
    for m in (2, 3, 5):
        for trial in range(20):
            Q = haar(m, rng)
            W = np.hstack([Q, -Q]); n = 2 * m
            for i in range(n):
                a = rng.uniform(0.05, 1)
                xs = np.zeros(n); xs[i] = a
                hs = W @ xs; hb = np.zeros(m)
                dec = lambda h, bb=np.zeros(n): np.maximum(W.T @ h + bb, 0)
                for k in range(m + 1):
                    for S in itertools.combinations(range(m), k):
                        S = list(S)
                        hp = hb.copy(); hp[S] = hs[S]
                        R = recovery(dec(hp), dec(hs), dec(hb))
                        pred = np.sum(W[S, i] ** 2)
                        rows.append(dict(kind='prop1', m=m, i=i, S=len(S), R=R, pred=pred, err=abs(R - pred)))
            # counterexamples: nonzero bias, nonzero baseline, non-antipodal (W = Q only)
            i = 0; a = 0.8
            xs = np.zeros(n); xs[i] = a; hs = W @ xs
            S = [int(np.argmax(np.abs(W[:, i])))]
            bb = np.full(n, -0.1)
            hp = np.zeros(m); hp[S] = hs[S]
            R = recovery(dec(hp, bb), dec(hs, bb), dec(np.zeros(m), bb))
            rows.append(dict(kind='bias=-0.1', m=m, i=i, S=1, R=R, pred=np.sum(W[S, i] ** 2), err=abs(R - np.sum(W[S, i] ** 2))))
            xb = np.zeros(n); xb[1] = 0.6; xs2 = xb.copy(); xs2[i] = a
            hb2, hs2 = W @ xb, W @ xs2
            hp = hb2.copy(); hp[S] = hs2[S]
            R = recovery(dec(hp), dec(hs2), dec(hb2))
            rows.append(dict(kind='baseline x_b=0.6 e_1 (orthogonal feature)', m=m, i=i, S=1, R=R, pred=np.sum(W[S, i] ** 2), err=abs(R - np.sum(W[S, i] ** 2))))
            for nm, xb in (('baseline x_b=0.05 e_1 (orthogonal, small: clipping)', 0.05 * np.eye(n)[1]),
                           ('baseline x_b=0.3 e_{i+m} (antipode)', 0.3 * np.eye(n)[m]),
                           ('baseline x_b=0.6 e_1+0.4 e_{1+m} (orth. pair)', 0.6 * np.eye(n)[1] + 0.4 * np.eye(n)[1 + m])):
                xs2 = xb.copy(); xs2[i] += a
                hb2, hs2 = W @ xb, W @ xs2
                hp = hb2.copy(); hp[S] = hs2[S]
                R = recovery(dec(hp), dec(hs2), dec(hb2))
                rows.append(dict(kind=nm, m=m, i=i, S=1, R=R, pred=np.sum(W[S, i] ** 2), err=abs(R - np.sum(W[S, i] ** 2))))
            Wq = Q.copy()
            decq = lambda h: np.maximum(Wq.T @ h, 0)
            xs3 = np.zeros(m); xs3[i] = a; hs3 = Wq @ xs3
            hp = np.zeros(m); hp[S] = hs3[S]
            R = recovery(decq(hp), decq(hs3), decq(np.zeros(m)))
            rows.append(dict(kind='no antipodes W=Q', m=m, i=i, S=1, R=R, pred=np.sum(Wq[S, i] ** 2), err=abs(R - np.sum(Wq[S, i] ** 2))))
    return rows


if __name__ == '__main__':
    rng = np.random.default_rng(8)
    worst, relu = rank_one_checks(rng)
    print('rank-one patch, max relative error:', worst)
    print('ReLU-encoder counterexample:', relu)
    rows = prop1_checks(rng)
    with open(os.path.join(C.OUT, 'rev8_patching.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for kind in sorted(set(r['kind'] for r in rows)):
        sub = [r for r in rows if r['kind'] == kind]
        print(f'{kind}: n={len(sub)} max|R-sum W^2|={max(r["err"] for r in sub):.3e}  mean={np.mean([r["err"] for r in sub]):.3e}')
