"""Task 3: sign certificates for the orbit-tangent drift <grad F, P_T D>.

Bound (Cauchy-Schwarz, P_T self-adjoint):
  |<gF, P_T D> - <gF, P_T D0>| = |<P_T gF, P_T (D - D0)>| <= ||P_T gF|| ||P_T (D - D0)||.
(a) after-the-fact: D = realised step; certificate holds if ||P_T(D-D0)|| < |<gF,P_T D0>|/||P_T gF||,
    in which case sign(<gF,P_T D>) = sign(<gF,P_T D0>) is guaranteed.
(b) predictive (one step ahead): given Adam's state (m, v, t) at frozen W, D = D(G) for a fresh batch G.
    D0 := E_G[D(G)], estimated from N independent batches; X = <gF, P_T D(G)>;
    Chebyshev: P(sign X != sign EX) <= Var X / (EX)^2. Validated on held-out batches.
Model: the paper's L-TMS (n=40, m=10, S=0.99, imp=0.97, B=512), Adam(0.9,0.999,1e-8) on W and b,
lr 3e-3 with 200-step linear warmup (constant afterwards; an illustration, not a paper protocol).
Writes rev8_certificate.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import numpy as np
import rev8_common as C

n, m, S, IMPB, B = 40, 10, 0.99, 0.97, 512
LR, B1, B2, EPS = 3e-3, 0.9, 0.999, 1e-8
imp = IMPB ** np.arange(n)


def batch(rng):
    return rng.random((n, B)) * (rng.random((n, B)) > S)


def adam_D(st, G, eta):
    mW, vW, t = st
    t1 = t + 1
    mm = B1 * mW + (1 - B1) * G
    vv = B2 * vW + (1 - B2) * G * G
    return -eta * (mm / (1 - B1 ** t1)) / (np.sqrt(vv / (1 - B2 ** t1)) + EPS)


def analyse(W, b, st, eta, rng, N=200):
    nrm = np.linalg.norm(W, axis=0)
    cols = np.nonzero(nrm > 0.5 * nrm.max())[0]
    gF = C.gradF(W, cols)
    PgF, _ = C.tangent(W, gF)
    Ds, Xs = [], []
    for _ in range(2 * N):
        G, _ = C.grad(W, b, batch(rng), imp)
        D = adam_D(st, G, eta)
        T, _ = C.tangent(W, D)
        Ds.append(T); Xs.append(np.sum(gF * T))
    Ts = np.array(Ds); X = np.array(Xs)
    fitT, testT, fitX, testX = Ts[:N], Ts[N:], X[:N], X[N:]
    T0 = fitT.mean(0)                    # P_T D0 (P_T linear: mean of projections = projection of mean)
    X0 = np.sum(gF * T0)
    margin = abs(X0) / np.linalg.norm(PgF)
    dist = np.linalg.norm((testT - T0).reshape(N, -1), axis=1)
    cert = dist < margin
    agree = np.sign(testX) == np.sign(X0)
    # vector Chebyshev/Markov vs scalar Chebyshev bounds on P(sign flip)
    vec_bound = np.mean(np.linalg.norm((fitT - T0).reshape(N, -1), axis=1) ** 2) / margin ** 2
    sc_bound = fitX.var(ddof=1) / X0 ** 2
    # bound sanity: |X - X0| <= ||P_T gF|| ||P_T (D - D0)|| for every held-out draw
    lhs = np.abs(testX - X0); rhs = np.linalg.norm(PgF) * dist
    # window version: sum of X over K future steps at frozen W (state evolves, W frozen), R replicates
    K, R = 100, 24
    sums = []
    for _ in range(R):
        mW, vW, t = st
        tot = 0.0
        for k in range(K):
            G, _ = C.grad(W, b, batch(rng), imp)
            t += 1
            mW = B1 * mW + (1 - B1) * G; vW = B2 * vW + (1 - B2) * G * G
            D = -eta * (mW / (1 - B1 ** t)) / (np.sqrt(vW / (1 - B2 ** t)) + EPS)
            tot += np.sum(gF * C.tangent(W, D)[0])
        sums.append(tot)
    sums = np.array(sums)
    fs, ts = sums[:R // 2], sums[R // 2:]
    wmean = fs.mean()
    return dict(n_cols=len(cols), F=C.Fstat(W, cols), X0=X0, X_sd=fitX.std(ddof=1),
                margin=margin, frac_certified=cert.mean(), agree_given_certified=(agree[cert].mean() if cert.any() else np.nan),
                frac_sign_agree=agree.mean(), cheb_scalar_bound=min(1.0, sc_bound),
                cheb_vector_bound=min(1.0, vec_bound), emp_flip=1 - agree.mean(),
                bound_violations=int(np.sum(lhs > rhs * (1 + 1e-9) + 1e-18)),
                win100_mean=wmean, win100_sd=fs.std(ddof=1),
                win100_cheb=min(1.0, fs.var(ddof=1) / wmean ** 2),
                win100_heldout_agree=float(np.mean(np.sign(ts) == np.sign(wmean))))


if __name__ == '__main__':
    rng = np.random.default_rng(6)
    W = rng.normal(size=(m, n)) / np.sqrt(n)
    b = np.zeros(n)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros(n); vb = np.zeros(n)
    checkpoints = {1, 20, 100, 300, 1000, 3000, 6000}
    rows = []
    arng = np.random.default_rng(7)
    for t in range(0, 6001):
        eta = LR * min(1.0, (t + 1) / 200)
        if t in checkpoints:
            r = analyse(W, b, (mW, vW, t), eta, arng)
            r = dict(step=t, **r)
            rows.append(r)
            print({k: (f'{v:.3e}' if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        G, gb = C.grad(W, b, batch(rng), imp)
        mW = B1 * mW + (1 - B1) * G; vW = B2 * vW + (1 - B2) * G * G
        mb = B1 * mb + (1 - B1) * gb; vb = B2 * vb + (1 - B2) * gb * gb
        k = t + 1
        W = W - eta * (mW / (1 - B1 ** k)) / (np.sqrt(vW / (1 - B2 ** k)) + EPS)
        b = b - eta * (mb / (1 - B1 ** k)) / (np.sqrt(vb / (1 - B2 ** k)) + EPS)
    with open(os.path.join(C.OUT, 'rev8_certificate.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
