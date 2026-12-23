"""Task 5: Sigma-metric orbit projection; data second moments; stored C2 weights; the M-metric
(Adam preconditioner) identity. Writes rev8_sigma_metric.csv and rev8_sigma_stored.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import numpy as np
import rev8_common as C


def skew_basis(m):
    out = []
    for a in range(m):
        for c in range(a + 1, m):
            E = np.zeros((m, m)); E[a, c] = 1; E[c, a] = -1
            out.append(E)
    return out


def sigma_checks(rng, trials=200):
    worst = dict(sylv_vs_lstsq=0.0, sigma_orth=0.0, reduce_I=0.0, reduce_cI=0.0)
    for _ in range(trials):
        m, n = int(rng.integers(2, 8)), int(rng.integers(2, 20))
        W = rng.normal(size=(m, n)); D = rng.normal(size=(m, n))
        A = rng.normal(size=(n, n)); Sig = A @ A.T / n + 0.1 * np.eye(n)
        T, Om = C.tangent(W, D, Sig)
        T2, _ = C.tangent_lstsq(W, D, Sig)
        worst['sylv_vs_lstsq'] = max(worst['sylv_vs_lstsq'], np.abs(T - T2).max() / np.abs(T2).max())
        R = D - T
        ip = [abs(np.trace(R @ Sig @ (E @ W).T)) for E in skew_basis(m)]
        worst['sigma_orth'] = max(worst['sigma_orth'], max(ip) / (np.linalg.norm(D) * np.linalg.norm(W) * np.linalg.norm(Sig)))
        TI, _ = C.tangent(W, D, np.eye(n)); TF, _ = C.tangent(W, D)
        worst['reduce_I'] = max(worst['reduce_I'], np.abs(TI - TF).max() / np.abs(TF).max())
        Tc, _ = C.tangent(W, D, 3.7 * np.eye(n))
        worst['reduce_cI'] = max(worst['reduce_cI'], np.abs(Tc - TF).max() / np.abs(TF).max())
    return worst


def data_sigma(n, S, corr_pairs=False, c=0.0):
    """Uncentred E[x x^T], x_i = z_i a_i, a_i ~ U(0,1), P(z_i=1) = p = 1-S:
    diag p/3, off-diag p^2/4  =>  Sigma = (p/3 - p^2/4) I + (p^2/4) 1 1^T.
    corr_pairs: features (2k, 2k+1) share activity with mixture weight c (as rev8_common.enumerate_law):
    P(both active) = c p + (1-c) p^2."""
    p = 1 - S
    Sig = np.full((n, n), p * p / 4)
    np.fill_diagonal(Sig, p / 3)
    if corr_pairs:
        for k in range(0, n - 1, 2):
            Sig[k, k + 1] = Sig[k + 1, k] = (c * p + (1 - c) * p * p) / 4
    return Sig


def data_sigma_mc(n, S, rng, N=400000, c=0.0):
    p = 1 - S
    z = rng.random((N, n)) < p
    if c:
        same = rng.random((N, n // 2)) < c
        for k in range(n // 2):
            z[same[:, k], 2 * k + 1] = z[same[:, k], 2 * k]
    x = z * rng.random((N, n))
    return x.T @ x / N


def stored_checks(rng, seeds=(7800, 7801, 7802, 7803)):
    """C2 (n=40, m=20, S=0.99, imp=0.97^i): stored weights from results/v7_final (read-only).
    Compares the data-Sigma (uncentred) projection with the Frobenius one for three proposals:
    random D, a minibatch gradient, and (at the stored step-12000 optimizer state) Adam's proposal
    -m_hat/(sqrt(v_hat)+eps). The centred covariance (p/3 - p^2/4) I gives exactly the Frobenius projection."""
    root = os.path.join(os.path.dirname(os.path.dirname(C.OUT)), 'results', 'v7_final')
    n, S = 40, 0.99
    p = 1 - S
    Sig = data_sigma(n, S)
    Cov = (p / 3 - p * p / 4) * np.eye(n)
    imp = 0.97 ** np.arange(n)
    rows = []
    for sd in seeds:
        f = os.path.join(root, f'C2__Dbase__s{sd}.npz')
        if not os.path.exists(f):
            continue
        d = np.load(f)
        W = d['W'][-1, 0].astype(np.float64); b = d['b'][-1, 0, :, 0].astype(np.float64)
        X = rng.random((n, 512)) * (rng.random((n, 512)) > S)
        G, _ = C.grad(W, b, X, imp)
        cases = [('last snapshot (t=18000, adam arm), random D', W, rng.normal(size=W.shape)),
                 ('last snapshot (t=18000, adam arm), batch gradient', W, G)]
        W12 = d['st12000_W'].astype(np.float64)
        tb = float(d['st12000_tbc'])
        mh = d['st12000_MW'] / (1 - 0.9 ** tb); vh = d['st12000_VW'] / (1 - 0.999 ** tb)
        cases.append(('stored step-12000 state, Adam proposal', W12, -mh / (np.sqrt(vh) + 1e-8)))
        for name, Wc, D in cases:
            Ts, _ = C.tangent(Wc, D, Sig); Tf, _ = C.tangent(Wc, D); Tc, _ = C.tangent(Wc, D, Cov)
            nrm = np.linalg.norm(Wc, axis=0); cols = np.nonzero(nrm > 0.5 * nrm.max())[0]
            gF = C.gradF(Wc, cols)
            row = dict(seed=sd, case=name,
                       W1_over_W=float(np.linalg.norm(Wc.sum(1)) / np.linalg.norm(Wc)),
                       Tfro_over_D=float(np.linalg.norm(Tf) / np.linalg.norm(D)),
                       Tsigma_over_D=float(np.linalg.norm(Ts) / np.linalg.norm(D)),
                       diff_over_D=float(np.linalg.norm(Ts - Tf) / np.linalg.norm(D)),
                       diff_centred_over_D=float(np.linalg.norm(Tc - Tf) / np.linalg.norm(D)),
                       rel_diff_T=float(np.linalg.norm(Ts - Tf) / max(np.linalg.norm(Tf), 1e-300)),
                       dF_fro=float(np.sum(gF * Tf)), dF_sigma=float(np.sum(gF * Ts)))
            rows.append(row); print(row)
    return rows


def m_metric(rng, T=300, eta=1e-3):
    """beta1 = 0: <D, Omega W>_M = -eta <G, Omega W> = 0, M = diag(sqrt(v_hat)+eps).
    beta1 > 0: <D_t, Omega W_t>_M = -eta sum_s w_s <G_s, Omega (W_t - W_s)>, nonzero in general."""
    n, m = 12, 4
    X = lambda: rng.random((n, 64)) * (rng.random((n, 64)) > 0.7)
    imp = 0.9 ** np.arange(n)
    out = {}
    for b1 in (0.0, 0.9):
        W = rng.normal(size=(m, n)) / np.sqrt(n); b = np.zeros(n)
        M1 = np.zeros_like(W); V = np.zeros_like(W)
        hist = []
        worst_rel, worst_ident, worst_bound_ratio, typical = 0.0, 0.0, 0.0, []
        for t in range(1, T + 1):
            G, gb = C.grad(W, b, X(), imp)
            hist.append((G, W.copy()))
            M1 = b1 * M1 + (1 - b1) * G; V = 0.999 * V + 0.001 * G * G
            mh = M1 / (1 - b1 ** t) if b1 else M1
            Mdiag = np.sqrt(V / (1 - 0.999 ** t)) + 1e-8
            D = -eta * mh / Mdiag
            Om = rng.normal(size=(m, m)); Om = Om - Om.T
            lhs = np.sum(D * Mdiag * (Om @ W))
            scale = eta * np.linalg.norm(mh) * np.linalg.norm(Om @ W)
            worst_rel = max(worst_rel, abs(lhs) / scale); typical.append(abs(lhs) / scale)
            if b1:
                w = (1 - b1) * b1 ** (t - np.arange(1, t + 1)) / (1 - b1 ** t)
                ident = -eta * sum(ws * np.sum(Gs * (Om @ (W - Ws))) for ws, (Gs, Ws) in zip(w, hist))
                worst_ident = max(worst_ident, abs(lhs - ident) / scale)  # relative to eta ||m_hat|| ||Omega W||
                bound = eta * np.linalg.norm(Om, 2) * sum(ws * np.linalg.norm(Gs) * np.linalg.norm(W - Ws) for ws, (Gs, Ws) in zip(w, hist))
                if bound > 0:
                    worst_bound_ratio = max(worst_bound_ratio, abs(lhs) / bound)
            W = W + D
            b = b - eta * gb
        out[b1] = dict(max_rel_M_inner=worst_rel, median_rel_M_inner=float(np.median(typical)),
                       ident_relerr=worst_ident, max_lhs_over_bound=worst_bound_ratio)
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(9)
    w = sigma_checks(rng)
    print('Sigma projection checks (max rel. errors):', w)
    rows = []
    for (n, S, c) in [(6, 0.7, 0.0), (6, 0.7, 0.6), (40, 0.99, 0.0)]:
        Sig = data_sigma(n, S, corr_pairs=bool(c), c=c)
        Smc = data_sigma_mc(n, S, rng, c=c)
        off = Sig - np.diag(np.diag(Sig))
        m = 3 if n == 6 else 20
        Wr = rng.normal(size=(m, n)); D = rng.normal(size=(m, n))
        Tr_s, _ = C.tangent(Wr, D, Sig); Tr_f, _ = C.tangent(Wr, D)
        if n == 2 * m:
            Q = np.linalg.qr(rng.normal(size=(m, m)))[0]; Wf = np.hstack([Q, -Q])
            Tf_s, _ = C.tangent(Wf, D, Sig); Tf_f, _ = C.tangent(Wf, D)
            dframe = float(np.linalg.norm(Tf_s - Tf_f) / np.linalg.norm(Tf_f))
        else:
            dframe = np.nan
        row = dict(n=n, S=S, corr_c=c, diag=Sig[0, 0], offdiag=Sig[0, 1], offdiag_far=Sig[0, -1],
                   mc_maxabs_err=float(np.abs(Sig - Smc).max()),
                   rel_offdiag=float(np.linalg.norm(off) / np.linalg.norm(Sig)),
                   proj_diff_random_W=float(np.linalg.norm(Tr_s - Tr_f) / np.linalg.norm(Tr_f)),
                   proj_diff_antipodal_frame=dframe)
        rows.append(row); print(row)
    stored = stored_checks(rng)
    mm = m_metric(rng)
    print('M-metric identity:', mm)
    with open(os.path.join(C.OUT, 'rev8_sigma_metric.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    if stored:
        with open(os.path.join(C.OUT, 'rev8_sigma_stored.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(stored[0].keys()))
            wr.writeheader(); wr.writerows(stored)
