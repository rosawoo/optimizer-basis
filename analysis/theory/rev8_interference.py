"""Task 2(ii): drift near fit with interference, exact expectations over a discrete data law.

Data law: each feature active independently w.p. p (or with one correlated pair), active amplitude
uniform on K midpoints of (0,1) (a discretised U(0,1)). W is held fixed (frozen-W analysis).
Exact ties of preactivations (possible under any discrete law) use ReLU'(0)=0 deterministically
(rev8_common._snap). Idealisations of Adam's proposal at frozen W, per coordinate:
  (I)   expected moments:   D = -eta mu / (sqrt(E[Gbar^2]) + eps),  Gbar = minibatch mean of B samples;
  (I')  (I) + second-order correction for the m-v correlation of Adam(beta1, beta2) at stationarity:
        E[m f(v)] ~ mu f(vbar) + f'(vbar) c_beta Cov(Gbar, Gbar^2) + mu f''(vbar) Var(v)/2,
        f(v) = 1/(sqrt v + eps), c_beta = (1-b1)(1-b2)/(1-b1 b2), Var(v) = (1-b2)/(1+b2) Var(Gbar^2);
  (II)  sign-mean, beta1 = beta2 = 0, B = 1:  D = -eta E[G/(|G|+eps)]  (exact);
  (III) actual Adam(b1, b2, 1e-8) on i.i.d. minibatches at frozen W, time-averaged (Monte Carlo,
        independent chains, SE across chains).
Reports dF := <grad F, T(D)> with T the Frobenius orbit-tangent projection.
Writes rev8_interference.csv, rev8_interference_mc.csv, rev8_interference_ordering.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import sys
import numpy as np
from scipy.optimize import minimize, brentq
import rev8_common as C

ETA, EPS = 1e-3, 1e-8


def rotm(m, theta):
    R = np.eye(m); R[:2, :2] = C.rot(theta)
    return R


def directions(m, theta, delta=0.0):
    """Unit columns of R_theta [I_m, -I_m] (R_theta rotates the (e1,e2) plane); feature 1 and its
    antipode tilted by delta inside that plane (nonorthogonality)."""
    U = np.hstack([np.eye(m), -np.eye(m)])
    if delta:
        v = np.array([-np.sin(delta), np.cos(delta)] + [0] * (m - 2))
        U[:, 1] = v; U[:, 1 + m] = -v
    return rotm(m, theta) @ U


def moments(W, b, imp, X, pr):
    Gs, _ = C.per_sample_grads(W, b, X, imp)
    EG = np.einsum('k,kmn->mn', pr, Gs)
    EG2 = np.einsum('k,kmn->mn', pr, Gs ** 2)
    return Gs, EG, EG2


def common_fit(U, b, imp, X, pr):
    def gam(r):
        W = U * r
        _, EG, _ = moments(W, b, imp, X, pr)
        return np.sum(EG * W)
    return brentq(gam, 0.5, 2.0, xtol=1e-15)


def fit_scales(U, b, imp, X, pr, r0):
    """Per-column scales minimising the expected loss with directions U fixed (start: common fit)."""
    n = U.shape[1]

    def f(lr):
        W = U * np.exp(lr)
        _, EG, _ = moments(W, b, imp, X, pr)
        return C.expected_loss(W, b, X, pr, imp), np.sum(EG * W, 0)
    res = minimize(f, np.full(n, np.log(r0)), jac=True, method='L-BFGS-B',
                   options=dict(gtol=1e-14, ftol=1e-16, maxiter=5000))
    return np.exp(res.x), res


def drift_I(EG, EG2, Bsz):
    return -ETA * EG / (np.sqrt(EG ** 2 + (EG2 - EG ** 2) / Bsz) + EPS)


def coord_moments(Gs, pr, Bsz):
    mu = np.einsum('k,kmn->mn', pr, Gs)
    c = Gs - mu
    s2 = np.einsum('k,kmn->mn', pr, c ** 2)
    k3 = np.einsum('k,kmn->mn', pr, c ** 3)
    m4 = np.einsum('k,kmn->mn', pr, c ** 4)
    k4 = m4 - 3 * s2 ** 2
    B = Bsz
    EG2 = mu ** 2 + s2 / B
    EG3 = mu ** 3 + 3 * mu * s2 / B + k3 / B ** 2
    c4 = k4 / B ** 3 + 3 * s2 ** 2 / B ** 2
    EG4 = mu ** 4 + 6 * mu ** 2 * s2 / B + 4 * mu * k3 / B ** 2 + c4
    return mu, EG2, EG3 - mu * EG2, EG4 - EG2 ** 2


def drift_Iprime(Gs, pr, Bsz, b1, b2):
    mu, v, cov, varG2 = coord_moments(Gs, pr, Bsz)
    sv = np.sqrt(v)
    f = 1 / (sv + EPS)
    f1 = -0.5 / sv / (sv + EPS) ** 2
    f2 = 0.25 / sv ** 3 / (sv + EPS) ** 2 + 0.5 / v / (sv + EPS) ** 3
    cb = (1 - b1) * (1 - b2) / (1 - b1 * b2)
    varv = (1 - b2) / (1 + b2) * varG2
    return -ETA * (mu * f + f1 * cb * cov + 0.5 * mu * f2 * varv)


def drift_II(Gs, pr):
    return -ETA * np.einsum('k,kmn->mn', pr, Gs / (np.abs(Gs) + EPS))


def batched_grad(W, b, Xb, imp):
    """Xb (ch, n, B) -> G (ch, m, n); W, b, imp shared."""
    H = np.einsum('mn,cnb->cmb', W, Xb)
    P = C._snap(np.einsum('mn,cmb->cnb', W, H) + b[None, :, None])
    Y = np.maximum(P, 0)
    Dl = 2.0 * imp[None, :, None] * (Y - Xb) * (P > 0) / Xb.shape[2]
    return np.einsum('cmb,cnb->cmn', H, Dl) + np.einsum('mn,cnb,cqb->cmq', W, Dl, Xb)


def drift_III(W, b, imp, X, pr, Bsz, T, burn, rng, b1=0.9, b2=0.999, nch=32, chunk=500):
    m, n = W.shape
    M = np.zeros((nch, m, n)); V = np.zeros((nch, m, n)); acc = np.zeros((nch, m, n))
    t = 0
    while t < T:
        idx = rng.choice(len(pr), size=(chunk, nch, Bsz), p=pr)
        for k in range(chunk):
            t += 1
            G = batched_grad(W, b, X[:, idx[k]].transpose(1, 0, 2), imp)
            M = b1 * M + (1 - b1) * G
            V = b2 * V + (1 - b2) * G * G
            D = -ETA * (M / (1 - b1 ** t)) / (np.sqrt(V / (1 - b2 ** t)) + EPS)
            if t > burn:
                acc += D
    acc /= (T - burn)
    vals = np.array([dF_T(W, a) for a in acc])
    return dF_T(W, acc.mean(0)), float(vals.std(ddof=1) / np.sqrt(nch))


def dF_T(W, D):
    T, _ = C.tangent(W, D)
    return float(np.sum(C.gradF(W) * T))


SCEN = {
    'S0 symmetric m=2': dict(m=2),
    'S1 importance 0.9^i': dict(m=2, imp=0.9),
    'S2a bias -0.05': dict(m=2, bias=-0.05),
    'S2b bias +0.05': dict(m=2, bias=+0.05),
    'S3 nonorthogonal delta=0.15': dict(m=2, delta=0.15),
    'S4 correlated pair (0,1) c=0.5': dict(m=2, corr=(0, 1, 0.5)),
    'S4b correlated antipodes (0,2) c=0.5': dict(m=2, corr=(0, 2, 0.5)),
    'S5 m=3 plane': dict(m=3),
}


def setup(cfg, p, K):
    m = cfg['m']; n = 2 * m
    imp = cfg.get('imp', 1.0) ** np.arange(n)
    b = np.full(n, cfg.get('bias', 0.0))
    X, pr = C.enumerate_law(n, p, levels=C.grid_levels(K if m == 2 else max(2, K // 2)), corr=cfg.get('corr'))
    return m, n, imp, b, X, pr


def run(p_list=(0.05, 0.3), thetas=(0.1, 0.3, 0.6), rrel=(0.95, 1.0, 1.05), Bsz=8, K=8):
    rows = []
    for name, cfg in SCEN.items():
        for p in p_list:
            m, n, imp, b, X, pr = setup(cfg, p, K)
            for th in thetas:
                U = directions(m, th, cfg.get('delta', 0.0))
                rc = common_fit(U, b, imp, X, pr)
                rstar, res = fit_scales(U, b, imp, X, pr, rc)
                for rr in rrel:
                    W = U * (rstar * rr)
                    Gs, EG, EG2 = moments(W, b, imp, X, pr)
                    row = dict(scenario=name, p=p, theta=th, r_rel=rr,
                               rstar=' '.join(f'{v:.5f}' for v in rstar),
                               percol_spread=float(np.ptp(rstar)),
                               EG_norm=float(np.linalg.norm(EG)),
                               EG_tangential_norm=float(np.linalg.norm(C.tangent(W, EG)[0])),
                               EG_nonradial_norm=float(np.linalg.norm(EG - np.sum(EG * W, 0) / np.sum(W * W, 0) * W)),
                               dF_I_B1=dF_T(W, drift_I(EG, EG2, 1)), dF_I_B8=dF_T(W, drift_I(EG, EG2, Bsz)),
                               dF_Iprime_B8=dF_T(W, drift_Iprime(Gs, pr, Bsz, 0.9, 0.999)),
                               dF_II_B1=dF_T(W, drift_II(Gs, pr)))
                    rows.append(row)
                    print({k: (f'{v:.3e}' if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return rows


def ordering_check(p=0.3, K=8, Bsz=8):
    """Symmetric frame off fit: E[G] = gamma W, Var(G[:,k]) = diag(s_rad^2, s_tan^2) in the column's
    own frame. Predicted: drift sign of (I) is the lemma's sign iff gamma^2 r^2 B > s_tan^2 - s_rad^2."""
    cfg = SCEN['S0 symmetric m=2']
    m, n, imp, b, X, pr = setup(cfg, p, K)
    rows = []
    for th in (0.1, 0.3, 0.6):
        U = directions(2, th)
        rc = common_fit(U, b, imp, X, pr)
        for rr in np.linspace(0.9, 1.1, 21):
            if abs(rr - 1) < 1e-12:
                continue
            W = U * rc * rr
            Gs, EG, EG2 = moments(W, b, imp, X, pr)
            r = rc * rr
            gam = np.sum(EG[:, 0] * W[:, 0]) / r ** 2
            u = W[:, 0] / r; t = C.J2 @ u
            srad = np.sum(pr * (Gs[:, :, 0] @ u - gam * r) ** 2)
            stan = np.sum(pr * (Gs[:, :, 0] @ t) ** 2)
            for Bq in (1, Bsz, 512):
                dI = dF_T(W, drift_I(EG, EG2, Bq))
                lemma_sign = np.sign(gam)            # shrinking (gamma>0) -> aligning
                pred = lemma_sign * np.sign(gam ** 2 * r ** 2 * Bq - (stan - srad))
                rows.append(dict(theta=th, r_rel=rr, B=Bq, gamma=gam, s_rad2=srad, s_tan2=stan,
                                 nonradial_EG=float(np.abs(EG - (np.sum(EG * W, 0) / r ** 2) * W).max()),
                                 dF_I=dI, pred_sign=int(pred), obs_sign=int(np.sign(dI)),
                                 lemma_sign=int(lemma_sign)))
    return rows


def delta_sweep(p=0.3, th=0.3, K=8):
    """Exact (I), (I') at the per-column fit as the frame's orthogonality is broken by delta."""
    rows = []
    for delta in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.25):
        cfg = dict(m=2, delta=delta)
        m, n, imp, b, X, pr = setup(cfg, p, K)
        U = directions(2, th, delta)
        rstar, _ = fit_scales(U, b, imp, X, pr, common_fit(U, b, imp, X, pr))
        for rr in (0.95, 1.0, 1.05):
            W = U * rstar * rr
            Gs, EG, EG2 = moments(W, b, imp, X, pr)
            rows.append(dict(delta=delta, p=p, theta=th, r_rel=rr, dF_I=dF_T(W, drift_I(EG, EG2, 8)),
                             dF_Iprime=dF_T(W, drift_Iprime(Gs, pr, 8, 0.9, 0.999)),
                             dF_II=dF_T(W, drift_II(Gs, pr))))
            print(rows[-1], flush=True)
    return rows


def mc_rows(rng, T=80000, burn=5000, extra=False):
    """MC check of (I)/(I') against actual Adam at frozen W."""
    rows = []
    jobs = []
    if extra:   # sign reversals predicted by the exact table (rev8_interference.csv)
        jobs = [('S2b bias +0.05', 0.05, 0.3, 1.0, 0.9, 0.999), ('S2b bias +0.05', 0.05, 0.6, 1.0, 0.9, 0.999)]
        T = 200000
    for b2 in ((0.9, 0.99, 0.999) if not extra else ()):
        for b1 in (0.0, 0.9):
            jobs.append(('S0 symmetric m=2', 0.3, 0.3, 1.0, b1, b2))
    for name in (SCEN if not extra else ()):
        if SCEN[name]['m'] == 2:
            for rr in (0.95, 1.0, 1.05):
                jobs.append((name, 0.3, 0.3, rr, 0.9, 0.999))
    for name, p, th, rr, b1, b2 in jobs:
        cfg = SCEN[name]
        m, n, imp, b, X, pr = setup(cfg, p, 8)
        U = directions(m, th, cfg.get('delta', 0.0))
        rstar, _ = fit_scales(U, b, imp, X, pr, common_fit(U, b, imp, X, pr))
        W = U * rstar * rr
        Gs, EG, EG2 = moments(W, b, imp, X, pr)
        d3, se = drift_III(W, b, imp, X, pr, 8, T, burn, rng, b1=b1, b2=b2)
        row = dict(scenario=name, p=p, theta=th, r_rel=rr, beta1=b1, beta2=b2,
                   dF_I=dF_T(W, drift_I(EG, EG2, 8)), dF_Iprime=dF_T(W, drift_Iprime(Gs, pr, 8, b1, b2)),
                   dF_III=d3, dF_III_se=se, z_I=(d3 - dF_T(W, drift_I(EG, EG2, 8))) / se,
                   z_Iprime=(d3 - dF_T(W, drift_Iprime(Gs, pr, 8, b1, b2))) / se)
        rows.append(row)
        print({k: (f'{v:.3e}' if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return rows


def write(rows, name):
    with open(os.path.join(C.OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('all', 'exact'):
        write(run(), 'rev8_interference.csv')
    if what in ('all', 'ordering'):
        o = ordering_check(); write(o, 'rev8_interference_ordering.csv')
        print('ordering prediction correct in', sum(r['pred_sign'] == r['obs_sign'] for r in o), 'of', len(o),
              '; rows where (I) reverses the lemma sign:', sum(r['obs_sign'] != r['lemma_sign'] for r in o),
              '; max nonradial E[G]:', max(r['nonradial_EG'] for r in o))
    if what in ('all', 'mc'):
        write(mc_rows(np.random.default_rng(5)), 'rev8_interference_mc.csv')
    if what == 'mc2':
        write(mc_rows(np.random.default_rng(11), extra=True), 'rev8_interference_mc2.csv')
    if what == 'delta':
        write(delta_sweep(), 'rev8_interference_delta.csv')
