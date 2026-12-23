"""Task 1: sign lemma for m=2, n=4 antipodal frame W = r Q_theta [I, -I], single input x = a e_i,
first (fresh, bias-corrected) Adam step. Writes rev8_sign_lemma_errors.csv,
rev8_sign_table.csv, rev8_finite_step.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import numpy as np
import rev8_common as C

ETA = 1e-3


def g_const(a, r):
    return 4 * a ** 2 * (r ** 2 - 1)


def A(u, g, r, eps):
    return g / (abs(g) * r * u + eps)


def omega_formula(r, theta, a, eps, eta=ETA):
    c, s = np.cos(theta), np.sin(theta)
    g = g_const(a, r)
    return eta * c * s / 4 * (A(c, g, r, eps) - A(s, g, r, eps))


def step_parts(r, theta, a, i, eps, eta=ETA, b=None):
    W = C.frame2(r, theta)
    n = 4
    x = np.zeros(n); x[i] = a
    b = np.zeros(n) if b is None else b
    G, _ = C.grad(W, b, x[:, None], np.ones(n))
    D = C.adam_first_step(G, eta, eps)
    return W, G, D


def error_rows():
    rows = []
    for eps in [1e-8, 1e-6, 1e-4, 1e-2, 1e-1]:
        for r in [0.9, 0.999, 0.999999, 1.000001, 1.001, 1.1]:
            for theta in [1e-4, 1e-2, 0.3, np.pi / 4 - 1e-2, np.pi / 4 - 1e-4]:
                for i in range(4):
                    a = 0.7
                    W, G, D = step_parts(r, theta, a, i, eps)
                    x = np.zeros(4); x[i] = a
                    Gt, _ = C.grad_torch(W, np.zeros(4), x[:, None], np.ones(4))
                    # (a) gradient constant
                    Gf = np.zeros_like(W); Gf[:, i] = g_const(a, r) * W[:, i]
                    err_grad = np.abs(Gt - Gf).max() / max(np.abs(Gf).max(), 1e-300)
                    # (b) omega: formula vs <D,JW>/||JW||^2 vs Sylvester projection
                    om_f = omega_formula(r, theta, a, eps)
                    JW = C.J2 @ W
                    Dt = C.adam_first_step(Gt, ETA, eps)
                    om_ip = np.sum(Dt * JW) / np.sum(JW * JW)
                    T, Om = C.tangent(W, Dt)
                    om_syl = Om[1, 0]
                    # same projection from the closed-form gradient (exact zeros off column i)
                    Tf, Omf = C.tangent(W, C.adam_first_step(Gf, ETA, eps))
                    err_om_syl_cf = abs(Omf[1, 0] - om_f) / abs(om_f)
                    # roundoff in nominally-zero gradient entries, amplified by Adam's normaliser
                    off = np.delete(np.abs(Gt), i, axis=1).max()
                    err_om_ip = abs(om_ip - om_f) / abs(om_f)
                    err_om_syl = abs(om_syl - om_f) / abs(om_f)
                    err_T = np.abs(T - om_f * JW).max() / np.abs(om_f * JW).max()
                    # (c) dF along T: analytic -sin(4 theta) omega vs <gradF,T> vs central difference
                    dF_an = -np.sin(4 * theta) * om_f
                    dF_ip = np.sum(C.gradF(W) * T)
                    h = 1e-5 * min(theta, np.pi / 4 - theta)
                    dF_cd = (C.Fstat(C.frame2(r, theta + h)) - C.Fstat(C.frame2(r, theta - h))) / (2 * h) * om_f
                    rows.append(dict(eps=eps, r=r, theta=theta, col=i, g=g_const(a, r), omega=om_f,
                                     relerr_grad_autodiff=err_grad, relerr_omega_innerprod=err_om_ip,
                                     relerr_omega_sylvester=err_om_syl, relerr_T=err_T,
                                     relerr_omega_sylvester_closedformG=err_om_syl_cf,
                                     autodiff_offcolumn_roundoff=off,
                                     relerr_dF_innerprod=abs(dF_ip - dF_an) / abs(dF_an),
                                     relerr_dF_centraldiff=abs(dF_cd - dF_an) / abs(dF_an),
                                     sign_dF=int(np.sign(dF_an))))
    return rows


def sign_rows():
    rows = []
    cases = [('shrinking r>1', 1.2, 0.3), ('growing r<1', 0.8, 0.3), ('exact fit r=1', 1.0, 0.3),
             ('axis theta=0', 1.2, 0.0), ('equal coord theta=pi/4', 1.2, np.pi / 4)]
    for name, r, theta in cases:
        for i in range(4):
            for eps in [1e-8, 1e-1]:
                W, G, D = step_parts(r, theta, 0.7, i, eps)
                T, _ = C.tangent(W, D)
                dFT = np.sum(C.gradF(W) * T)
                # scalar-normalized step: D = -eta G/(sqrt(mean G^2)+eps)
                Ds = -ETA * G / (np.sqrt(np.mean(G ** 2)) + eps)
                Ts, _ = C.tangent(W, Ds)
                tol = 1e-12 * ETA  # roundoff floor (W^T W = I only to ~1e-16 at r = 1, theta = pi/4)
                rows.append(dict(case=name, col=i, eps=eps, dF_along_T=dFT, sign=int(np.sign(dFT) * (abs(dFT) > tol)),
                                 scalar_norm_T_fro=np.linalg.norm(Ts)))
    # amplitude distribution: single step with a ~ U(0,1) (one input per step): sign is a-independent
    rng = np.random.default_rng(1)
    for r in [1.2, 0.8]:
        vals = []
        for a in rng.random(2000):
            W, G, D = step_parts(r, 0.3, a, int(rng.integers(4)), 1e-8)
            vals.append(np.sum(C.gradF(W) * C.tangent(W, D)[0]))
        vals = np.array(vals)
        rows.append(dict(case=f'a~U(0,1), r={r}, 2000 draws', col=-1, eps=1e-8, dF_along_T=vals.mean(),
                         sign=f'min={vals.min():.3e} max={vals.max():.3e}', scalar_norm_T_fro=np.nan))
    return rows


def finite_rows():
    """Pure rotation exp(omega J) W vs full step W + D: derivative vs total change."""
    from scipy.linalg import expm
    rows = []
    for r in [0.8, 1.2]:
        for theta in [0.002, 0.01, 0.05, 0.3, 0.7]:
            for eta in [1e-3, 1e-2, 1e-1]:
                for eps in [1e-8]:
                    W, G, D = step_parts(r, theta, 0.7, 0, eps, eta=eta)
                    T, Om = C.tangent(W, D)
                    H = D - T
                    om = Om[1, 0]
                    F0 = C.Fstat(W)
                    gF = C.gradF(W)
                    rows.append(dict(r=r, theta=theta, eta=eta, omega=om,
                                     overshoot_limit=(-2 * theta if om < 0 else np.pi / 2 - 2 * theta),
                                     rot_overshoots=bool((om < 0 and om < -2 * theta) or (om > 0 and om > np.pi / 2 - 2 * theta)),
                                     dF_first_T=np.sum(gF * T), dF_first_H=np.sum(gF * H),
                                     dF_rot_exact=C.Fstat(expm(om * C.J2) @ W) - F0,
                                     dF_full_step=C.Fstat(W + D) - F0,
                                     dF_H_only=C.Fstat(W + H) - F0,
                                     # eps->0 prediction for the full step: only column 0 moves, by -eta*sign(g)*(1,1)
                                     full_step_increase_pred=bool(r > 1 and eta < 2 * r * np.sin(theta) * np.cos(theta) / (np.sin(theta) + np.cos(theta))),
                                     full_step_increase_obs=bool(C.Fstat(W + D) > F0)))
    return rows


def write(rows, name):
    with open(os.path.join(C.OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    er = error_rows(); write(er, 'rev8_sign_lemma_errors.csv')
    keys = [k for k in er[0] if k.startswith('relerr')] + ['autodiff_offcolumn_roundoff']
    print('max relative errors over', len(er), 'configs:')
    for k in keys:
        print(f'  {k}: {max(r[k] for r in er):.2e}')
    for eps in sorted(set(r['eps'] for r in er)):
        sub = [r for r in er if r['eps'] == eps]
        print(f'  eps={eps:g}: max relerr omega(Sylvester)={max(r["relerr_omega_sylvester"] for r in sub):.2e}'
              f'  max relerr dF(central diff)={max(r["relerr_dF_centraldiff"] for r in sub):.2e}'
              f'  sign(dF)==sign(r-1) in all: {all(r["sign_dF"] == np.sign(r["r"] - 1) for r in sub)}')
    sr = sign_rows(); write(sr, 'rev8_sign_table.csv')
    for r in sr:
        print(r)
    fr = finite_rows(); write(fr, 'rev8_finite_step.csv')
    print('full-step eps->0 condition matches in all rows:', all(r['full_step_increase_pred'] == r['full_step_increase_obs'] for r in fr))
    for r in fr:
        print({k: (f'{v:.3e}' if isinstance(v, float) else v) for k, v in r.items()})
