"""Task 2(i): Adam's EMA moments with isolated inputs.

(A) Frozen W: G_t[:,k] = g_{k,t} W[:,k]  =>  m_hat = W * gbar1, v_hat = W^2 * gbar2 (per column),
    so D = -eta W gbar1 / (|W| sqrt(gbar2) + eps): the single-step lemma with g -> gbar1, |g| -> sqrt(gbar2).
(B) Moving W: exact (non-asymptotic) bound on |omega - omega0| from the residuals
    E_s = G_s - gcoef_s * W_t, and an empirical check during actual Adam training.
Writes rev8_ema_frozen.csv and rev8_ema_moving.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import numpy as np
import rev8_common as C

B1, B2, EPS = 0.9, 0.999, 1e-8


def ema_weights(t, beta):
    """Bias-corrected EMA weights over steps 1..t (sum to 1)."""
    w = (1 - beta) * beta ** (t - np.arange(1, t + 1))
    return w / (1 - beta ** t)


def frame_cols(rs, theta):
    Q = C.rot(theta)
    return np.hstack([rs[0] * Q[:, :1], rs[1] * Q[:, 1:], -rs[2] * Q[:, :1], -rs[3] * Q[:, 1:]])


def iso_grad(W, i, a):
    x = np.zeros(W.shape[1]); x[i] = a
    G, _ = C.grad(W, np.zeros(W.shape[1]), x[:, None], np.ones(W.shape[1]))
    return G


def omega_of(W, D):
    JW = C.J2 @ W
    return np.sum(D * JW) / np.sum(JW * JW)


def part_A(rng, trials=300):
    rows = []
    for trial in range(trials):
        kind = trial % 3
        rs = rng.uniform(1.05, 1.3, 4) if kind == 0 else (rng.uniform(0.7, 0.95, 4) if kind == 1 else rng.uniform(0.7, 1.3, 4))
        theta = rng.uniform(0.02, np.pi / 4 - 0.02)
        W = frame_cols(rs, theta)
        t = int(rng.integers(1, 400))
        # isolated inputs; per-column amplitudes; optionally a regime switch so that the
        # latest g and the EMA mean disagree in sign (frozen W: emulate via random r-signs per step)
        opt = C.Adam(W.shape, B1, B2, EPS)
        gseq = np.zeros((t, 4))
        flip = rng.random() < 0.5
        for s in range(t):
            i = int(rng.integers(4)); a = rng.random()
            G = iso_grad(W, i, a)
            if flip and s > t - 8:       # last 8 steps: synthetic opposite-sign gradients g -> -g
                G = -1.0 * G
            gseq[s, i] = np.sum(G[:, i] * W[:, i]) / np.sum(W[:, i] ** 2)
            D = opt.step(G, 1e-3)
        w1, w2 = ema_weights(t, B1), ema_weights(t, B2)
        g1 = w1 @ gseq; g2 = w2 @ gseq ** 2
        D0 = -1e-3 * W * g1 / (np.abs(W) * np.sqrt(g2) + EPS)
        om, om0 = omega_of(W, D), omega_of(W, D0)
        # lemma prediction: omega = eta c s sum_k r_k^2 (A_k(c)-A_k(s)) / sum_k r_k^2
        c, s = np.cos(theta), np.sin(theta)
        Ak = lambda u: g1 / (np.sqrt(g2) * rs * u + EPS)
        om_formula = 1e-3 * c * s * np.sum(rs ** 2 * (Ak(c) - Ak(s))) / np.sum(rs ** 2)
        tail_g = gseq[-1][np.nonzero(gseq[-1])[0]]
        rows.append(dict(trial=trial, t=t, theta=theta, flip=flip,
                         relerr_D=np.abs(D - D0).max() / np.abs(D0).max(),
                         relerr_omega_formula=abs(om - om_formula) / abs(om_formula),
                         sign_omega=int(np.sign(om)),
                         all_g1_pos=bool(np.all(g1 > 0)), all_g1_neg=bool(np.all(g1 < 0)),
                         latest_g_sign=int(np.sign(tail_g[0])) if len(tail_g) else 0,
                         lemma_sign_ok=bool((np.all(g1 > 0) and om < 0) or (np.all(g1 < 0) and om > 0)
                                            or not (np.all(g1 > 0) or np.all(g1 < 0)))))
    return rows


def part_B(rng, T=3000, lr=1e-3, r0=1.3, theta0=0.3, batch=4):
    """Actual Adam training on isolated inputs (each minibatch: `batch` single-feature inputs)."""
    W = C.frame2(r0, theta0)
    opt = C.Adam(W.shape, B1, B2, EPS)
    hist = []
    rows = []
    for t in range(1, T + 1):
        X = np.zeros((4, batch))
        X[rng.integers(4, size=batch), np.arange(batch)] = rng.random(batch)
        G, _ = C.grad(W, np.zeros(4), X, np.ones(4))
        hist.append(G)
        D = opt.step(G, lr)
        if t % 25 == 0 or t <= 5:
            Hs = np.stack(hist)                                     # (t,m,n)
            n2 = np.sum(W ** 2, 0)
            gco = np.einsum('tmn,mn->tn', Hs, W) / n2               # projection coefficient on current column
            E = Hs - gco[:, None, :] * W[None]
            w1, w2 = ema_weights(t, B1), ema_weights(t, B2)
            g1 = w1 @ gco; g2 = w2 @ gco ** 2
            e1 = np.einsum('t,tmn->mn', w1, np.abs(E))
            e2 = np.sqrt(np.einsum('t,tmn->mn', w2, E ** 2))
            den0 = np.abs(W) * np.sqrt(g2) + EPS
            D0 = -lr * W * g1 / den0
            ok = den0 > e2
            bD = np.where(ok, lr * (e1 / np.maximum(den0 - e2, 1e-300)
                                    + np.abs(W * g1) * e2 / (den0 * np.maximum(den0 - e2, 1e-300))), np.inf)
            JW = C.J2 @ W
            om, om0 = omega_of(W, D), omega_of(W, D0)
            bound = np.sum(bD * np.abs(JW)) / np.sum(JW * JW)
            dF = np.sum(C.gradF(W) * C.tangent(W, D)[0])
            rows.append(dict(step=t, r_mean=float(np.sqrt(n2).mean()), F=C.Fstat(W), omega=om, omega0=om0,
                             abs_err=abs(om - om0), bound=bound, bound_holds=bool(abs(om - om0) <= bound * (1 + 1e-9)),
                             sign_certified=bool(bound < abs(om0)), sign_agree=bool(np.sign(om) == np.sign(om0)),
                             g1_signs=''.join('+' if v > 0 else '-' for v in g1), dF_along_T=dF))
        W = W + D
    return rows


def write(rows, name):
    with open(os.path.join(C.OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    rng = np.random.default_rng(2)
    A = part_A(rng); write(A, 'rev8_ema_frozen.csv')
    print('A: max relerr D vs EMA formula', max(r['relerr_D'] for r in A),
          ' max relerr omega formula', max(r['relerr_omega_formula'] for r in A))
    uni = [r for r in A if r['all_g1_pos'] or r['all_g1_neg']]
    print('A: trials with uniform sign(gbar1):', len(uni), ' lemma sign holds in all:', all(r['lemma_sign_ok'] for r in A))
    dis = [r for r in uni if r['latest_g_sign'] != 0 and
           ((r['all_g1_pos'] and r['latest_g_sign'] < 0) or (r['all_g1_neg'] and r['latest_g_sign'] > 0))]
    print('A: uniform-sign trials where latest g opposes EMA mean:', len(dis),
          ' omega sign follows EMA mean in all of them:', all(r['lemma_sign_ok'] for r in dis))
    for r0 in [1.3, 0.7]:
        Bm = part_B(np.random.default_rng(3), r0=r0); write(Bm, f'rev8_ema_moving_r{r0}.csv')
        print(f'B (r0={r0}): rows', len(Bm), ' bound holds in all:', all(r['bound_holds'] for r in Bm),
              ' sign certified frac: %.3f' % np.mean([r['sign_certified'] for r in Bm]),
              ' sign agree frac: %.3f' % np.mean([r['sign_agree'] for r in Bm]))
        for r in Bm[::20]:
            print({k: (f'{v:.3e}' if isinstance(v, float) else v) for k, v in r.items()})
