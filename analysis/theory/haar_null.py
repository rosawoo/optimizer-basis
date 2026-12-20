"""Exact Haar null of feature localization (FL) for represented-feature sets chosen by a
rotation-invariant rule: FL_0(W) = f(m) = E[max_j u_j^2], u ~ Unif(S^{m-1}).
Computed by numerical integration: P(max_j g_j^2/sum g^2 <= t) for g ~ N(0,I_m) via
f(m) = E[ max_j U_j ], U ~ Dirichlet(1/2,...,1/2); we use high-volume Monte Carlo with a
control check against the m=2 closed form f(2) = 1/2 + 1/pi.
Then compares the 64-rotation FL0 estimates logged in Study 2 (and At computed with them) with
the exact constant. Output: results/audit/haar_null.json"""
import json, glob, os
import numpy as np


def f_mc(m, n=40_000_000, chunk=2_000_000, seed=0):
    rng = np.random.default_rng(seed + m)
    s = s2 = 0.0
    for _ in range(n // chunk):
        g = rng.standard_normal((chunk, m)) ** 2
        v = g.max(1) / g.sum(1)
        s += v.sum(); s2 += (v ** 2).sum()
    mu = s / n
    return mu, np.sqrt(s2 / n - mu ** 2) / np.sqrt(n)


def main():
    out = {}
    mu2, se2 = f_mc(2)
    out['check_m2'] = dict(mc=mu2, se=se2, exact=0.5 + 1 / np.pi)
    for m in [10, 20, 40]:
        mu, se = f_mc(m)
        out[f'f_{m}'] = dict(value=mu, se=se)
    # Study 2: logged FL0 (64 rotations) vs exact
    rows = []
    for p in glob.glob('results/confirm/C*.jsonl'):
        for l in open(p):
            r = json.loads(l)
            m = r['cfg']['m']
            f = out[f'f_{m}']['value']
            L = r['logs'][-1]
            if not np.isfinite(L['FL']):
                continue
            rows.append((m, L['FL0'] - f, L['At'] - (L['FL'] - f) / (1 - f)))
    a = np.array(rows)
    for m in [10, 20]:
        s = a[a[:, 0] == m]
        out[f'study2_m{m}'] = dict(n=int(len(s)), FL0_minus_exact_mean=float(s[:, 1].mean()),
                                   FL0_minus_exact_sd=float(s[:, 1].std()),
                                   At_logged_minus_exact_mean=float(s[:, 2].mean()),
                                   At_logged_minus_exact_sd=float(s[:, 2].std()),
                                   At_logged_minus_exact_maxabs=float(np.abs(s[:, 2]).max()))
    os.makedirs('results/audit', exist_ok=True)
    json.dump(out, open('results/audit/haar_null.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
