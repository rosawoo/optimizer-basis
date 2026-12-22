"""Numerical checks of the rev6 curvature statements (abstract block model of Lemma 3; no data).
Blocks: pair k in {0..m-1}, sign s in {+,-}; in the ideal frame B_ks = a_ks I + (b_ks - a_ks) e_k e_k^T.
A rotation R maps every block to R B R^T, so diag_j = d_ksj = a_ks + (b_ks - a_ks) t_jk with t_jk = R_jk^2.
Phi(R) = sum_ksj sqrt(d_ksj); FL(R W) = (1/m) sum_k max_j t_jk for W = [I, -I] (all 2m columns represented)."""
import numpy as np
from scipy.stats import special_ortho_group


def diag_d(a, b, R):
    t = R ** 2                                      # t[j,k]
    return a[None, :, :] + (b - a)[None, :, :] * t[:, :, None]      # (j, k, s)


def phi(a, b, R):
    return float(np.sqrt(diag_d(a, b, R)).sum())


def FL(R):
    return float((R ** 2).max(0).mean())


def c_k(a, b):
    p, q = np.sqrt(a), np.sqrt(b)
    mx = np.maximum(p, q)
    return np.where(mx > 0, (p - q) ** 2 / (2 * np.where(mx > 0, mx, 1)), 0.0).sum(1)     # sum over signs


def counterexample():
    a = np.ones((3, 2)); b = np.ones((3, 2)); b[0, 0] = 4.0
    R = np.eye(3); R[1:, 1:] = [[0.8, -0.6], [0.6, 0.8]]
    return phi(a, b, np.eye(3)), phi(a, b, R), FL(np.eye(3)), FL(R)


def check_identity(m=5, trials=200, seed=0):
    g = np.random.default_rng(seed); err = 0
    for _ in range(trials):
        a, b = g.random((m, 2)) * 3, g.random((m, 2)) * 3
        R = special_ortho_group.rvs(m, random_state=g)
        lhs = (diag_d(a, b, R) ** 2).sum()
        const = (diag_d(a, b, np.eye(m)) ** 2).sum() - ((b - a) ** 2).sum()       # at R=I, sum_j R_jk^4 = 1
        rhs = const + (((b - a) ** 2).sum(1) * (R ** 4).sum(0)).sum()
        err = max(err, abs(lhs - rhs) / abs(lhs))
    return err


def check_bound(m=5, trials=2000, seed=1):
    """Phi(RW) - Phi(W) >= sum_k c_k (1 - sum_j R_jk^4) >= m min_k c_k (1 - FL(RW)); returns worst slacks (>= 0)."""
    g = np.random.default_rng(seed); s1 = s2 = np.inf; tight = np.inf
    for i in range(trials):
        a, b = g.random((m, 2)) * 3, g.random((m, 2)) * 3
        if i % 5 == 0: b[:, 1] = a[:, 1]                           # isotropic blocks allowed
        if i % 7 == 0: a[:, 0] = 0.0                              # zero eigenvalue allowed (p = 0)
        R = special_ortho_group.rvs(m, random_state=g)
        if i % 3 == 0:                                            # near-axis rotations probe the tight regime
            A = g.standard_normal((m, m)); A = (A - A.T) * 1e-2
            from scipy.linalg import expm
            R = expm(A)
        gap = phi(a, b, R) - phi(a, b, np.eye(m))
        ck = c_k(a, b)
        mid = (ck * (1 - (R ** 4).sum(0))).sum()
        low = m * ck.min() * (1 - FL(R))
        s1, s2 = min(s1, gap - mid), min(s2, mid - low)
        if mid > 1e-12: tight = min(tight, gap / mid)
    return s1, s2, tight


def check_chord_identity(trials=10000, seed=2):
    g = np.random.default_rng(seed); e = 0
    for _ in range(trials):
        p, q, t = g.random() * 2, g.random() * 2, g.random()
        d = (1 - t) * p * p + t * q * q
        lhs = np.sqrt(d) - ((1 - t) * p + t * q)
        den = np.sqrt(d) + (1 - t) * p + t * q
        rhs = (p - q) ** 2 * t * (1 - t) / den if den > 0 else 0.0
        e = max(e, abs(lhs - rhs))
    return e


def check_equality_signed_perm(m=4, seed=3):
    """With one anisotropic block per pair, Phi is minimized exactly at signed permutations; with m-1 constrained
    pairs equality still forces a signed permutation (the last column is determined)."""
    g = np.random.default_rng(seed)
    a = np.ones((m, 2)); b = np.ones((m, 2)); b[:m - 1, 0] = 3.0           # only m-1 pairs anisotropic
    P = np.eye(m)[g.permutation(m)] * g.choice([-1, 1], m)
    base = phi(a, b, np.eye(m))
    vals = [phi(a, b, special_ortho_group.rvs(m, random_state=g)) - base for _ in range(500)]
    return phi(a, b, P) - base, min(vals)


def metric_note(m=4, n=6, seed=4):
    """beta1=0 Adam-like step D = -eta M^{-1} G (diagonal M>0 on vec W) is M-orthogonal to every orbit tangent Omega W
    when <G, Omega W> = 0 (invariant loss), but in general not Frobenius-orthogonal."""
    g = np.random.default_rng(seed)
    W = g.standard_normal((m, n)); B = g.standard_normal((n, n)); B = B @ B.T
    G = W @ B                                         # gradient of 0.5 tr(W B W^T)? no: use invariant f(W^T W)
    S = W.T @ W; G = 2 * W @ (S @ B + B @ S) / 2     # grad of 0.5 <S, B S>... invariant in W -> RW
    Mdiag = g.random((m, n)) + 0.1
    D = -G / Mdiag
    Om = g.standard_normal((m, m)); Om = Om - Om.T
    return float((G * (Om @ W)).sum()), float((Mdiag * D * (Om @ W)).sum()), float((D * (Om @ W)).sum())


if __name__ == '__main__':
    import json
    out = dict(counterexample=dict(zip(['phi_I', 'phi_R', 'FL_I', 'FL_R'], counterexample())),
               identity_max_relerr=check_identity(), chord_identity_max_abserr=check_chord_identity(),
               bound_min_slack=dict(zip(['gap_minus_middle', 'middle_minus_FLbound', 'min_gap_over_middle'], check_bound())),
               equality=dict(zip(['signed_perm_gap', 'min_haar_gap'], check_equality_signed_perm())),
               metric=dict(zip(['<G,OmW>_F', '<D,OmW>_M', '<D,OmW>_F'], metric_note())))
    print(json.dumps(out, indent=1)); json.dump(out, open('results/rev6_audit/curvature_math.json', 'w'), indent=1)
