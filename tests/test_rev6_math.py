"""Revision-6 algebra and sign checks (curvature section and Appendix I)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import torch
from analysis.review import curvature_math_rev6 as cm


def test_dim3_counterexample_single_anisotropic_block():
    pI, pR, fI, fR = cm.counterexample()
    assert abs(pI - 19) < 1e-12 and abs(pR - 19) < 1e-12
    assert abs(fI - 1) < 1e-12 and abs(fR - 0.76) < 1e-12


def test_fourth_power_identity():
    assert cm.check_identity() < 1e-12


def test_chord_identity_and_bound_chain():
    assert cm.check_chord_identity() < 1e-12
    s1, s2, _ = cm.check_bound()
    assert s1 >= -1e-12 and s2 >= -1e-12


def test_equality_only_at_signed_permutations():
    gap_perm, min_haar_gap = cm.check_equality_signed_perm()
    assert abs(gap_perm) < 1e-12 and min_haar_gap > 0


def test_metric_note():
    gF, dM, dF = cm.metric_note()
    assert abs(gF) < 1e-9 and abs(dM) < 1e-9 and abs(dF) > 1e-3


def test_ascent_tangent_sign_by_finite_difference():
    """Omega* S + S Omega* = 2G gives an ascent direction of Phi; its negative a descent direction."""
    from src.direction_v5 import tangent_of, phi, grad_phi, expm_skew
    g = np.random.default_rng(0)
    m, n = 4, 7
    W = g.standard_normal((m, n))
    Bs = []
    for i in range(n):
        A = g.standard_normal((m, m)); Bs.append(A @ A.T + 0.1 * np.eye(m))
    Bs = np.stack(Bs)
    G = grad_phi(Bs)
    T, Om = tangent_of(W, G)
    assert np.allclose(Om, -Om.T)
    h = 1e-5
    base = phi(Bs)[0]
    up = phi(Bs, expm_skew(h * Om))[0]
    dn = phi(Bs, expm_skew(-h * Om))[0]
    assert up > base > dn
    # first-order: d Phi = <G, Omega>
    assert abs((up - dn) / (2 * h) - (G * Om).sum()) < 1e-5 * max(1, abs((G * Om).sum()))
