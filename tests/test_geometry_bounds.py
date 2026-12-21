"""Checks of the two-sided geometry ceiling: ascent lower bound <= exhaustive maximum <= certificate."""
import numpy as np
from analysis.review.fl_upper import fl_upper
from analysis.review.flmax import fl_max


def fl(W):
    nr = np.linalg.norm(W, axis=0)
    rep = nr > 0.5 * nr.max()
    W2 = W ** 2
    return float((W2.max(0) / W2.sum(0))[rep].mean())


def exhaustive_2d(W, n=200001):
    # O(2): rotations by theta; reflections only flip a coordinate sign, which leaves FL unchanged.
    th = np.linspace(0, np.pi / 2, n)          # FL is pi/2-periodic in theta for squared coordinates
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    nr = np.linalg.norm(W, axis=0)
    rep = nr > 0.5 * nr.max()
    U = W[:, rep] / nr[rep]
    x = c * U[0] - s * U[1]
    y = s * U[0] + c * U[1]
    return float(np.maximum(x ** 2, y ** 2).mean(1).max())


def test_orthogonal_columns():
    W = np.eye(5)[:, :4] * np.array([1, 2, 1.5, 1.2])
    ub, mu, r = fl_upper(W)
    assert mu < 1e-12 and abs(ub - 1) < 1e-12


def test_antipodal_and_duplicate_are_trivial():
    for W in [np.hstack([np.eye(3), -np.eye(3)]), np.hstack([np.eye(3), np.eye(3)])]:
        ub, mu, _ = fl_upper(W)
        assert abs(mu - 1) < 1e-12 and abs(ub - 1) < 1e-12


def test_two_dimensional_exhaustive():
    rng = np.random.default_rng(0)
    for trial in range(30):
        r = rng.integers(2, 9)
        W = rng.standard_normal((2, r))
        ex = exhaustive_2d(W)
        ub, mu, _ = fl_upper(W)
        lo, _ = fl_max(W, restarts=7, steps=300, seed=trial)
        assert lo <= ex + 1e-6
        assert ex <= ub + 1e-9
        assert ex - lo < 5e-3            # the ascent finds the 2D optimum


def test_upper_dominates_ascent_random():
    rng = np.random.default_rng(1)
    for m, r in [(3, 12), (5, 20), (10, 40)]:
        W = rng.standard_normal((m, r))
        ub, _, _ = fl_upper(W)
        lo, _ = fl_max(W, restarts=3, steps=200, seed=m)
        assert fl(W) <= lo + 1e-12 <= ub + 1e-9
