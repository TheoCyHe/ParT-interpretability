"""LEACE eraser from saved statistics removes the linear covariance with the property."""

import numpy as np

from jetsae.rq3_inputs import leace_eraser, pattern_direction


def test_leace_eraser_removes_cross_covariance():
    rng = np.random.default_rng(0)
    n, d = 20000, 6
    z = rng.normal(size=n)
    A = rng.normal(size=(d, d))
    x = rng.normal(size=(n, d)) @ A + np.outer(z, [2.0, -1.0, 0.5, 0, 0, 0]) + 3.0
    mu, S = x.mean(0), np.cov(x, rowvar=False, bias=True)
    c = (x - mu).T @ (z - z.mean()) / n
    arrays = {"top__mean": mu, "top__cov": S, "top__tau32__z__particle_cross": c}
    P, m = leace_eraser(arrays, "top", "tau32")
    xe = x - (x - m) @ P.T
    ce = (xe - xe.mean(0)).T @ (z - z.mean()) / n
    assert np.abs(ce).max() < 1e-8 * np.abs(c).max() + 1e-10
    assert np.allclose(P @ P, P, atol=1e-8)            # an (oblique) projection
    assert np.linalg.matrix_rank(P, tol=1e-8) == 1     # removes exactly one direction
    u = pattern_direction(arrays, "top", "tau32")
    assert np.isclose(np.linalg.norm(u), 1.0)
