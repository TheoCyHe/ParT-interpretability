"""B3-SAE helpers in jetsae.sparse_probe: raw-coordinate jet summaries, bootstrap of held-out R²
without refitting, and rule D2's margin, on hand-checkable cases."""

import numpy as np

from jetsae.sparse_probe import (
    boot_r2,
    d2_margin,
    dense_summaries,
    ksparse_curve,
    ksparse_predict,
    r2,
    ridge_cv_alpha,
    ridge_cv_r2,
    ridge_predict,
    ridge_r2,
)


def test_dense_summaries_by_hand():
    # jet 0: two tokens, p_T 3 and 1; jet 1: one token, p_T 10; d = 2
    acts = np.array([[1.0, -2.0], [5.0, 4.0], [-1.0, 0.5]], np.float16)
    off = np.array([0, 2, 3])
    pt = np.array([3.0, 1.0, 10.0])
    S = dense_summaries(acts, off, pt, chunk=1)
    np.testing.assert_allclose(S["mean"], [[3.0, 1.0], [-1.0, 0.5]])
    np.testing.assert_allclose(S["max"], [[5.0, 4.0], [-1.0, 0.5]])
    np.testing.assert_allclose(S["ptw"], [[(3 * 1 + 5) / 4, (3 * -2 + 4) / 4], [-1.0, 0.5]])


def test_dense_summaries_chunking_does_not_matter():
    rng = np.random.default_rng(0)
    counts = rng.integers(1, 9, 50)
    off = np.concatenate([[0], np.cumsum(counts)])
    acts = rng.normal(size=(off[-1], 4))
    pt = rng.uniform(1, 5, off[-1])
    a, b = dense_summaries(acts, off, pt, chunk=7), dense_summaries(acts, off, pt, chunk=1000)
    for s in a:
        np.testing.assert_allclose(a[s], b[s])
    mean = np.stack([acts[off[i]:off[i + 1]].mean(0) for i in range(50)])
    np.testing.assert_allclose(a["mean"], mean)


def test_prediction_functions_match_the_r2_functions():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 30))
    y = X[:, 3] - 0.5 * X[:, 7] + 0.3 * rng.normal(size=400)
    tr, te = slice(0, 200), slice(200, 400)
    P, ch = ksparse_predict(X[tr], y[tr], X[te], 4)
    curve, ch2 = ksparse_curve(X[tr], y[tr], X[te], y[te], 4)
    assert ch == ch2 and ch[:2] == [3, 7]
    np.testing.assert_allclose([r2(y[te], p) for p in P], curve)
    np.testing.assert_allclose(r2(y[te], ridge_predict(X[tr], y[tr], X[te], 1.0)),
                               ridge_r2(X[tr], y[tr], X[te], y[te], 1.0))
    a = ridge_cv_alpha(X[tr], y[tr])
    v, a2 = ridge_cv_r2(X[tr], y[tr], X[te], y[te])
    assert a == a2
    np.testing.assert_allclose(v, ridge_r2(X[tr], y[tr], X[te], y[te], a))


def test_boot_r2_centres_on_the_point_value_and_orders_predictors():
    rng = np.random.default_rng(2)
    y = rng.normal(size=3000)
    good = y + 0.5 * rng.normal(size=3000)
    bad = y + 2.0 * rng.normal(size=3000)
    B = boot_r2(y, np.stack([good, bad]), 400, np.random.default_rng(3), batch=64)
    assert B.shape == (400, 2)
    np.testing.assert_allclose(B.mean(0), [r2(y, good), r2(y, bad)], rtol=0.02)
    assert (B[:, 0] > B[:, 1]).all()          # same resample for every predictor
    assert 0.005 < B[:, 0].std() < 0.05


def test_d2_margin_by_hand():
    sae = np.array([0.10, 0.30, 0.35, 0.40, 0.90])            # k = 1..5; k = 5 is beyond k_max
    rnd = np.array([[0.20, 0.22, 0.30, 0.38, 0.10],
                    [0.05, 0.24, 0.33, 0.41, 0.10]])
    m, k = d2_margin(sae, rnd, 4)
    assert k == 2 and np.isclose(m, 0.30 - 0.24)
    # leading axes (bootstrap replicates) broadcast
    m2, k2 = d2_margin(np.stack([sae, sae - 0.1]), np.stack([rnd, rnd]), 4)
    np.testing.assert_allclose(m2, [0.06, -0.04])
    np.testing.assert_array_equal(k2, [2, 2])
