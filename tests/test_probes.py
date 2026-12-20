"""Probes: mean pooling over real tokens, and ridge R² on known linear / pure-noise targets."""

import numpy as np
import pandas as pd
import pytest

from jetsae.acts import CacheView
from jetsae.probes import pooled, repeated_probe, ridge_probe


def test_pooled_means_over_real_tokens_only():
    acts = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]], np.float16)
    off = np.array([0, 2, 3, 6])
    view = CacheView(None, {"kind": "particle", "n_jets": 3}, acts, off, pd.DataFrame())
    np.testing.assert_allclose(pooled(view, chunk_jets=2), [[2, 3], [5, 6], [9, 10]])
    cls = CacheView(None, {"kind": "class", "n_jets": 3}, acts[:3], None, pd.DataFrame())
    np.testing.assert_allclose(pooled(cls), acts[:3].astype(float))


def test_ridge_probe_linear_and_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 16)) * rng.uniform(0.1, 10, 16)   # unequal scales
    w = rng.normal(size=16)
    y = (X / X.std(0)) @ w + 100.0
    r2 = ridge_probe(X[:3500], y[:3500], X[3500:], y[3500:])
    assert r2 == pytest.approx(1.0, abs=1e-3)
    noise = rng.normal(size=5000)
    assert repeated_probe(X, noise, 700, 300, 5, seed=0).mean() < 0.05
