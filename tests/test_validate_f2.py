"""Freeze 2 runner pieces (jetsae.validate): group-probe R², rate matching, fs4 selection."""

import numpy as np

from jetsae.sparse_probe import fs_latents
from jetsae.validate import _nearest_rate, _ols_r2


def test_ols_r2_exact_and_null():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 4))
    y = 1.0 + X @ [0.5, -2.0, 0.0, 1.0]
    assert abs(_ols_r2(X[:2000], y[:2000], X[2000:], y[2000:]) - 1.0) < 1e-10
    noise = rng.normal(size=4000)
    assert abs(_ols_r2(X[:2000], noise[:2000], X[2000:], noise[2000:])) < 0.01


def test_nearest_rate_skips_dead_and_orders_by_log_rate():
    freq = np.array([0.0, 0.01, 0.02, 0.04, 0.001, 0.0])
    near = _nearest_rate(0.02, freq, 3)
    assert list(near) == [2, 1, 3]              # dead latents 0 and 5 never chosen
    assert 4 not in _nearest_rate(0.02, freq, 3)


def test_fs_latents_finds_the_informative_latents():
    rng = np.random.default_rng(1)
    n, L = 3000, 50
    S = {s: rng.random((n, L)).astype(np.float32) for s in ("mean", "max", "ptw")}
    y = 3 * S["max"][:, 7] - 2 * S["mean"][:, 21] + 0.5 * S["ptw"][:, 3]
    got = fs_latents(S, np.arange(n), y, L, 3)
    assert list(got) == [7, 21, 3]
    assert len(set(fs_latents(S, np.arange(n), y, L, 4))) == 4     # distinct latents
