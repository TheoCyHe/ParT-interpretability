"""Freeze 3 control pools and Holm's rule (src/jetsae/rq3_freeze3.py)."""

import numpy as np
import pytest

from jetsae.rq3_freeze3 import (
    holm,
    nearest_in_share,
    p_value,
    rate_matched_groups,
    span_share,
    two_sided_pool,
)


def test_two_sided_pool_balances_and_fills():
    rate = np.array([0.0, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2, 6.4e-2])
    pool, info = two_sided_pool(rate, target=4, n=4)
    assert sorted(pool.tolist()) == [2, 3, 5, 6]            # 2 below, 2 above, nearest first
    assert info["n_above"] == 2 and info["n_below"] == 2
    assert info["max_abs_log10_ratio"] == pytest.approx(np.log10(4))
    pool, info = two_sided_pool(rate, target=6, n=4)        # only one latent fires more
    assert info["n_above"] == 1 and info["n_below"] == 3
    assert sorted(pool.tolist()) == [3, 4, 5, 7]
    assert 0 not in two_sided_pool(rate, target=1, n=10)[0]  # dead latents never enter


def test_rate_matched_groups_members_near_their_target():
    rng = np.random.default_rng(0)
    rate = np.logspace(-4, -1, 200)
    group = [20, 100, 180]
    out = rate_matched_groups(rate, group, n=50, k=6, rng=rng)
    assert out.shape == (50, 3)
    assert len({tuple(sorted(g)) for g in out}) == 50       # distinct groups
    for i, g in enumerate(group):
        assert np.all(np.abs(out[:, i] - g) <= 4)             # among its 6 nearest (+-3 or 4)
        assert not np.isin(out[:, i], group).any()
    with pytest.raises(ValueError):
        rate_matched_groups(rate, group, n=10_000, k=2, rng=rng)


def test_span_share_and_nearest():
    S = np.diag([4.0, 3.0, 2.0, 1.0])
    B = np.eye(4)[:, :2]
    assert span_share(B, S) == pytest.approx(0.7)
    idx = nearest_in_share(np.array([0.1, 0.35, 0.3, 0.9]), 0.3, 2)
    assert idx.tolist() == [2, 1]


def test_p_value():
    c = np.arange(1, 100) / 100.0                            # 99 controls
    assert p_value(2.0, c) == pytest.approx(1 / 100)
    assert p_value(0.5, c) == pytest.approx((1 + 50) / 100)


def test_holm_step_down():
    rej, thr = holm([0.004, 0.03, 0.012, 0.2, 0.011], alpha=0.05)
    # sorted: 0.004 <= .01, 0.011 <= .0125, 0.012 <= .01667, 0.03 > .025 -> stop
    assert rej.tolist() == [True, False, True, False, True]
    np.testing.assert_allclose(thr, [0.01, 0.025, 0.05 / 3, 0.05, 0.0125])
    rej, _ = holm([0.02, 0.001], alpha=0.05)
    assert rej.tolist() == [True, True]
    rej, _ = holm([0.03, 0.03], alpha=0.05)
    assert rej.tolist() == [False, False]
