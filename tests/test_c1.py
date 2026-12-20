"""Hand-checkable cases for jetsae.c1 (C1 per-latent bookkeeping)."""

import numpy as np

from jetsae.analysis_data import INACTIVE
from jetsae.c1 import (
    binned_share,
    jet_tables,
    latent_entries,
    partial_spearman_cols,
    percentile_in_pool,
    rate_pool,
    spearman_cols,
    top1_share,
)

# two jets: jet 0 has 3 particles, jet 1 has 2; k = 2 slots per particle
IDX = np.array([[5, 7], [5, INACTIVE], [7, 9], [5, 9], [9, 7]], np.uint16)
VAL = np.array([[2.0, 1.0], [1.0, 0.0], [3.0, 1.0], [4.0, 1.0], [2.0, 0.0]], np.float16)
TOKEN_JET = np.array([0, 0, 0, 1, 1])
RANK = np.array([0, 1, 2, 0, 1])
PTW = np.array([0.5, 0.3, 0.2, 0.6, 0.4])
MULT = np.array([3.0, 2.0])


def test_entries_and_jet_tables():
    tok, col, v = latent_entries(IDX, VAL, np.array([5, 7]))
    # latent 5 (col 0): tokens 0, 1, 3; latent 7 (col 1): tokens 0, 2 (token 4's 7 has value 0)
    pairs = sorted(zip(tok.tolist(), col.tolist(), strict=True))
    assert pairs == [(0, 0), (0, 1), (1, 0), (2, 1), (3, 0)]
    jt = jet_tables(tok, col, v, TOKEN_JET, RANK, PTW, 2, 2, MULT)
    np.testing.assert_allclose(jt["sum"], [[3, 4], [4, 0]])
    np.testing.assert_allclose(jt["max"], [[2, 3], [4, 0]])
    np.testing.assert_allclose(jt["lead"], [[2, 1], [4, 0]])
    np.testing.assert_allclose(jt["count"], [[2, 2], [1, 0]])
    np.testing.assert_allclose(jt["mean"], [[1, 4 / 3], [2, 0]])
    np.testing.assert_allclose(jt["ptw"], [[2 * 0.5 + 0.3, 0.5 + 3 * 0.2], [2.4, 0]])
    np.testing.assert_allclose(jt["frac_on"], [[2 / 3, 2 / 3], [0.5, 0]])
    t1 = top1_share(jt)
    np.testing.assert_allclose(t1[:, 0], [2 / 3, 1.0])
    assert t1[0, 1] == 0.75 and np.isnan(t1[1, 1])


def test_binned_share():
    tok, col, v = latent_entries(IDX, VAL, np.array([5]))
    sh = binned_share(tok, col, v, RANK.astype(float), [0, 1, 2], 1)
    # latent 5: rank 0 gets 2 + 4, rank 1 gets 1, rank 2 gets 0; total 7
    np.testing.assert_allclose(sh[0], [6 / 7, 1 / 7, 0])


def test_spearman_and_partial():
    rng = np.random.default_rng(0)
    z = rng.normal(size=2000)
    y = z + 0.1 * rng.normal(size=2000)
    x = z + 0.1 * rng.normal(size=2000)
    X = np.stack([x, -x, np.zeros_like(x)], 1)
    r = spearman_cols(X, y)
    assert r[0] > 0.95 and abs(r[0] + r[1]) < 1e-12 and r[2] == 0
    # x and y only share z: the partial correlation given z is near 0
    assert abs(partial_spearman_cols(X[:, :1], y, z)[0]) < 0.1


def test_rate_pool_and_percentile():
    freq = np.array([0.0, 0.1, 0.11, 0.09, 0.5, 0.01])
    assert rate_pool(freq, 1, {2}, n=2).tolist() == [3, 4]
    assert 0 not in rate_pool(freq, 1, set(), n=5)
    assert percentile_in_pool(3.0, np.array([1.0, 2.0, 3.0, 4.0])) == 62.5
