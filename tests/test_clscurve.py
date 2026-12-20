"""Class-token curve helpers (C3): the arc-length coordinate recovers position along a folded
curve (where the first principal component fails, as for the class token); the score curve
removes what the score explains; the rank partial correlation removes a shared driver."""

import numpy as np
from scipy.stats import spearmanr

from jetsae.clscurve import (
    ScoreCurve,
    arc_length,
    binned_auc,
    fit_curve,
    project_curve,
    rank_partial,
)


def _folded(n, seed):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 1.5 * np.pi, n)                   # 3/4 of a circle: x rises, then falls
    P = np.c_[np.sin(t), -np.cos(t), np.zeros_like(t)] + rng.normal(scale=0.01, size=(n, 3))
    return t, P


def test_arc_length_on_folded_curve():
    t, P = _folded(5000, 0)
    pos = arc_length(P, n_nodes=60, seed=0)
    assert abs(spearmanr(pos, t).statistic) > 0.995
    assert abs(spearmanr(P[:, 0], t).statistic) < 0.8   # a linear coordinate does much worse


def test_curve_fit_on_one_set_projects_another():
    tA, PA = _folded(4000, 1)
    tB, PB = _folded(3000, 2)
    pos, dist = project_curve(PB, fit_curve(PA, n_nodes=60, seed=0))
    assert abs(spearmanr(pos, tB).statistic) > 0.995
    assert np.median(dist) < 0.03                        # noise scale 0.01 per axis


def test_score_curve_residual_is_off_curve_part():
    rng = np.random.default_rng(3)
    s = rng.normal(size=8000)
    off = rng.normal(scale=0.05, size=8000)
    X = np.c_[np.tanh(s), s ** 2, off]                   # two on-curve coordinates, one off
    R = ScoreCurve(n_knots=20).fit(X[:4000], s[:4000]).residual(X[4000:], s[4000:])
    assert np.abs(R[:, :2]).max() < 0.05
    assert np.corrcoef(R[:, 2], off[4000:])[0, 1] > 0.99


def test_rank_partial_removes_shared_driver():
    rng = np.random.default_rng(4)
    z = rng.normal(size=20000)
    x = z + 0.3 * rng.normal(size=20000)
    y = z + 0.3 * rng.normal(size=20000)
    assert rank_partial(x, y, None) > 0.8
    assert abs(rank_partial(x, y, z)) < 0.05


def test_binned_auc_skips_thin_bins():
    label = np.r_[np.ones(100), np.zeros(100), np.ones(10)].astype(int)
    f = np.r_[np.ones(100), np.zeros(100), np.ones(10)]
    bins = np.r_[np.zeros(200), np.ones(10)].astype(int)
    ids, aucs, ns = binned_auc(f, label, bins, min_per_class=50)
    assert ids.tolist() == [0] and aucs[0] == 1.0 and ns[0] == 200
