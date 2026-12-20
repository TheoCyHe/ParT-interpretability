"""Atlas machinery: summaries, Spearman/nulls/bootstrap, stratification, k-sparse probes,
stratified token AUROC and error-preserving ablation, on hand-checkable cases."""

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from jetsae.ablation import control_groups, edit_intervention, matched_controls
from jetsae.analysis_data import INACTIVE, CodeSet
from jetsae.atlas import (
    best_of_random,
    boot_corr,
    dense_codes,
    encode_codes,
    jet_summaries,
    perm_null_max,
    random_topk_sae,
    spearman,
    std_ranks,
    strata,
    stratified_spearman,
)
from jetsae.sae import TopKSAE
from jetsae.sparse_probe import forward_select, ksparse_curve, normal_scores, ridge_r2
from jetsae.token_auc import SparseScore, bin_edges_index, stratum_totals


def _codes(idx, val, offsets, n_latents):
    return CodeSet("L2", "discovery", "x", Path("."), np.asarray(idx, np.uint16),
                   np.asarray(val, np.float16), np.asarray(offsets, np.int64),
                   {"n_latents": n_latents})


def test_jet_summaries_by_hand():
    # jet 0: tokens (latent 1: 2.0, latent 0: 1.0), (latent 1: 4.0, inactive); p_T 3, 1
    # jet 1: one token (latent 2: 5.0, latent 1: 0.5); p_T 10
    idx = [[1, 0], [1, INACTIVE], [2, 1]]
    val = [[2.0, 1.0], [4.0, 0.0], [5.0, 0.5]]
    s = jet_summaries(_codes(idx, val, [0, 2, 3], 3), np.array([3.0, 1.0, 10.0]))
    np.testing.assert_allclose(s["mean"], [[0.5, 3.0, 0.0], [0.0, 0.5, 5.0]])
    np.testing.assert_allclose(s["max"], [[1.0, 4.0, 0.0], [0.0, 0.5, 5.0]])
    np.testing.assert_allclose(s["ptw"], [[0.75, 0.75 * 2 + 0.25 * 4, 0.0], [0.0, 0.5, 5.0]])


def test_spearman_matches_scipy_and_bootstrap_centres():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    X[:, 1] = np.round(X[:, 1])                       # ties
    y = X[:, 0] + rng.normal(size=500)
    rho = spearman(std_ranks(X), std_ranks(y))
    ref = [spearmanr(X[:, j], y).statistic for j in range(3)]
    np.testing.assert_allclose(rho, ref, atol=1e-12)
    b = boot_corr(std_ranks(X), std_ranks(y), 200, rng)
    assert b.shape == (200, 3)
    assert abs(b[:, 0].mean() - rho[0]) < 0.01 and 0.01 < b[:, 0].std() < 0.08


def test_perm_null_is_small_without_signal_and_grows_with_n_columns():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 40))
    y = rng.normal(size=2000)
    Rx, ry = std_ranks(X), std_ranks(y)
    one = perm_null_max(Rx[:, :1], ry, 300, rng)
    many = perm_null_max(Rx, ry, 300, rng)
    assert np.quantile(one, 0.95) < 0.06 and np.median(many) > np.median(one)


def test_stratified_spearman_removes_a_confounder():
    """x and y both follow a nuisance m and are otherwise independent: pooled ρ is large,
    within m-bins it is ~0."""
    rng = np.random.default_rng(2)
    m = rng.uniform(0, 10, 20000)
    x, y = m + rng.normal(size=m.size), m + rng.normal(size=m.size)
    pooled = spearman(std_ranks(x), std_ranks(y))[0]
    cells = strata({"m": m}, {"m": 40})
    within, info = stratified_spearman(x[:, None], y, cells)
    assert pooled > 0.8 and abs(within[0]) < 0.08 and info["n_cells_used"] == 40


def test_forward_select_finds_planted_features():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4000, 50))
    X[:, 7] = X[:, 3] + 0.1 * rng.normal(size=4000)   # a near-duplicate decoy
    y = 3 * X[:, 5] - 2 * X[:, 17] + 0.1 * rng.normal(size=4000)
    assert set(forward_select((X - X.mean(0)) / X.std(0), y, 2)) == {5, 17}
    r2k, chosen = ksparse_curve(X[:2000], y[:2000], X[2000:], y[2000:], 4)
    assert set(chosen[:2]) == {5, 17} and r2k[1] > 0.99 and r2k[0] < r2k[1]
    assert ridge_r2(X[:2000], y[:2000], X[2000:], y[2000:]) > 0.99


def test_normal_scores_are_standard():
    z = normal_scores(np.random.default_rng(4).exponential(size=10000))
    assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 0.01


@pytest.mark.parametrize("stratified", [False, True])
def test_sparse_auc_matches_sklearn(stratified):
    rng = np.random.default_rng(5)
    n = 3000
    label = rng.random(n) < 0.3
    score = np.where(rng.random(n) < 0.2, np.round(rng.exponential(size=n) + label, 1), 0.0)
    st = rng.integers(0, 4, n) if stratified else np.zeros(n, np.int64)
    w = np.ones(n)
    fire = np.flatnonzero(score > 0)
    sp = SparseScore.build(fire, score[fire], st)
    got = sp.auc(label.astype(float), w, *stratum_totals(label.astype(float), st, w, 4))
    if not stratified:
        assert got == pytest.approx(roc_auc_score(label, score), abs=1e-12)
    else:   # pairs within strata only: Σ_s AUC_s·P_s·N_s / Σ_s P_s·N_s
        num = den = 0.0
        for s in range(4):
            sel = st == s
            p, q = label[sel].sum(), (~label[sel]).sum()
            num += roc_auc_score(label[sel], score[sel]) * p * q
            den += p * q
        assert got == pytest.approx(num / den, abs=1e-12)


def test_sparse_auc_weights_equal_duplication():
    rng = np.random.default_rng(6)
    n = 400
    label = (rng.random(n) < 0.5).astype(float)
    score = np.where(rng.random(n) < 0.5, rng.exponential(size=n), 0.0)
    w = rng.poisson(1.0, n).astype(float)
    st = np.zeros(n, np.int64)
    fire = np.flatnonzero(score > 0)
    got = SparseScore.build(fire, score[fire], st).auc(label, w, *stratum_totals(label, st, w, 1))
    rep = np.repeat(np.arange(n), w.astype(int))
    assert got == pytest.approx(roc_auc_score(label[rep], score[rep]), abs=1e-12)


def test_bin_edges_index():
    np.testing.assert_array_equal(bin_edges_index(np.array([0, 1, 2, 3, 40, 41, 127]),
                                                  [0, 1, 3, 6, 11, 21, 41]),
                                  [0, 1, 1, 2, 5, 6, 6])


def _tiny_sae(seed=0, d=16, n=48, k=4):
    torch.manual_seed(seed)
    sae = TopKSAE(d, n, k, scale=0.5, b_dec_init=torch.randn(d))
    with torch.no_grad():
        sae.b_enc.normal_(0, 0.1)
    return sae.eval()


def test_edit_intervention_is_error_preserving():
    sae = _tiny_sae()
    act = torch.randn(3, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
    lat = [0, 5, 9]
    same = edit_intervention(sae, lat, "scale", alpha=1.0)(act, mask)
    torch.testing.assert_close(same, act)
    out = edit_intervention(sae, lat, "zero")(act, mask)
    assert torch.equal(out[~mask], act[~mask])                     # padding untouched
    z = sae.encode(act[mask])
    z2 = z.clone()
    z2[:, lat] = 0
    torch.testing.assert_close(out[mask], act[mask] + sae.decode(z2) - sae.decode(z))
    half = edit_intervention(sae, lat, "scale", alpha=0.5)(act, mask)
    torch.testing.assert_close(half[mask] - act[mask], 0.5 * (out[mask] - act[mask]))
    mu = np.zeros(48, np.float32)
    torch.testing.assert_close(edit_intervention(sae, lat, "mean", means=mu)(act, mask), out)


def test_matched_controls_and_groups():
    rng = np.random.default_rng(7)
    freq = np.r_[0.0, np.logspace(-4, -1, 99)]          # latent 0 dead
    c = matched_controls(freq, [50, 51], 5, rng)
    assert c.shape == (2, 5) and not ({0, 50, 51} & set(c.ravel()))
    assert set(c[0]) <= set(range(45, 57))
    g = control_groups(freq, [20, 80], 4, rng)
    assert g.shape == (4, 2) and len(set(g.ravel())) == 8 and not ({20, 80} & set(g.ravel()))


def test_random_topk_sae_and_encode_codes():
    sae = _tiny_sae()
    rnd = random_topk_sae(sae, seed=3)
    assert torch.allclose(rnd.W_dec.norm(dim=0), torch.ones(48))
    assert torch.equal(rnd.b_dec, sae.b_dec) and float(rnd.scale) == float(sae.scale)
    X = np.random.default_rng(8).normal(size=(100, 16)).astype(np.float32)
    idx, val = encode_codes(rnd, X)
    z = rnd.encode(torch.from_numpy(X)).detach().numpy()
    assert idx.shape == (100, 4) and ((z > 0).sum(1) <= 4).all()
    rows = np.arange(100)[:, None]
    live = idx != INACTIVE
    np.testing.assert_allclose(z[rows, np.where(live, idx, 0)][live],
                               val[live].astype(np.float32), rtol=1e-3)


def test_within_cell_ranks_equal_stratified_spearman():
    from jetsae.atlas import cell_unit_ranks, within_cell_ranks
    rng = np.random.default_rng(9)
    m = rng.uniform(0, 10, 6000)
    X = np.c_[m + rng.normal(size=m.size), rng.normal(size=m.size)]
    y = m + 0.5 * X[:, 1] + rng.normal(size=m.size)
    cells = strata({"m": m}, {"m": 8})
    ref, _ = stratified_spearman(X, y, cells, 50)
    got = within_cell_ranks(X, cells, 50, np.float64).T @ cell_unit_ranks(y, cells, 50)
    np.testing.assert_allclose(got, ref, atol=1e-10)


def test_eta_catches_a_bump_that_spearman_misses():
    from jetsae.atlas import eta_scores, tuning_curve
    rng = np.random.default_rng(10)
    y = rng.uniform(-1, 1, 20000)
    bump = np.exp(-(y / 0.2) ** 2) + 0.1 * rng.normal(size=y.size)
    flat = rng.normal(size=y.size)
    rho = spearman(std_ranks(np.c_[bump, flat]), std_ranks(y))
    eta = eta_scores(np.c_[bump, flat], y)
    assert abs(rho[0]) < 0.05 and eta[0] > 0.8 and eta[1] < 0.05
    # hand case: x equals its bin index → η = 1; within a single cell, same as overall
    x = np.repeat(np.arange(10.0), 100)
    yy = np.arange(1000.0)
    assert eta_scores(x, yy)[0] == pytest.approx(1.0)
    assert eta_scores(x, yy, cells=np.zeros(1000, np.int64))[0] == pytest.approx(1.0)
    np.testing.assert_allclose(tuning_curve(x, yy), np.arange(10.0))


def test_rate_pool_nearest_on_log_scale():
    from jetsae.atlas import rate_pool
    pool = rate_pool(0.01, {1: np.array([0.0, 0.011, 0.5]), 2: np.array([0.009, 0.1])}, n=2)
    assert set(pool) == {(1, 1), (2, 0)}


def test_matched_controls_on_rate_and_strength():
    rng = np.random.default_rng(11)
    freq = np.full(100, 0.01)
    strength = np.logspace(-2, 2, 100)
    c = matched_controls(freq, [50], 4, rng, strength=strength)
    assert set(c[0]) == {48, 49, 51, 52}


def test_ridge_cv_picks_a_sensible_alpha():
    from jetsae.sparse_probe import ridge_cv_r2
    rng = np.random.default_rng(12)
    X = rng.normal(size=(600, 400))
    y = X[:, 0] + 0.5 * rng.normal(size=600)          # many useless features, few rows
    r2_cv, a = ridge_cv_r2(X[:300], y[:300], X[300:], y[300:])
    assert a >= 10 and r2_cv > ridge_r2(X[:300], y[:300], X[300:], y[300:], 0.1)


def test_dense_codes_scatters_active_slots():
    idx = np.array([[2, 0, INACTIVE], [INACTIVE, INACTIVE, INACTIVE], [1, 2, 0]], np.uint16)
    val = np.array([[3.0, 1.0, 0.0], [0.0, 0.0, 0.0], [5.0, 4.0, 0.5]], np.float32)
    Z = dense_codes(idx, val, 4)
    np.testing.assert_array_equal(Z, [[1, 0, 3, 0], [0, 0, 0, 0], [0.5, 5, 4, 0]])


def test_best_of_random_picks_one_distinct_latent_per_pool():
    # 4 random latents with known scores on 2 properties; two pools sharing latent 3
    rnd = np.array([[0.1, 0.0], [0.2, 0.9], [0.3, 0.1], [0.8, 0.2]])
    out = best_of_random(rnd, [[0, 3], [3, 1]], 400, np.random.default_rng(0))
    assert out.shape == (400, 2)
    # picks are distinct within a draw, so the possible sets are {0,3}, {0,1}, {3,1}
    allowed = {tuple(rnd[[a, b]].max(0)) for a, b in [(0, 3), (0, 1), (3, 1)]}
    seen = {tuple(r) for r in out}
    assert seen <= allowed and len(seen) == 3
    # a one-latent pool shared by two qualifying latents falls back to reuse
    out1 = best_of_random(rnd, [[2], [2]], 5, np.random.default_rng(0))
    np.testing.assert_array_equal(out1, np.tile(rnd[2], (5, 1)))
