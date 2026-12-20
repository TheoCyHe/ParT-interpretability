"""Planted-feature test helpers (jetsae.planted_site): the plan, planting, and the sparse
per-latent scores, checked against dense scipy/sklearn computations."""

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from jetsae.analysis_data import INACTIVE
from jetsae.atlas import dense_codes, eta_scores, std_ranks
from jetsae.planted_site import (
    by_latent,
    decile_groups,
    decoder_cosines,
    directions,
    jet_mass,
    make_plan,
    plant_,
    token_scores,
    top_pcs,
)


def _eta(x, g):
    m = x.mean()
    bet = sum((g == v).sum() * (x[g == v].mean() - m) ** 2 for v in np.unique(g))
    return np.sqrt(bet / ((x - m) ** 2).sum())


def _codes(n=3000, n_lat=12, k=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(n_lat, k, replace=False) for _ in range(n)]).astype(np.uint16)
    val = rng.exponential(1.0, (n, k)).astype(np.float16)
    off = rng.random((n, k)) < 0.3                     # some slots off
    idx[off] = INACTIVE
    val[off] = 0
    idx[:, :][idx == 5] = INACTIVE                     # latent 5 never fires
    return idx, val


def test_plan_is_deterministic_and_has_the_right_shares():
    offsets = np.concatenate([[0], np.cumsum(np.full(4000, 50))])
    p1 = make_plan(offsets, 16, 2.0, seed=7, split="sae_train")
    p2 = make_plan(offsets, 16, 2.0, seed=7, split="sae_train")
    p3 = make_plan(offsets, 16, 2.0, seed=7, split="discovery")
    assert np.array_equal(p1.f1, p2.f1) and np.array_equal(p1.c, p2.c)
    assert not np.array_equal(p1.f1, p3.f1)            # splits get their own draws
    np.testing.assert_allclose(p1.U, p3.U)             # same directions everywhere
    assert abs(p1.f1.mean() - 0.02) < 0.003 and abs(p1.f2_jet.mean() - 0.05) < 0.01
    nz = p1.c[p1.c > 0]
    assert abs((p1.c > 0).mean() - 0.05) < 0.005 and nz.min() >= 0.5 and nz.max() <= 2.0
    # F2 marks whole jets
    j = np.flatnonzero(p1.f2_jet)[0]
    assert p1.f2[offsets[j]:offsets[j + 1]].all()


def test_plant_adds_exactly_the_planned_vectors():
    offsets = np.array([0, 3, 7, 10])
    p = make_plan(offsets, 4, 1.5, seed=1, split="discovery", f1_frac=0.5, f2_frac=0.5,
                  f3_frac=0.5)
    X0 = np.random.default_rng(0).normal(size=(10, 4)).astype(np.float32)
    X = plant_(torch.from_numpy(X0.copy()), p, chunk=4).numpy()
    want = X0 + 1.5 * (p.f1[:, None] * p.U[0] + p.f2[:, None] * p.U[1]
                       + p.c[:, None] * p.U[2])
    np.testing.assert_allclose(X, want, atol=1e-5)


def test_token_scores_match_dense_computations():
    idx, val = _codes()
    n, L = len(idx), 12
    Z = dense_codes(idx, val, L).astype(np.float64)
    rng = np.random.default_rng(1)
    y = rng.normal(size=n) + Z[:, 2]                   # latent 2 tracks y
    label = rng.random(n) < 0.1
    groups = rng.integers(0, 4, n)
    s = token_scores(by_latent(idx, val, L), n, y_ranks=std_ranks(y)[:, 0], label=label,
                     groups=groups)
    for j in range(L):
        if Z[:, j].max() == 0:
            assert s["rho"][j] == 0 and s["auc"][j] == 0.5 and s["eta"][j] == 0
            continue
        assert abs(s["rho"][j] - spearmanr(Z[:, j], y)[0]) < 1e-9
        assert abs(s["auc"][j] - roc_auc_score(label, Z[:, j])) < 1e-9
        assert abs(s["eta"][j] - _eta(Z[:, j], groups)) < 1e-9
    assert s["rho"][2] > 0.3


def test_eta_scores_with_explicit_groups():
    rng = np.random.default_rng(2)
    ind = (rng.random(2000) < 0.05).astype(int)
    X = np.stack([ind * 2.0 + rng.normal(size=2000), rng.normal(size=2000)], axis=1)
    e = eta_scores(X, ind.astype(float), groups=ind)
    np.testing.assert_allclose(e, [_eta(X[:, 0], ind), _eta(X[:, 1], ind)], rtol=1e-9)


def test_directions_inside_a_span_are_perpendicular_and_in_the_span():
    rng = np.random.default_rng(3)
    basis = np.linalg.qr(rng.normal(size=(20, 5)))[0].T          # [5, 20] orthonormal rows
    U = directions(20, seed=1, n=4, basis=basis)
    np.testing.assert_allclose(U @ U.T, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(U @ basis.T @ basis, U, atol=1e-12)   # no part outside
    # without a basis the first three rows are the first test's directions
    np.testing.assert_allclose(directions(20, 1, n=4)[:3], directions(20, 1))


def test_top_pcs_finds_the_largest_spread():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(5000, 6)) * np.array([5.0, 3.0, 1, 1, 1, 1])
    V, share = top_pcs(X, 2)
    assert abs(abs(V[0, 0]) - 1) < 0.01 and abs(abs(V[1, 1]) - 1) < 0.01
    assert share[0] > share[1] > 0.1


def test_jet_mass_of_two_back_to_back_massless_particles():
    # two massless particles with pT = 100 GeV at phi = 0 and pi, eta = 0: m = 200 GeV
    meta = pd.DataFrame({"pt": [100.0, 100.0, 50.0], "eta": [0.0, 0.0, 0.0],
                         "phi": [0.0, np.pi, 0.0], "E": [100.0, 100.0, 50.0]})
    m = jet_mass(meta, np.array([0, 2, 3]))
    np.testing.assert_allclose(m, [200.0, 0.0], atol=1e-6)


def test_f4_plan_tracks_mass_at_the_requested_share():
    rng = np.random.default_rng(5)
    n_jets = 20000
    offsets = np.concatenate([[0], np.cumsum(np.full(n_jets, 4))])
    mass = rng.gamma(4.0, 30.0, n_jets)
    U = directions(8, 2, n=4)
    p = make_plan(offsets, 8, 1.0, seed=2, split="discovery", U=U, mass=mass, f4_frac=0.05,
                  f4_target_rho=0.30)
    assert abs(p.f4_jet.mean() - 0.05) < 0.006
    assert abs(p.f4_info["rho_realized"] - 0.30) < 0.04
    assert p.f4[offsets[np.flatnonzero(p.f4_jet)[0]]]
    p0 = make_plan(offsets, 8, 1.0, seed=2, split="discovery", U=U)
    assert np.array_equal(p0.f1, p.f1) and np.array_equal(p0.c, p.c)   # F1–F3 unchanged
    s = p.shift(0, len(p.f1))
    want = (p.f1[:, None] * U[0] + p.f2[:, None] * U[1] + p.c[:, None] * U[2]
            + p.f4[:, None] * U[3])
    np.testing.assert_allclose(s, want, atol=1e-5)


def test_decile_groups_and_cosines():
    c = np.array([0, 0, 0.5, 0.7, 1.0, 2.0, 0, 1.5])
    g = decile_groups(c, n_bins=5)
    assert (g[c == 0] == 0).all() and (g[c > 0] >= 1).all()
    assert list(g[[2, 3, 4, 7, 5]]) == sorted(g[[2, 3, 4, 7, 5]])   # monotone in c
    U = np.eye(3)[:2]
    W = np.array([[2.0, 0, 1], [0, 3.0, 1], [0, 0, 0]])           # columns = latents
    np.testing.assert_allclose(decoder_cosines(W, U), [[1, 0, 2 ** -0.5], [0, 1, 2 ** -0.5]])
