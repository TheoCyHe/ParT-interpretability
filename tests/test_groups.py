"""Tests for jetsae.groups and jetsae.baselines on hand-checkable cases."""

import numpy as np
from sklearn.metrics import roc_auc_score

from jetsae.baselines import basis_summaries, binned_spearman, partial_spearman, top_pcs
from jetsae.groups import (
    INACTIVE,
    cooccurrence,
    dendrogram_groups,
    npmi,
    orth_basis,
    overlap,
    rate_matched,
    rate_neighbours,
    span_fit,
    stratified_auc,
    variance_kept,
)


def _codes(rows):
    """Code table [n, 3] from lists of active latents (INACTIVE-padded)."""
    out = np.full((len(rows), 3), INACTIVE, np.uint16)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def test_npmi_together_never_independent():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(4000):
        r = []
        if rng.random() < 0.3:
            r += [0, 1]                    # 0 and 1 always together
        elif rng.random() < 0.3:
            r += [2]                       # 2 never with 0 or 1
        if rng.random() < 0.5:
            r += [3]                       # 3 independent of everything
        rows.append(r)
    cnt, co, n = cooccurrence(_codes(rows), 5)
    v = npmi(cnt, co, n)
    assert np.isclose(v[0, 1], 1.0)
    assert v[0, 2] == -1.0
    assert abs(v[0, 3]) < 0.05
    assert np.isnan(v[4, 0])               # latent 4 never fires


def test_dendrogram_groups_finds_cofiring_block():
    aff = np.full((6, 6), -0.5)
    aff[np.ix_([0, 1, 2], [0, 1, 2])] = 0.9
    aff[np.ix_([3, 4], [3, 4])] = 0.6
    np.fill_diagonal(aff, 1.0)
    groups = [tuple(g) for g in dendrogram_groups(aff, np.ones(6, bool), 2, 3)]
    assert (0, 1, 2) in groups and (3, 4) in groups


def test_overlap_and_variance_kept():
    d = 8
    e = np.eye(d)
    U = orth_basis(e, [0, 1])
    assert np.isclose(overlap(U, U), 1.0)
    assert np.isclose(overlap(U, orth_basis(e, [2, 3])), 0.0)
    assert np.isclose(overlap(U, orth_basis(e, [1, 2])), 0.5)
    C = np.diag([4.0, 1.0] + [0.1] * (d - 2))
    assert np.isclose(variance_kept(U, orth_basis(e, [0]), C), 0.8)   # 4 of 5 kept


def test_span_fit_recovers_signal_in_span():
    rng = np.random.default_rng(1)
    M = rng.normal(size=(2000, 6))
    y = M[:, 0] - 2 * M[:, 1]
    W = np.eye(6)
    tr, te = slice(0, 1000), slice(1000, None)
    assert span_fit(M[tr], y[tr], M[te], y[te], orth_basis(W, [0, 1]))[1] > 0.999
    assert span_fit(M[tr], y[tr], M[te], y[te], orth_basis(W, [2, 3]))[1] < 0.01


def test_rate_matched_uses_neighbours():
    freq = np.array([0.1, 0.11, 0.12, 0.001, 0.0011, 0.0])
    neigh = rate_neighbours(freq, n_near=1)
    assert set(neigh[0]) == {1} and set(neigh[3]) == {4}
    g = rate_matched([0, 3], neigh, np.random.default_rng(0))
    assert list(g) == [1, 4]


def test_stratified_auc_single_cell_equals_sklearn():
    rng = np.random.default_rng(2)
    s = rng.normal(size=500)
    lab = (s + rng.normal(size=500) > 0).astype(int)
    assert np.isclose(stratified_auc(s, lab, np.zeros(500, int)), roc_auc_score(lab, s))


def test_partial_and_binned_spearman_remove_confounder():
    rng = np.random.default_rng(3)
    m = rng.normal(size=20000)
    x = m + 0.3 * rng.normal(size=20000)
    y = m + 0.3 * rng.normal(size=20000)
    assert partial_spearman(x[:, None], y, m)[0] < 0.1
    assert binned_spearman(x[:, None], y, m, 50)[0] < 0.15
    z = y + 0.1 * rng.normal(size=20000)      # tied to y beyond m
    assert partial_spearman(z[:, None], y, m)[0] > 0.8


def test_basis_summaries_by_hand():
    acts = np.array([[1.0, -2.0], [3.0, 0.0], [5.0, 1.0]], np.float32)
    off = np.array([0, 2, 3])
    pt = np.array([1.0, 3.0, 2.0])
    S = basis_summaries(acts, off, pt)
    assert np.allclose(S["mean"][0], [2.0, -1.0]) and np.allclose(S["max"][0], [3.0, 0.0])
    assert np.allclose(S["min"][0], [1.0, -2.0])
    assert np.allclose(S["ptw"][0], [0.25 * 1 + 0.75 * 3, 0.25 * -2])
    assert np.allclose(S["mean"][1], [5.0, 1.0])
    mu, V, share = top_pcs(np.random.default_rng(4).normal(size=(500, 3)) * [3, 1, 0.1])
    assert abs(V[0, 0]) > 0.99 and share[0] > share[1] > share[2]
