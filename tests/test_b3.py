"""Tests for jetsae.b3 (B3 EFP search helpers)."""

import numpy as np
import pytest

from jetsae.b3 import (
    EFPSpec,
    agreement,
    candidate_scores,
    draw_pairs,
    misordered,
    particles_epxpypz,
    weighted_r2,
)


def massless(pt, y, phi):
    return np.array([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(y), pt * np.cosh(y)])


def test_agreement_ties_and_order():
    f = np.array([0.0, 1.0, 2.0, 2.0])
    g = np.array([0.0, 2.0, 1.0, 5.0])
    pairs = (np.array([1, 2, 3]), np.array([0, 1, 2]))
    # pair (1,0): both +, agree; (2,1): f +, g −, disagree; (3,2): f tied -> 1/2
    assert agreement(f, g, pairs) == pytest.approx((1 + 0 + 0.5) / 3)
    w = np.array([1.0, 0.0, 2.0])
    assert agreement(f, g, pairs, w) == pytest.approx((1 * 1 + 0.5 * 2) / 3)


def test_misordered_and_candidate_sign():
    part = np.array([0.0, 1.0, 2.0, 3.0])
    sur = np.array([0.0, 2.0, 1.0, 3.0])
    pairs = (np.array([1, 2, 3]), np.array([0, 1, 2]))
    i, j = misordered(part, sur, pairs)
    assert list(zip(i, j, strict=True)) == [(2, 1)]
    # candidate 0 orders like ParT, candidate 1 reversed: both score 1, signs +1 / −1
    F = np.column_stack([part, -part])
    score, sign = candidate_scores(F, part, (i, j))
    assert score.tolist() == [1.0, 1.0]
    assert sign.tolist() == [1.0, -1.0]


def test_draw_pairs_within_class_distinct():
    label = np.array([1, 1, 1, 0, 0])
    i, j = draw_pairs("toptop", label, 1000, np.random.default_rng(0))
    assert (i != j).all() and (label[i] == 1).all() and (label[j] == 1).all()
    i, j = draw_pairs("topqcd", label, 100, np.random.default_rng(0))
    assert (label[i] == 1).all() and (label[j] == 0).all()


def test_weighted_r2_matches_plain():
    rng = np.random.default_rng(1)
    y = rng.normal(size=50)
    p = y + rng.normal(size=50) * 0.3
    plain = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert weighted_r2(y, p) == pytest.approx(plain)


def test_particles_drop_padding():
    v = np.zeros((1, 3, 4), np.float32)
    v[0, 0] = massless(10.0, 0.0, 0.0)
    v[0, 1] = massless(5.0, 0.1, 0.2)
    v[0, 2] = v[0, 0]                      # wrap padding repeats a real particle
    m = np.array([[True, True, False]])
    ev = particles_epxpypz(v, m)
    assert ev[0].shape == (2, 4)
    assert ev[0][0, 0] == pytest.approx(10.0)   # E first


def test_efp_one_edge_by_hand():
    pytest.importorskip("energyflow")
    from jetsae.b3 import compute_efps, efp_catalogue
    # two particles: pT 1 and 3 (z = 1/4, 3/4), distance θ = 0.5 in (y, φ)
    v = np.stack([massless(1.0, 0.0, 0.0), massless(3.0, 0.3, 0.4)])[None]
    ev = particles_epxpypz(v, np.ones((1, 2), bool))
    spec = EFPSpec("t", dmax=1, beta=1.0, kappa=1.0, connected_only=False)
    cat = efp_catalogue(spec)
    assert cat["edges"].tolist() == ["0-1"] and bool(cat["irc_safe"].iloc[0])
    X = compute_efps(ev, spec, n_jobs=1)
    # sum over ordered pairs i, j of z_i z_j θ_ij = 2 · (1/4)(3/4)(0.5)
    assert X.iloc[0, 0] == pytest.approx(2 * 0.25 * 0.75 * 0.5, rel=1e-6)
    assert not EFPSpec("u", 1, 1.0, 0.5, True).irc_safe
