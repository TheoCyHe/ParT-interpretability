"""Observables: hand-checkable cases, brute-force references, and FastJet (Linux only)."""

import itertools
import math

import numpy as np
import pytest

from jetsae.observables import (
    W_MASS,
    constituents_from_lists,
    jet_observables,
    kt_axes,
    token_observables,
)


def massless(pt, y, phi):
    return [pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(y), pt * math.cosh(y)]


def dr(a, b):
    dphi = abs(a[2] - b[2])
    dphi = 2 * math.pi - dphi if dphi > math.pi else dphi
    return math.hypot(a[1] - b[1], dphi)


def random_jet(rng, n, prongs=3):
    """Massless constituents around `prongs` centres, p_T-falling (realistic toy)."""
    centres = rng.normal(0, 0.3, size=(prongs, 2))
    out = []
    for i in range(n):
        c = centres[i % prongs]
        out.append(massless(rng.exponential(30) + 0.5, c[0] + rng.normal(0, 0.05),
                            c[1] + rng.normal(0, 0.05)))
    return np.array(out)


def obs(jets):
    return jet_observables(constituents_from_lists(jets))


# ── hand-checked ──────────────────────────────────────────────────────────────────────


def test_mass_multiplicity_leading_fraction():
    p1, p2 = [10, 0, 0, 10], [0, 10, 0, 10]        # sum (10, 10, 0, 20): m² = 400 - 200
    o = obs([np.array([p1, p2])]).iloc[0]
    assert o["mass"] == pytest.approx(math.sqrt(200))
    assert o["jet_pt"] == pytest.approx(math.sqrt(200))
    assert o["multiplicity"] == 2
    assert o["lead_pt_frac"] == pytest.approx(10 / math.sqrt(200))


def test_two_particle_ecfs():
    jet = np.array([massless(10, 0, 0), massless(10, 0, math.pi / 2)])   # ΔR = π/2
    o = obs([jet]).iloc[0]
    assert o["C1_b1"] == pytest.approx(100 * (math.pi / 2) / 400)
    assert o["C1_b2"] == pytest.approx(100 * (math.pi / 2) ** 2 / 400)
    assert o["C2_b1"] == 0 and o["D2_b1"] == 0                          # ECF(3) = 0


def test_three_particle_c2_d2():
    # p_T 1, 2, 3 on a line in y at 0, 0.1, 0.3 (φ = 0): ΔR 0.1, 0.3, 0.2
    jet = np.array([massless(3, 0.3, 0), massless(2, 0.1, 0), massless(1, 0.0, 0)])
    e1 = 6
    e2 = 1 * 2 * 0.1 + 1 * 3 * 0.3 + 2 * 3 * 0.2
    e3 = 6 * 0.1 * 0.3 * 0.2
    o = obs([jet]).iloc[0]
    assert o["C2_b1"] == pytest.approx(e3 * e1 / e2**2)
    assert o["D2_b1"] == pytest.approx(e3 * e1**3 / e2**3)


def test_tau1_two_particles_wta():
    # WTA axis sits on the harder particle: τ1 = 10 × 0.4 / (40 × 0.8)
    jet = np.array([massless(30, 0, 0), massless(10, 0.4, 0)])
    o = obs([jet]).iloc[0]
    assert o["tau1"] == pytest.approx(0.125)
    assert o["tau2"] == 0 and o["tau3"] == 0 and np.isnan(o["tau32"])


def test_n_prong_toy_jets():
    # three tight prongs: τ3 small relative to τ2; one prong: τ1 small
    rng = np.random.default_rng(0)
    three = []
    for c in [(0.0, 0.0), (0.4, 0.1), (-0.2, 0.35)]:
        three += [massless(50 + rng.uniform(), c[0] + 1e-3 * k, c[1]) for k in range(4)]
    o = obs([np.array(three)]).iloc[0]
    assert o["tau32"] < 0.01 and o["tau21"] > 0.3
    exact = [massless(50, 0, 0), massless(40, 0.4, 0.1), massless(30, -0.2, 0.35)]
    o = obs([np.array(exact)]).iloc[0]
    assert o["tau3"] == 0 and o["tau2"] > 0


def test_n3_four_particles_by_hand():
    pts = [4.0, 3.0, 2.0, 1.0]
    pos = [(0, 0), (0.1, 0), (0, 0.3), (0.5, 0.5)]
    jet = np.array([massless(p, y, f) for p, (y, f) in zip(pts, pos, strict=True)])
    z = np.array(pts) / sum(pts)
    P = [(p, y, f) for p, (y, f) in zip(pts, pos, strict=True)]
    d = {(i, j): dr(P[i], P[j]) for i, j in itertools.combinations(range(4), 2)}
    two_smallest = sorted(d.values())[:2]
    e4 = z.prod() * two_smallest[0] * two_smallest[1]
    e3 = sum(z[i] * z[j] * z[k] * min(d[(i, j)], d[(i, k)], d[(j, k)])
             for i, j, k in itertools.combinations(range(4), 3))
    assert obs([jet]).iloc[0]["N3_b1"] == pytest.approx(e4 / e3**2)


# ── brute-force references on random jets ─────────────────────────────────────────────


def brute(jet, beta):
    P = [(math.hypot(p[0], p[1]), 0.5 * math.log((p[3] + p[2]) / (p[3] - p[2])),
          math.atan2(p[1], p[0])) for p in jet]
    P.sort(key=lambda t: -t[0])
    D = lambda i, j: dr(P[i], P[j]) ** beta  # noqa: E731
    n = len(P)
    pt = [p[0] for p in P]
    e1 = sum(pt)
    e2 = sum(pt[i] * pt[j] * D(i, j) for i, j in itertools.combinations(range(n), 2))
    e3 = sum(pt[i] * pt[j] * pt[k] * D(i, j) * D(i, k) * D(j, k)
             for i, j, k in itertools.combinations(range(n), 3))
    c = range(min(n, 50))
    f2 = sum(pt[i] * pt[j] * D(i, j) for i, j in itertools.combinations(c, 2))
    f3 = sum(pt[i] * pt[j] * pt[k] * D(i, j) * D(i, k) * D(j, k)
             for i, j, k in itertools.combinations(c, 3))
    f4 = sum(pt[i] * pt[j] * pt[k] * pt[m]
             * math.prod(D(a, b) for a, b in itertools.combinations((i, j, k, m), 2))
             for i, j, k, m in itertools.combinations(c, 4))
    z = [p / e1 for p in pt]
    c40 = range(min(n, 40))
    g3 = sum(z[i] * z[j] * z[k] * min(D(i, j), D(i, k), D(j, k))
             for i, j, k in itertools.combinations(c40, 3))
    g4 = sum(z[i] * z[j] * z[k] * z[m] * math.prod(sorted(
             D(a, b) for a, b in itertools.combinations((i, j, k, m), 2))[:2])
             for i, j, k, m in itertools.combinations(c40, 4))
    return {"C1": e2 / e1**2, "C2": e3 * e1 / e2**2, "D2": e3 * e1**3 / e2**3,
            "C3": f4 * f2 / f3**2, "N3": g4 / g3**2}


@pytest.mark.parametrize("n", [5, 12])
def test_ecfs_match_brute_force(n):
    rng = np.random.default_rng(n)
    jet = random_jet(rng, n)
    o = obs([jet]).iloc[0]
    for beta, tag in ((1.0, "b1"), (2.0, "b2")):
        ref = brute(jet, beta)
        for k, v in ref.items():
            assert o[f"{k}_{tag}"] == pytest.approx(v, rel=1e-9), (k, tag)


def test_c3_n3_truncation():
    """C3 uses the leading 50 and N3 the leading 40 constituents: extra soft particles beyond
    50 leave C3 unchanged and change N3 only through z's normalization."""
    rng = np.random.default_rng(1)
    jet = random_jet(rng, 50)
    soft = np.array([massless(1e-3, 0.1 * k, 0.2) for k in range(5)])
    a, b = obs([jet]).iloc[0], obs([np.concatenate([jet, soft])]).iloc[0]
    assert a["C3_b1"] == pytest.approx(b["C3_b1"], rel=1e-12)
    assert a["N3_b1"] == pytest.approx(b["N3_b1"], rel=1e-3)


# ── token level ───────────────────────────────────────────────────────────────────────


def three_prong_jet():
    """Prongs A (hardest), B, C, each 3 tight particles; pair (A, C) has mass nearest 80.4."""
    def prong(pt, y, phi):
        return [massless(pt / 3, y + 1e-3 * k, phi) for k in range(3)]

    # mass of two massless prongs: m² = 2 pT1 pT2 (cosh Δy - cos Δφ)
    return np.array(prong(300, 0, 0) + prong(150, 0.0, 0.6) + prong(200, 0.25, 0.0))


def test_subjets_and_w_pair():
    jet = three_prong_jet()
    c = constituents_from_lists([jet])
    tok, wmass = token_observables(c)
    # p_T-sorted particles: A (100 x3), C (66.7 x3), B (50 x3) -> subjets 0, 1, 2
    np.testing.assert_array_equal(tok["subjet3"], [0, 0, 0, 1, 1, 1, 2, 2, 2])
    masses = {}
    P = {0: (300, 0, 0), 1: (200, 0.25, 0.0), 2: (150, 0.0, 0.6)}
    for i, j in itertools.combinations(range(3), 2):
        (p1, y1, f1), (p2, y2, f2) = P[i], P[j]
        masses[(i, j)] = math.sqrt(2 * p1 * p2 * (math.cosh(y1 - y2) - math.cos(f1 - f2)))
    best = min(masses, key=lambda k: abs(masses[k] - W_MASS))
    want = np.isin(tok["subjet3"], best)
    np.testing.assert_array_equal(tok["w_pair"], want)
    assert wmass[0] == pytest.approx(masses[best], rel=1e-3)


def test_token_truncation_and_small_jets():
    rng = np.random.default_rng(2)
    big, small = random_jet(rng, 130), random_jet(rng, 2)
    tok, _ = token_observables(constituents_from_lists([big, small], jet_id=[7, 9]))
    assert (tok["jet_id"] == 7).sum() == 128 and tok["rank"].max() == 127
    assert (tok.loc[tok["jet_id"] == 9, "subjet3"] == -1).all()


# ── FastJet (Linux CI; FastJet has no Windows wheels) ─────────────────────────────────


@pytest.mark.parametrize("seed", range(5))
def test_reclustering_matches_fastjet(seed):
    fj = pytest.importorskip("fastjet")
    rng = np.random.default_rng(100 + seed)
    for _ in range(40):
        jet = random_jet(rng, int(rng.integers(4, 90)), prongs=int(rng.integers(1, 4)))
        jet = jet[np.argsort(-np.hypot(jet[:, 0], jet[:, 1]), kind="stable")]
        parts = []
        for i, p in enumerate(jet):
            pj = fj.PseudoJet(*map(float, p))
            pj.set_user_index(i)
            parts.append(pj)
        ours_wta = kt_axes(*jet.T, wta=True, n_min=1)
        cs = fj.ClusterSequence(parts, fj.JetDefinition(fj.kt_algorithm, 1000.0,
                                                        fj.WTA_pt_scheme))
        for N in (1, 2, 3):
            ref = sorted(cs.exclusive_jets(N), key=lambda j: -j.pt())
            for s, j in enumerate(ref):
                assert ours_wta["y"][N - 1, s] == pytest.approx(j.rap(), abs=1e-9)
                dphi = (ours_wta["phi"][N - 1, s] - j.phi() + math.pi) % (2 * math.pi) - math.pi
                assert abs(dphi) < 1e-9
                assert ours_wta["pt"][N - 1, s] == pytest.approx(j.pt(), rel=1e-9)
        ours_e = kt_axes(*jet.T, wta=False, n_min=3)
        cs_e = fj.ClusterSequence(parts, fj.JetDefinition(fj.kt_algorithm, 1000.0, fj.E_scheme))
        ref3 = sorted(cs_e.exclusive_jets(3), key=lambda j: -j.pt())
        want = np.empty(len(jet), int)
        for s, j in enumerate(ref3):
            for c in j.constituents():
                want[c.user_index()] = s
        np.testing.assert_array_equal(ours_e["labels3"], want)


def test_tau_matches_fastjet_axes():
    """τ_N from our observables equals τ_N computed with FastJet's WTA exclusive-kT axes."""
    fj = pytest.importorskip("fastjet")
    rng = np.random.default_rng(7)
    jets = [random_jet(rng, int(rng.integers(5, 80))) for _ in range(30)]
    o = obs(jets)
    for row, jet in zip(o.itertuples(), jets, strict=True):
        parts = [fj.PseudoJet(*map(float, p)) for p in jet]
        cs = fj.ClusterSequence(parts, fj.JetDefinition(fj.kt_algorithm, 1000.0,
                                                        fj.WTA_pt_scheme))
        pts = np.hypot(jet[:, 0], jet[:, 1])
        for N in (1, 2, 3):
            axes = cs.exclusive_jets(N)
            num = sum(pt * min(p.delta_R(a) for a in axes) for pt, p in zip(pts, parts,
                                                                             strict=True))
            assert getattr(row, f"tau{N}") == pytest.approx(num / (pts.sum() * 0.8), rel=1e-9)
