"""B1 helpers: decision ordering, planing weights, the half draw on the per-jet tables."""

import numpy as np
import pandas as pd
import pytest

from jetsae.b1 import ado, ado_exact, ado_pairs, assemble, auc, draw_pairs, planing_weights
from jetsae.bottomup import HALF_A_PER_CLASS, OBSERVABLES, half_a_rows


def test_ado_hand_case():
    # 2 top (rows 0, 1), 2 QCD (rows 2, 3): 4 pairs (0,2) (0,3) (1,2) (1,3)
    label = np.array([1, 1, 0, 0])
    f = np.array([3.0, 1.0, 2.0, 0.0])   # orders: + , + , - , +
    g = np.array([3.0, 3.0, 2.0, 0.0])   # orders: + , + , + , +
    assert ado_exact(f, g, label) == pytest.approx(3 / 4)
    assert ado_exact(f, f, label) == 1.0
    assert ado_exact(f, -f, label) == 0.0


def test_ado_ties_count_half():
    label = np.array([1, 0])
    assert ado_exact(np.array([1.0, 1.0]), np.array([2.0, 0.0]), label) == 0.5


def test_ado_monotone_invariant_and_sampled_matches_exact():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 400)
    f = rng.normal(size=400) + label
    g = f + rng.normal(scale=0.7, size=400)
    exact = ado_exact(f, g, label)
    assert ado_exact(np.exp(f), 5 * g - 3, label) == pytest.approx(exact)
    assert ado(f, g, label, 400_000, np.random.default_rng(1)) == pytest.approx(exact, abs=0.005)
    pr = draw_pairs(label, 1000, np.random.default_rng(2))
    assert ado_pairs(f, g, pr) == ado_pairs(np.exp(f), g, pr)


def test_planing_weights_flatten_the_variable():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 20000)
    x = rng.normal(size=20000) + 1.5 * label
    assert auc(x, label) > 0.8
    w = planing_weights(x, label, n_bins=50)
    assert auc(x, label, w) == pytest.approx(0.5, abs=0.02)
    for c in (0, 1):   # each class keeps its total weight
        assert w[label == c].sum() == pytest.approx((label == c).sum())


def synthetic_tables(n=45000, seed=0):
    rng = np.random.default_rng(seed)
    jet_id = np.arange(500_000, 500_000 + n, dtype=np.int64)
    label = (rng.random(n) < 0.5).astype(np.int64)
    obs = pd.DataFrame({o: rng.normal(size=n) + label for o in OBSERVABLES})
    obs.insert(0, "label", label)
    obs.insert(0, "jet_id", jet_id)
    obs["jet_pt"] = 600.0
    jets = pd.DataFrame({"jet_id": jet_id, "label": label, "logit": obs["mass"].to_numpy()})
    return obs, jets


def test_assemble_halves_and_drops():
    obs, jets = synthetic_tables()
    obs.loc[7, "tau32"] = np.nan
    shuffled = jets.sample(frac=1.0, random_state=1)   # order of the export must not matter
    d = assemble(obs, shuffled, check_hash=False)
    assert d.info["n_dropped_undefined"] == 1
    assert d.info["dropped_jet_ids"] == [int(obs.jet_id[7])]
    assert (d.df.jet_id.diff().dropna() > 0).all()
    rows_a = half_a_rows(obs["label"].to_numpy())
    expect_a = set(obs.jet_id.to_numpy()[rows_a]) - {int(obs.jet_id[7])}
    assert set(d.df.jet_id[d.df.half == 0]) == expect_a
    assert len(expect_a) in (2 * HALF_A_PER_CLASS, 2 * HALF_A_PER_CLASS - 1)
    assert np.allclose(d.df.part_logit, d.df.mass)


def test_assemble_refuses_wrong_hash_and_label_mismatch():
    obs, jets = synthetic_tables()
    with pytest.raises(RuntimeError, match="hash"):
        assemble(obs, jets, check_hash=True)
    bad = jets.copy()
    bad.loc[0, "label"] = 1 - bad.loc[0, "label"]
    with pytest.raises(RuntimeError, match="labels"):
        assemble(obs, bad, check_hash=False)
