"""Freeze 2b claim runner: claim decisions, covariance shaping, the subsample draw,
and (where the discovery data are present, i.e. not in CI) a CPU smoke run of every part."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jetsae import guard
from jetsae.bottomup import subsample_per_class
from jetsae.freeze2b import cov_shape, decide_claim, secondary_rows, stream

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "configs/validation/freeze2b.yaml"


def _runner():
    spec = importlib.util.spec_from_file_location("freeze2b_claims",
                                                  ROOT / "scripts/freeze2b_claims.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── claim decisions ─────────────────────────────────────────────────────────────────────


def _verdict(rows):
    (v,) = [r for r in rows if r["check"] == "claim"]
    return v["holds"]


def test_all_checks_must_pass():
    c = {"id": "X", "text": "t", "checks": [{"stat": "a", "op": ">=", "bar": 0.25},
                                            {"stat": "p", "op": "<=", "bar": 0.01}]}
    assert _verdict(decide_claim(c, {"a": 0.25, "p": 0.01})) is True     # bars are inclusive
    assert _verdict(decide_claim(c, {"a": 0.3, "p": 0.0101})) is False
    rows = decide_claim(c, {"a": 0.2, "p": 0.001})
    assert [r["passes"] for r in rows[:2]] == [False, True] and _verdict(rows) is False


def test_strict_bars_and_bar_from_statistic():
    c = {"id": "B2-3", "text": "t", "checks": [{"stat": "d", "op": "<", "bar_stat": "q95"}]}
    assert _verdict(decide_claim(c, {"d": 0.4, "q95": 0.75})) is True
    assert _verdict(decide_claim(c, {"d": 0.75, "q95": 0.75})) is False


def test_min_pass_two_of_three():
    c = {"id": "B4-8", "text": "t", "min_pass": 2,
         "checks": [{"stat": f"p{i}", "op": "<=", "bar": 0.01} for i in range(3)]}
    assert _verdict(decide_claim(c, {"p0": 0.015, "p1": 0.01, "p2": 0.005})) is True
    assert _verdict(decide_claim(c, {"p0": 0.015, "p1": 0.02, "p2": 0.005})) is False


def test_missing_statistic_leaves_claim_undecided():
    c = {"id": "X", "text": "t", "checks": [{"stat": "a", "op": ">=", "bar": 1}]}
    assert _verdict(decide_claim(c, {})) is None
    assert _verdict(decide_claim(c, {"a": float("nan")})) is None


def test_claim_file_lists_the_twelve_primary_claims():
    from jetsae.provenance import load_config

    cfg = load_config(CLAIMS)
    ids = [c["id"] for c in cfg["claims"]]
    assert ids == ["B1-1", "B1-2", "B1-3", "B1-4", "B2-1", "B2-2", "B2-3", "B4-2", "B4-3",
                   "B4-5", "B4-6", "B4-8"]
    assert all(c["text"] for c in cfg["claims"]) and all(s["text"] for s in cfg["secondary"])
    rows = secondary_rows(cfg["secondary"][0], {})
    assert all(r["holds"] is None and r["passes"] is None for r in rows)
    assert cfg["draws"]["b4_3_rotations"] == 5000 and cfg["draws"]["b4_8_rotations"] == 1000


# ── statistics helpers ──────────────────────────────────────────────────────────────────


def test_cov_shape_is_square_root_and_inverse():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 6))
    S = A @ A.T + 0.1 * np.eye(6)
    R12, Rm12 = cov_shape(S)
    assert np.allclose(R12 @ R12, S) and np.allclose(R12 @ Rm12, np.eye(6))


def test_streams_are_independent_and_reproducible():
    a = stream(0, 21).standard_normal(3)
    assert np.array_equal(a, stream(0, 21).standard_normal(3))
    assert not np.array_equal(a, stream(0, 22).standard_normal(3))
    assert np.array_equal(stream(0, [48, 159]).random(2), np.random.default_rng([0, 48, 159])
                          .random(2))


def test_subsample_matches_the_sweep_draw():
    """The helper reproduces load_half's former inline draw (the sweep's 20,000 jets)."""
    rng = np.random.default_rng(3)
    label = rng.integers(0, 2, 500)
    keep = rng.random(500) > 0.1
    old = np.random.default_rng([0, 7])
    sub = np.zeros_like(keep)
    for c in (0, 1):
        cand = np.flatnonzero(keep & (label == c))
        sub[old.choice(cand, min(60, len(cand)), replace=False)] = True
    new = subsample_per_class(keep, label, 60, 0)
    assert np.array_equal(sub, new) and new.sum() == 120 and not (new & ~keep).any()


# ── guard ───────────────────────────────────────────────────────────────────────────────


# The project's tests of the split guard's refusals are not part of this release: the
# guard does nothing here (src/jetsae/guard.py).


def test_inputs_only_from_discovery(monkeypatch):
    run = _runner()
    monkeypatch.setattr(guard, "_declared", None)
    with pytest.raises(ValueError, match="discovery half A"):
        run.guard_part("inputs", "validation")


# ── CPU smoke run (needs the discovery data, the checkpoint and B1's models) ─────────────

NEEDED = [ROOT / "data/raw/TopLandscape", ROOT / "data/runs/part/part_seed0/best.pt",
          ROOT / "data/codes/freeze-1a/part_seed0/jets/discovery.parquet",
          ROOT / "data/observables/discovery.parquet", ROOT / "results/bottomup/B1",
          ROOT / "results/bottomup/part_seed0/discovery/b2/job35474370/directions.npz",
          ROOT / "results/bottomup/part_seed0/discovery/b4_attr/job35474359/mean_z_halfA.npz"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED) or "JETSAE_DATA" in os.environ
                    and not Path(os.environ["JETSAE_DATA"]).exists(),
                    reason="discovery data, checkpoint or frozen inputs not present (CI)")
def test_cpu_smoke_all_parts(tmp_path):
    """Every part on the first 1,500 discovery jets with 3 random draws per test and 6 latents
    per scan, then combine: claims.csv has a verdict row per primary claim."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    base = [sys.executable, str(ROOT / "scripts/freeze2b_claims.py"), "--claims", str(CLAIMS),
            "--split", "discovery"]
    smoke = ["--n-jets", "1500", "--max-controls", "3", "--scan-limit", "6"]
    inp = tmp_path / "inputs"
    out = tmp_path / "claims"

    def call(*a):
        r = subprocess.run([*base, *a], cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]

    call("--part", "inputs", "--out", str(inp), "--n-jets", "1500")
    over = ["--edit-stats", str(inp / "edit_stats.npz"), "--families", str(inp / "families.csv")]
    call("--part", "b1", "--out", str(out), "--b1-dir", str(ROOT / "results/bottomup/B1"),
         "--n-jets", "1500", "--max-controls", "1000")
    for part in ("b2", "b4", "b4sub"):
        call("--part", part, "--out", str(out), *smoke, *over)
    call("--part", "combine", "--out", str(out))
    tab = pd.read_csv(out / "claims.csv")
    verdicts = tab[tab.check == "claim"]
    assert len(verdicts) == 12 and verdicts.holds.notna().all()
    info = json.loads((out / "run_info.json").read_text())
    assert not info["missing_parts"]
    # (B1's smoke jets are the first 1,500 discovery jets, the GPU parts' their half B; on the
    # full run all three test the same jets, which combine checks)
    assert info["jet_hashes"]["b2"] == info["jet_hashes"]["b4"]
