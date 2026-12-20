"""Freeze 2c claim runner: the claim file, the helpers (C1 rows, EFP
comparison, B3S-1's split, versions), C3's fit and statistics on a toy curve, and (where the
discovery data are present, i.e. not in CI) a CPU smoke run of every part."""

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
from jetsae.freeze2c import (
    PART_ANALYSIS,
    c1_claim_rows,
    check_versions,
    compare_efps,
    split_choose_score,
)
from jetsae.provenance import load_config

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "configs/validation/freeze2c.yaml"
C1_CLAIMS = ROOT / "configs/validation/freeze2c_c1.yaml"


def _runner():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("freeze2c_claims",
                                                  ROOT / "scripts/freeze2c_claims.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── guard ───────────────────────────────────────────────────────────────────────────────


# The project's tests of the split guard's refusals are not part of this release: the
# guard does nothing here (src/jetsae/guard.py).


def test_parts_declare_their_own_analysis():
    assert PART_ANALYSIS == {"inputs_c3": "C3", "inputs_b3": "B3", "c1": "C1", "b3s": "B3",
                             "c3": "C3", "b3": "B3"}


@pytest.mark.parametrize("part", ["inputs_c3", "inputs_b3"])
def test_inputs_only_from_discovery(monkeypatch, part):
    run = _runner()
    monkeypatch.setattr(guard, "_declared", None)
    with pytest.raises(ValueError, match="discovery half A"):
        run.guard_part(part, "validation")


# ── claim file ──────────────────────────────────────────────────────────────────────────


def test_claim_file_lists_the_primary_claims():
    cfg = load_config(CLAIMS)
    c1 = load_config(C1_CLAIMS)
    c1_ids = [c["id"] for c in c1["claims"]]
    assert c1_ids == ["C1-1", "C1-2", "C1-3", "C1-4", "C1-6", "C1-7"]
    assert list(cfg["c1"]["texts"]) == c1_ids
    assert cfg["c1"]["claims"] == "configs/validation/freeze2c_c1.yaml"
    ids = [c["id"] for c in cfg["claims"]]
    assert ids == ["B3S-1", "C3-1", "C3-2", "C3-4", "B3-1", "B3-4"]
    assert len(c1_ids) + len(ids) == 12
    bars = {c["id"]: [(ch["op"], ch["bar"]) for ch in c["checks"]] for c in cfg["claims"]}
    assert bars["B3S-1"] == [("<", 0.05)] * 2
    assert bars["C3-1"] == [(">=", 0.99)] * 4
    assert bars["C3-2"] == [("<=", 0.0005)] * 2
    assert bars["C3-4"] == [("<=", 0.05)] * 2
    assert bars["B3-1"] == [("<", 0.02)]
    assert bars["B3-4"] == [(">=", 0.99)] * 7
    assert [ch["name"] for ch in cfg["claims"][-1]["checks"]] == cfg["b3"]["irc_safe_chosen"]
    assert all(c["text"] for c in cfg["claims"]) and all(s["text"] for s in cfg["secondary"])
    assert cfg["draws"] == {"b3s_boot": 1000, "c3_boot": 200, "b3_pairs": 2000000}
    assert cfg["versions"] == {"scikit-learn": "1.9.1", "numpy": "2.4.6", "joblib": "1.6.0",
                               "energyflow": "1.4.0"}


def test_claim_file_settings_match_the_discovery_runs():
    cfg = load_config(CLAIMS)
    b3s = load_config(ROOT / cfg["settings"]["b3s"])
    assert b3s["probe"]["n_boot"] == cfg["draws"]["b3s_boot"]
    assert b3s["sites"] == ["L3", "L4"] and b3s["random_dict_seeds"] == [1, 2, 3]
    assert b3s["d2"] == {"k_max": 4, "margin": 0.05}
    c3 = load_config(ROOT / cfg["settings"]["c3"])
    assert (c3["n_pcs"], c3["arc_nodes"], c3["score_knots"], c3["off_pcs"], c3["label_bins"],
            c3["min_per_class"], c3["n_boot"], c3["seed"]) == (3, 300, 40, 8, 50, 50, 200, 0)
    b3 = load_config(ROOT / cfg["settings"]["b3"])
    assert sum(1 for _ in b3["efp"]["sets"]) == 5 and b3["surrogate"] == {"kind": "gbm",
                                                                          "params": {}}


def test_claim_file_efps_are_in_the_catalogue():
    """Needs B3's EFP catalogue, a results/ file that is not part of the public code release."""
    cfg = load_config(CLAIMS)
    path = ROOT / cfg["frozen"]["efp_catalogue"]["file"]
    if not path.exists():
        pytest.skip(f"{cfg['frozen']['efp_catalogue']['file']} is not in this checkout")
    cat = pd.read_csv(path)
    assert len(cat) == 181 and set(cfg["b3"]["top5"]) <= set(cat.efp)
    safe = cat.set_index("efp").loc[cfg["b3"]["irc_safe_chosen"], "irc_safe"]
    assert safe.all()


# ── helpers ─────────────────────────────────────────────────────────────────────────────


def test_c1_rows_copy_the_c1_decisions():
    rows = [
        {"id": "C1-1", "cls": "top", "site": "L3", "latent": 64, "metric": "rank0_share",
         "test": "above_pool_max", "value": 0.4, "bar": 0.28, "passes": True, "expect": 0.3964},
        {"id": "C1-1", "cls": "all", "site": "L3", "latent": 64, "metric": "rank0_share",
         "test": "above_pool_max", "holds": True},
        {"id": "C1-7", "cls": "qcd", "site": "L4", "latent": 377, "metric": "partial_mean",
         "test": "partial_at_most", "value": -0.5, "bar": -0.6, "passes": False,
         "expect": None},
        {"id": "C1-7", "cls": "all", "site": "L4", "latent": -1, "metric": "partial",
         "test": "partial_at_most", "holds": False},
    ]
    out = c1_claim_rows(rows, {"C1-1": "t1", "C1-7": "t7"})
    assert [r["check"] for r in out] == ["top", "claim", "#377 qcd", "claim"]
    assert out[0]["passes"] is True and out[0]["op"] == ">" and out[0]["holds"] is None
    assert out[1]["holds"] is True and out[3]["holds"] is False
    assert out[2]["passes"] is False and out[2]["discovery"] == ""
    assert all(r["description"] for r in out)


def test_compare_efps():
    jid = np.arange(5)
    a = pd.DataFrame({"jet_id": jid, "label": [0, 1, 0, 1, 1], "e1": [1.0, 2, 3, 0, 5],
                      "e2": [1e-8, 2e-8, 3e-8, 4e-8, 5e-8]})
    assert compare_efps(a, a.copy(), ["e1", "e2"])["max_rel_diff"] == 0.0
    b = a.copy()
    b.loc[1, "e2"] = 2e-8 * (1 + 3e-6)
    c = compare_efps(a, b, ["e1", "e2"])
    assert np.isclose(c["max_rel_diff"], 3e-6, rtol=1e-6) and c["worst_column"] == "e2"
    assert c["worst_jet_id"] == 1 and c["same_labels"]
    assert compare_efps(a.iloc[1:], b, ["e1", "e2"])["max_rel_diff"] == float("inf")
    assert not compare_efps(a, b[["jet_id", "label", "e2", "e1"]], ["e1", "e2"])["same_columns"]
    z = b.copy()
    z.loc[3, "e1"] = 1e-3                     # reference value 0, new value not: infinite
    assert compare_efps(z, a, ["e1", "e2"])["max_rel_diff"] == float("inf")


def test_split_is_half_per_class_and_reproducible():
    rng = np.random.default_rng(1)
    lab = rng.integers(0, 2, 1001)
    h = split_choose_score(lab, 0, 31)
    assert np.array_equal(h, split_choose_score(lab, 0, 31))
    assert not np.array_equal(h, split_choose_score(lab, 0, 32))
    for c in (0, 1):
        n = (lab == c).sum()
        assert ((h == 0) & (lab == c)).sum() == n // 2
    # the stream is np.random.default_rng([0, 31]), QCD first
    r = np.random.default_rng([0, 31])
    q = r.permutation(np.flatnonzero(lab == 0))
    assert (h[q[:len(q) // 2]] == 0).all() and (h[q[len(q) // 2:]] == 1).all()


def test_check_versions():
    from importlib.metadata import version

    have = check_versions({"numpy": version("numpy")})
    assert have == {"numpy": version("numpy")}
    with pytest.raises(RuntimeError, match="numpy"):
        check_versions({"numpy": "0.0.1"})
    with pytest.raises(RuntimeError, match="not installed"):
        check_versions({"surely-not-a-package-xyz": "1.0"})


# ── C3: fit and statistics on a toy curve ───────────────────────────────────────────────


def test_c3_fit_and_stats_on_a_toy_curve(monkeypatch):
    """Class tokens on a bent 1-D curve in 6 dimensions with tiny noise, ordered by the score:
    position along the frozen curve orders jets like the score, the off-curve share is tiny,
    and the label test runs (bins with >= 50 jets of each class). Importing
    scripts/c3_class_token.py declares analysis C3; monkeypatch undoes that after the test."""
    from types import SimpleNamespace

    monkeypatch.setattr(guard, "_declared", None)

    from c3_class_token import score_basis

    run = _runner()
    rng = np.random.default_rng(0)
    n = 6000
    y = rng.integers(0, 2, n)
    s = rng.normal(2 * y - 1, 1.0)                      # overlapping score distributions
    t = (s - s.min()) / np.ptp(s)
    x = np.c_[10 * t, 5 * np.sin(3 * t), 4 * t ** 2, np.zeros((n, 3))]
    x += 1e-3 * rng.standard_normal(x.shape)
    obs = rng.standard_normal((n, 19))
    A = np.zeros(n, bool)
    A[rng.choice(n, n // 2, replace=False)] = True
    ccfg = {"seed": 0, "n_pcs": 3, "arc_nodes": 60, "score_knots": 10, "off_pcs": 3}
    sb = score_basis(s[A], 10)
    f = run.fit_c3_site(x, s, y, A, obs, sb.transform(s[:, None]), ccfg)
    F = {"score_basis": sb, "bin_edges": np.quantile(s[A], np.linspace(0, 1, 11)[1:-1])}
    B = ~A
    d = SimpleNamespace(y=y[B], s=s[B], obs=obs[B])
    boot = [np.random.default_rng(i).integers(0, B.sum(), B.sum()) for i in range(5)]
    v = run.c3_stats(f, F, x[B], d, boot, 50)
    assert v["rho_position_score_top"] > 0.99 and v["rho_position_score_qcd"] > 0.99
    assert v["offcurve_share"] < 1e-4
    assert v["label_n_bins"] >= 3 and abs(v["label_gain_full"]) < 0.1
    assert v["label_gain_full_lo"] <= v["label_gain_full_hi"]
    assert v["c3_3_r2_qcd"] < 0.2                       # the toy off-curve part is noise


# ── CPU smoke run (needs the discovery data, B1's files and B3's EFP file; not in CI) ────

NEEDED = [ROOT / "data/raw/TopLandscape",
          ROOT / "data/codes/freeze-1a/part_seed0/jets/discovery.parquet",
          ROOT / "data/codes/freeze-1a/part_seed0/Cls0/dense/discovery",
          ROOT / "data/observables/discovery.parquet", ROOT / "results/bottomup/B1",
          ROOT / "data/scratch/acts/part_seed0/L2/discovery",
          ROOT / "data/bottomup/B3/efp_discovery_josh.parquet"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED) or "JETSAE_DATA" in os.environ
                    and not Path(os.environ["JETSAE_DATA"]).exists(),
                    reason="discovery data, B1's files or B3's EFP file not present (CI)")
def test_cpu_smoke_all_parts(tmp_path):
    """Every part on the first discovery jets (B3-SAE at L2, the site with a local activation
    cache), then combine: claims.csv has a verdict row for each of the 12 primary claims."""
    pytest.importorskip("energyflow")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    base = [sys.executable, str(ROOT / "scripts/freeze2c_claims.py"), "--claims", str(CLAIMS),
            "--split", "discovery"]
    b1 = ["--b1-dir", str(ROOT / "results/bottomup/B1")]
    inp, out = tmp_path / "inputs", tmp_path / "claims"

    def call(*a):
        r = subprocess.run([*base, *a], cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]

    call("--part", "inputs_c3", "--out", str(inp), "--n-jets", "30000", "--n-boot", "5", *b1)
    call("--part", "inputs_b3", "--out", str(inp), "--n-jets", "1500", *b1)
    fits = ["--c3-fits", str(inp / "c3_fits.joblib"), "--b3-fits", str(inp / "b3_fits.joblib")]
    call("--part", "c1", "--out", str(out), "--n-jets", "1500")
    call("--part", "b3s", "--out", str(out), "--n-jets", "3000", "--sites", "L2",
         "--n-boot", "5", *b1)
    call("--part", "c3", "--out", str(out), "--n-jets", "30000", "--n-boot", "5", *fits)
    call("--part", "b3", "--out", str(out), "--n-jets", "1500", *fits, *b1)
    call("--part", "combine", "--out", str(out))
    tab = pd.read_csv(out / "claims.csv")
    verdicts = tab[tab.check == "claim"]
    assert verdicts.id.tolist() == ["C1-1", "C1-2", "C1-3", "C1-4", "C1-6", "C1-7", "B3S-1",
                                    "C3-1", "C3-2", "C3-4", "B3-1", "B3-4"]
    # B3S-1 needs L3 and L4 (not run in the smoke): left undecided; the others are decided
    assert verdicts[verdicts.id != "B3S-1"].holds.notna().all()
    assert tab[tab.kind == "secondary"].holds.isna().all()
    vals = json.loads((inp / "values_inputs_b3.json").read_text())
    assert vals["efp_vs_original"]["max_rel_diff"] <= 1e-5
    info = json.loads((out / "run_info.json").read_text())
    assert not info["missing_parts"]
