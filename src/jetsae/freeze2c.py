"""Freeze 2c (bottom-up claims C1, B3-SAE, C3, B3): helpers of the claim runner
``scripts/freeze2c_claims.py`` that need no data, model or GPU.

- **Claims** are decided as in Freeze 2b (``jetsae.freeze2b.decide_claim``: a list of checks
  ``value op bar``; the claim holds if all pass). The C1 claims keep their own claim file
  (``configs/validation/freeze2c_c1.yaml``) and their own decision code
  (``scripts/c1_claims.py``: ``decide``, ``decide_partial``); ``c1_claim_rows`` turns that
  code's rows into rows of the common ``claims.csv`` without deciding anything again.
- **Frozen inputs** are files named by path and SHA-256 in the claim file
  (``configs/validation/freeze2c.yaml``); ``jetsae.freeze2b.verify_file`` refuses a file whose
  hash differs.
- **Random streams**: every draw uses seed 0 through its own stream
  ``np.random.default_rng([seed, key])`` (``jetsae.freeze2b.stream``).
- **Library versions**: the saved models need the versions pinned in ``uv.lock``;
  ``check_versions`` refuses any other.
- **EFP cross-check**: ``compare_efps`` compares two EFP tables (same jets, same columns,
  largest relative difference).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from jetsae.freeze2b import decide_claim, secondary_rows, sha256_file, stream, verify_file

# Each part runs in its own process and declares one bottom-up analysis (jetsae.guard).
PART_ANALYSIS = {"inputs_c3": "C3", "inputs_b3": "B3", "c1": "C1", "b3s": "B3", "c3": "C3",
                 "b3": "B3"}
INPUT_PARTS = ("inputs_c3", "inputs_b3")
CLAIM_PARTS = ("c1", "b3s", "c3", "b3")

# Display of the C1 tests of scripts/c1_claims.py (op, how the bar is made)
C1_TESTS = {"above_pool_max": (">", "pool maximum"),
            "above_pool_q95_plus": (">=", "pool 95th percentile + margin; value also > 0"),
            "at_least": (">=", ""), "below": ("<", ""), "partial_at_most": ("<=", "")}


def check_versions(pinned: dict[str, str]) -> dict[str, str]:
    """Installed versions of the pinned packages; raises RuntimeError if any differs (the
    saved models are only read with the versions they were written with)."""
    from importlib.metadata import PackageNotFoundError, version

    have = {}
    for pkg in pinned:
        try:
            have[pkg] = version(pkg)
        except PackageNotFoundError:
            have[pkg] = "not installed"
    bad = {p: (have[p], v) for p, v in pinned.items() if have[p] != str(v)}
    if bad:
        raise RuntimeError("library versions differ from uv.lock (installed, pinned): "
                           + ", ".join(f"{p} {h} != {v}" for p, (h, v) in bad.items()))
    return have


def c1_claim_rows(rows: list[dict], texts: dict[str, str]) -> list[dict]:
    """Rows of claims.csv for the C1 claims, from the rows ``scripts/c1_claims.py`` returned
    (``decide`` / ``decide_partial``: one per class or latent with ``passes``, then one
    ``cls == 'all'`` row with ``holds``). Nothing is decided here: ``passes`` and ``holds`` are
    copied."""
    out = []
    for r in rows:
        cid = r["id"]
        text = texts.get(cid, "")
        if r["cls"] == "all":
            out.append({"id": cid, "kind": "primary", "check": "claim",
                        "statistic": "every check passes (scripts/c1_claims.py)",
                        "value": None, "op": "", "bar": None, "bar_from": "", "passes": None,
                        "holds": bool(r["holds"]), "discovery": "", "description": text})
            continue
        op, bar_from = C1_TESTS[r["test"]]
        who = f"#{r['latent']} {r['cls']}" if r["test"] == "partial_at_most" else r["cls"]
        exp = r.get("expect")
        out.append({"id": cid, "kind": "primary", "check": who,
                    "statistic": f"{r['site']} #{r['latent']} {r['metric']}",
                    "value": float(r["value"]), "op": op, "bar": float(r["bar"]),
                    "bar_from": bar_from, "passes": bool(r["passes"]), "holds": None,
                    "discovery": "" if exp is None or (isinstance(exp, float) and math.isnan(exp))
                    else f"{exp}", "description": text})
    return out


def compare_efps(new: pd.DataFrame, ref: pd.DataFrame, columns: list[str]) -> dict:
    """Compare two EFP tables keyed by ``jet_id``: same jets in the same order, the same EFP
    columns, and the largest relative difference |new − ref| / |ref| over every value (0 where
    both are 0; ∞ where only ref is 0)."""
    same_jets = (len(new) == len(ref)
                 and np.array_equal(new["jet_id"].to_numpy(), ref["jet_id"].to_numpy()))
    cols_new = [c for c in new.columns if c not in ("jet_id", "label")]
    cols_ref = [c for c in ref.columns if c not in ("jet_id", "label")]
    out = {"n_jets_new": len(new), "n_jets_ref": len(ref), "same_jets": bool(same_jets),
           "same_columns": cols_new == cols_ref == list(columns),
           "n_columns": len(cols_new)}
    if not (out["same_jets"] and out["same_columns"]):
        out["max_rel_diff"] = float("inf")
        return out
    a = new[columns].to_numpy(np.float64)
    b = ref[columns].to_numpy(np.float64)
    diff = np.abs(a - b)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(diff == 0, 0.0, diff / np.abs(b))
    j = np.unravel_index(int(np.argmax(rel)), rel.shape)
    out.update({"max_rel_diff": float(rel.max()), "max_abs_diff": float(diff.max()),
                "n_values_differing": int((diff > 0).sum()),
                "worst_column": columns[j[1]], "worst_jet_id": int(new["jet_id"].iloc[j[0]])})
    if "label" in new.columns and "label" in ref.columns:
        out["same_labels"] = bool(np.array_equal(new["label"].to_numpy(),
                                                 ref["label"].to_numpy()))
    return out


def split_choose_score(label: np.ndarray, seed: int, key: int) -> np.ndarray:
    """B3S-1's 50/50 split of the tested jets within each class: 0 = choosing half, 1 = scoring
    half. Each class's jets are permuted with the stream ``[seed, key]`` (QCD first, as
    ``jetsae.bottomup.split_rows``); the first half of each permutation chooses."""
    from jetsae.bottomup import split_rows

    choose, _ = split_rows(np.asarray(label), [seed, key])
    half = np.ones(len(label), np.int8)
    half[choose] = 0
    return half


__all__ = ["PART_ANALYSIS", "INPUT_PARTS", "CLAIM_PARTS", "C1_TESTS", "check_versions",
           "c1_claim_rows", "compare_efps", "split_choose_score", "decide_claim",
           "secondary_rows", "sha256_file", "stream", "verify_file"]
