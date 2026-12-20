"""Freeze 2b (bottom-up claims B1, B2, B4): helpers of the claim runner
``scripts/freeze2b_claims.py`` that need no data, model or GPU.

- **Frozen inputs** are named in the claim file (``configs/validation/freeze2b.yaml``) by path and
  SHA-256; ``verify_file`` refuses a file whose hash differs.
- **Random streams.** Every random draw of the runner uses seed 0 (the claim file's ``seed``)
  through its own stream ``np.random.default_rng([seed, key])``, with a fixed key per draw
  (``streams`` in the claim file), so one arm's draws never depend on how many another arm made.
- **Covariance-shaped rotations** (B4's rotated controls, ``scripts/b4_rotated.py``): the edit
  Δ is turned by A = Σ^{1/2} R Σ^{-1/2} (R uniform random orthogonal), then each particle's
  vector is rescaled to its original length. ``cov_shape`` returns (Σ^{1/2}, Σ^{-1/2}) with the
  eigenvalue floor ``b4_rotated`` uses (1e-8 × the largest).
- **Claims.** A primary claim is a list of checks ``value op bar`` on statistics the parts
  computed (or ``value op other statistic``); it holds if all checks pass, or at least
  ``min_pass`` of them. ``decide_claim`` returns the rows of ``claims.csv``: one per check
  (``passes``) and one verdict row (``check == 'claim'``) whose ``holds`` decides the claim.
"""

from __future__ import annotations

import hashlib
import math
import operator
from pathlib import Path

import numpy as np

OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
PART_ANALYSIS = {"inputs": "B4", "b1": "B1", "b2": "B2", "b4": "B4", "b4sub": "B4"}


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_file(path: str | Path, expected: str | None) -> str:
    """SHA-256 of ``path``; raises ValueError if ``expected`` is given and differs."""
    got = sha256_file(path)
    if expected is not None and got != expected:
        raise ValueError(f"{path}: sha256 {got} != frozen {expected}")
    return got


def stream(seed: int, key: int | list[int]) -> np.random.Generator:
    """The random stream of one draw: ``np.random.default_rng([seed, *key])``."""
    return np.random.default_rng([seed, *(key if isinstance(key, list) else [key])])


def cov_shape(S: np.ndarray, floor: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """(Σ^{1/2}, Σ^{-1/2}) of a covariance, eigenvalues floored at floor × the largest
    (as ``scripts/b4_rotated.py``)."""
    lam, V = np.linalg.eigh(np.asarray(S, np.float64))
    lam = np.clip(lam, floor * lam.max(), None)
    return (V * np.sqrt(lam)) @ V.T, (V / np.sqrt(lam)) @ V.T


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def decide_claim(claim: dict, values: dict) -> list[dict]:
    """Rows of claims.csv for one primary claim: one per check, then the verdict row.
    A missing or non-finite statistic fails its check and makes the claim ``missing``."""
    rows, n_pass, missing = [], 0, False
    for ch in claim["checks"]:
        v = _num(values.get(ch["stat"]))
        bar = _num(values.get(ch["bar_stat"])) if "bar_stat" in ch else _num(ch["bar"])
        ok = math.isfinite(v) and math.isfinite(bar) and bool(OPS[ch["op"]](v, bar))
        missing |= not (math.isfinite(v) and math.isfinite(bar))
        n_pass += ok
        rows.append({"id": claim["id"], "kind": "primary", "check": ch.get("name", ch["stat"]),
                     "statistic": ch["stat"], "value": v, "op": ch["op"], "bar": bar,
                     "bar_from": ch.get("bar_stat", ""), "passes": ok, "holds": None,
                     "discovery": ch.get("discovery", "")})
    need = claim.get("min_pass", len(claim["checks"]))
    holds = None if missing and n_pass < need else n_pass >= need
    rows.append({"id": claim["id"], "kind": "primary", "check": "claim",
                 "statistic": f"{n_pass} of {len(claim['checks'])} checks pass "
                              f"(needs {need})", "value": float(n_pass), "op": ">=",
                 "bar": float(need), "bar_from": "", "passes": None,
                 "holds": holds, "discovery": claim.get("discovery", ""),
                 "description": claim["text"]})
    for r in rows:
        r.setdefault("description", claim["text"])
    return rows


def secondary_rows(row: dict, values: dict) -> list[dict]:
    """Rows of claims.csv for one secondary row: its statistics, no pass or fail."""
    return [{"id": row["id"], "kind": "secondary", "check": s, "statistic": s,
             "value": values.get(s), "op": "", "bar": None, "bar_from": "", "passes": None,
             "holds": None, "discovery": row.get("discovery", "") if i == 0 else "",
             "description": row["text"]} for i, s in enumerate(row["stats"])]


__all__ = ["OPS", "PART_ANALYSIS", "sha256_file", "verify_file", "stream", "cov_shape",
           "decide_claim", "secondary_rows"]
