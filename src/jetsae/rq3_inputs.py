"""Inputs for the RQ3 pilot fixed on `discovery` (DECISIONS.md, Nov 27 "after the follow-ups",
items 3 and 4): saved pattern statistics (for LEACE and pattern-direction edits) and fs4 spans.

Where things are (``configs/rq3/inputs.yaml`` names the job folder of each site):
- ``<job>/coverage/patterns/patterns_<site>.npz``: arrays named ``<pop>__<name>`` with pop in
  {top, qcd, pooled}:
    ``<pop>__mean``, ``<pop>__cov``            particle-level activation mean [d], covariance [d, d]
    ``<pop>__jetmean_mean``, ``<pop>__jetmean_cov``   the same for jet-mean activations
    ``<pop>__<prop>__<z|ns>__particle_cross``  Cov(particle activation, property) [d]
    ``<pop>__<prop>__<z|ns>__jet_cross``       Cov(jet-mean activation, property) [d]
  The property is standardized within the population: ``z`` = (value − mean)/sd, ``ns`` = normal
  scores. Every particle carries its jet's property. Activations are raw (cache units).
  ``manifest_<site>.csv`` lists each array's SHA-256 (of its float32 bytes), and
  ``patterns_<site>.sha256`` the file's.
- ``<job>/structure/fs4_groups.csv``: the fs4 group of every (dictionary, property, class), with
  the latents and the summary each was chosen with (dictionary "sae" = the Freeze 1a pick).
  Seeds 1 and 2: ``subspaces/S1a_crossseed.csv`` of the extras jobs (``latents_other``).

LEACE (Belrose et al. 2023, arXiv 2306.03819) from these arrays: with μ = mean, Σ = cov,
C = the properties' cross-covariances [d, m] and W = Σ^{-1/2}, the eraser is
x ↦ x − W⁺ P W (x − μ), P = the orthogonal projection onto the columns of W C. After it, no
linear function of x correlates with the properties (on the data the statistics came from).
``leace_eraser`` builds the matrix W⁺ P W.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.provenance import load_config

ROOT = Path(__file__).resolve().parents[2]


def _job_dir(site: str, config: str | Path | None = None) -> Path:
    cfg = load_config(config or ROOT / "configs/rq3/inputs.yaml")
    return ROOT / cfg["jobs"][site]


def load_patterns(site: str, check: bool = True, config=None) -> dict[str, np.ndarray]:
    """All saved arrays of a site, checked against the manifest hashes if check."""
    d = _job_dir(site, config) / "coverage" / "patterns"
    z = np.load(d / f"patterns_{site}.npz")
    arrays = {k: z[k] for k in z.files}
    if check:
        man = pd.read_csv(d / f"manifest_{site}.csv").set_index("array")
        for k, v in arrays.items():
            got = hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            if got != man.loc[k, "sha256"]:
                raise ValueError(f"{site} {k}: sha256 {got} != manifest")
    return arrays


def pattern_direction(arrays: dict, pop: str, prop: str, level: str = "particle",
                      target: str = "z") -> np.ndarray:
    """Unit pattern direction (covariance of the activation with the property) [d]."""
    c = arrays[f"{pop}__{prop}__{target}__{level}_cross"].astype(np.float64)
    return c / np.linalg.norm(c)


def leace_eraser(arrays: dict, pop: str, props, level: str = "particle", target: str = "z",
                 eps: float = 1e-8):
    """LEACE eraser for one or more scalar properties: returns (P_erase [d, d], mean [d]) with
    erased x = x − (x − mean) @ P_erase.T. Uses Σ = the population's covariance at that level
    and the cross-covariances of the properties."""
    key = "" if level == "particle" else "jetmean_"
    S = arrays[f"{pop}__{key}cov"].astype(np.float64)
    mu = arrays[f"{pop}__{key}mean"].astype(np.float64)
    C = np.stack([arrays[f"{pop}__{p}__{target}__{level}_cross"] for p in
                  ([props] if isinstance(props, str) else props)], axis=1).astype(np.float64)
    return leace_matrix(S, C, eps), mu


def leace_matrix(S: np.ndarray, C: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """LEACE erasure matrix W⁺ P W [d, d] for covariance S [d, d] and cross-covariances
    C [d] or [d, m] (any vectors: e.g. a residualized target's, or Σ^{1/2} h for a random h)."""
    S = np.asarray(S, np.float64)
    C = np.asarray(C, np.float64).reshape(len(S), -1)
    lam, V = np.linalg.eigh(S)
    lam = np.clip(lam, eps * lam.max(), None)
    W, Winv = (V / np.sqrt(lam)) @ V.T, (V * np.sqrt(lam)) @ V.T      # Σ^{-1/2}, Σ^{1/2}
    U, s, _ = np.linalg.svd(W @ C, full_matrices=False)
    U = U[:, s > eps * s.max()]
    return Winv @ (U @ U.T) @ W


def fs4_groups(site: str, config=None) -> pd.DataFrame:
    """The site's fs4 groups (all dictionaries; filter dictionary == 'sae' for the SAE)."""
    return pd.read_csv(_job_dir(site, config) / "structure" / "fs4_groups.csv")


__all__ = ["load_patterns", "pattern_direction", "leace_eraser", "leace_matrix", "fs4_groups"]
