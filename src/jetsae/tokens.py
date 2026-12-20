"""Token-level nuisance variables: the single definition every analysis uses.

p_T rank and ΔR to the jet axis are nuisances (things a latent may track for trivial
reasons), not physics targets (docs/DECISIONS.md, Nov 24, start of the SAE stretch).

- ``pt_rank``: position of the particle in its jet when particles are sorted by
  transverse momentum, descending, with ties kept in raw order (a stable sort). 0 = leading
  particle. This is exactly the token order the model sees (``jetsae.data``), so a cached
  token's position within its jet is its p_T rank.
- ``dr_axis``: sqrt(Δη² + Δφ²) with the dataset's ``part_deta`` and ``part_dphi``
  (pseudorapidity and azimuth relative to the jet axis stored in TopLandscape), Δφ wrapped
  to [-π, π). Same as the model's ``part_deltaR`` input before standardization.
"""

from __future__ import annotations

import numpy as np


def dr_axis(deta: np.ndarray, dphi: np.ndarray) -> np.ndarray:
    """ΔR to the jet axis, same shape as the inputs (float32)."""
    dphi = (np.asarray(dphi, np.float64) + np.pi) % (2 * np.pi) - np.pi
    return np.hypot(np.asarray(deta, np.float64), dphi).astype(np.float32)


def pt_rank(pt: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """p_T rank of each token. pt: [n_tokens] in any order within jets; offsets: [n_jets+1]
    (tokens of jet i are pt[offsets[i]:offsets[i+1]]). Returns int16 [n_tokens]."""
    pt = np.asarray(pt)
    rank = np.empty(len(pt), np.int16)
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        order = np.argsort(-pt[a:b], kind="stable")
        r = np.empty(b - a, np.int16)
        r[order] = np.arange(b - a, dtype=np.int16)
        rank[a:b] = r
    return rank
