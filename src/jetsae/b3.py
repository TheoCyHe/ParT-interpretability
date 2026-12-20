"""B3: energy-flow search on what the 18 observables miss (docs/planning/guide-josh.md, task B3,
"Update, Dec 7"). Helpers for ``scripts/b3_efp.py``.

Words: the *score* is ParT's logit; the *surrogate* is a gradient-boosting model from jet
features (the 18 observables, plus any EFPs added) to the score, as in B1. A pair of jets is
*misordered* when ParT and the surrogate put it in opposite orders. An *EFP* (energy-flow
polynomial; Komiske, Metodiev & Thaler 2018) is a sum over particles that one multigraph
defines: each vertex is a particle weighted by its momentum share z_i = p_T,i^κ / Σ p_T^κ,
each edge between i and j multiplies by θ_ij^β, with θ_ij the (rapidity, azimuth) distance.
Only κ = 1, β > 0 EFPs are infrared and collinear (IRC) safe.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# ── EFP sets ───────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class EFPSpec:
    """One EFP family: all graphs up to ``dmax`` edges (``connected_only``: prime graphs only)
    with angular exponent ``beta`` and energy exponent ``kappa`` (hadronic measure, normed)."""
    name: str
    dmax: int
    beta: float
    kappa: float
    connected_only: bool

    @property
    def irc_safe(self) -> bool:
        return self.kappa == 1 and self.beta > 0


def spec_from_cfg(d: dict) -> EFPSpec:
    return EFPSpec(name=str(d["name"]), dmax=int(d["dmax"]), beta=float(d["beta"]),
                   kappa=float(d.get("kappa", 1)),
                   connected_only=bool(d.get("connected_only", False)))


def efp_set(spec: EFPSpec):
    """The energyflow EFPSet of a spec (inputs: particles as [E, px, py, pz] in GeV)."""
    import energyflow as ef
    sel = [("d<=", spec.dmax)] + ([("p==", 1)] if spec.connected_only else [])
    return ef.EFPSet(*sel, measure="hadr", beta=spec.beta, kappa=spec.kappa, normed=True,
                     coords="epxpypz", check_input=False)


def graph_text(edges) -> str:
    """Edges as '0-1 0-2 1-2' ('' for the empty graph)."""
    return " ".join(f"{a}-{b}" for a, b in edges)


def efp_catalogue(spec: EFPSpec) -> pd.DataFrame:
    """One row per EFP of the spec: column name, graph (n vertices, d edges, edges), whether
    it is connected, and IRC safety. The empty graph (a constant 1) is dropped."""
    s = efp_set(spec)
    cols = list(s.cols)
    rows = []
    for j, (sp, g) in enumerate(zip(s.specs, s.graphs(), strict=True)):
        r = dict(zip(cols, (int(x) for x in sp), strict=True))
        if r["d"] == 0:
            continue
        rows.append({"efp": f"{spec.name}_{j:03d}", "family": spec.name, "index": j,
                     "n_vertices": r["n"], "n_edges": r["d"], "max_valency": r["v"],
                     "chromatic": r["c"], "n_components": r["p"],
                     "connected": r["p"] == 1, "edges": graph_text(g),
                     "beta": spec.beta, "kappa": spec.kappa, "irc_safe": spec.irc_safe})
    return pd.DataFrame(rows)


def particles_epxpypz(vectors: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    """Per jet, the real particles as float64 [n_i, 4] = (E, px, py, pz). ``vectors`` is
    [n, 128, 4] (px, py, pz, E in GeV), ``mask`` [n, 128] marks real particles: padded slots
    repeat real particles (pad_mode wrap) and must be dropped."""
    out = []
    for v, m in zip(vectors, mask.astype(bool), strict=True):
        p = v[m].astype(np.float64)
        out.append(np.ascontiguousarray(p[:, [3, 0, 1, 2]]))
    return out


def compute_efps(events: list[np.ndarray], spec: EFPSpec, n_jobs: int) -> pd.DataFrame:
    """EFP values [n_jets, n_efp] for one spec, columns named as in ``efp_catalogue``."""
    s = efp_set(spec)
    cat = efp_catalogue(spec)
    X = np.asarray(s.batch_compute(events, n_jobs=n_jobs), dtype=np.float64)
    return pd.DataFrame(X[:, cat["index"].to_numpy()], columns=cat["efp"].tolist())


# ── pairs and orderings ────────────────────────────────────────────────────────────────


def draw_pairs(kind: str, label: np.ndarray, n_pairs: int, rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray]:
    """Row indices (i, j) of ``n_pairs`` random pairs. kind 'topqcd': i top, j QCD (as
    ``jetsae.b1.draw_pairs``). kind 'toptop' / 'qcdqcd': two different jets of one class."""
    if kind == "topqcd":
        return (rng.choice(np.flatnonzero(label == 1), n_pairs),
                rng.choice(np.flatnonzero(label == 0), n_pairs))
    pool = np.flatnonzero(label == (1 if kind == "toptop" else 0))
    i = rng.choice(len(pool), n_pairs)
    j = (i + rng.integers(1, len(pool), n_pairs)) % len(pool)      # j != i
    return pool[i], pool[j]


def agreement(f: np.ndarray, g: np.ndarray, pairs: tuple[np.ndarray, np.ndarray],
              weight: np.ndarray | None = None) -> float:
    """Share of pairs that f and g order the same way; a pair tied in either counts 1/2
    (ADO's convention). Optional per-pair weights (bootstrap)."""
    i, j = pairs
    a = np.sign(f[i] - f[j])
    b = np.sign(g[i] - g[j])
    v = np.where((a == 0) | (b == 0), 0.5, (a == b).astype(np.float64))
    return float(v.mean() if weight is None else (v * weight).sum() / weight.sum())


def misordered(part: np.ndarray, sur: np.ndarray, pairs: tuple[np.ndarray, np.ndarray]
               ) -> tuple[np.ndarray, np.ndarray]:
    """The pairs that ParT and the surrogate order in opposite directions (ties excluded)."""
    i, j = pairs
    a = np.sign(part[i] - part[j])
    b = np.sign(sur[i] - sur[j])
    bad = (a != 0) & (b != 0) & (a != b)
    return i[bad], j[bad]


def candidate_scores(F: np.ndarray, part: np.ndarray, pairs: tuple[np.ndarray, np.ndarray]
                     ) -> tuple[np.ndarray, np.ndarray]:
    """For each column of F [n_jets, n_cand], the share of ``pairs`` it orders like ParT, with
    its sign free: returns (max(a, 1 − a), sign), sign +1 if larger values order like larger
    ParT scores. Ties in a candidate count 1/2."""
    i, j = pairs
    a = np.sign(part[i] - part[j])[:, None]
    c = np.sign(F[i] - F[j])
    agree = np.where(c == 0, 0.5, (c == a).astype(np.float64)).mean(axis=0)
    sign = np.where(agree >= 0.5, 1.0, -1.0)
    return np.maximum(agree, 1 - agree), sign


def poisson_weights(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """[n_boot, n] Poisson(1) bootstrap weights of jets (approximates resampling)."""
    return rng.poisson(1.0, size=(n_boot, n)).astype(np.float64)


def weighted_r2(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        w = np.ones_like(y)
    mu = (w * y).sum() / w.sum()
    den = (w * (y - mu) ** 2).sum()
    return 1.0 - float((w * (y - pred) ** 2).sum() / den) if den > 0 else float("nan")


def log_floor(x: np.ndarray, floor: float = 1e-300) -> np.ndarray:
    """log of a non-negative EFP, floored (EFP values span many orders of magnitude)."""
    return np.log(np.maximum(x, floor))
