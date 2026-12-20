"""C1: where the "exception" latents fire, and how particle-specific / on-off they are.

Task C1 of the bottom-up program (docs/planning/guide-josh.md, section 2). Everything here is
label-free per-latent bookkeeping on the shared sparse codes; the caller picks the class and the
jets. Shapes: ``T`` tokens, ``J`` jets, ``L`` latents of interest.

Definitions (fixed before looking at any C1 numbers; Dec 6, 2026):
  - *firing*: a latent is on for a token when it is among the token's k active latents with a
    positive value.
  - *top-1 share* of a jet: the latent's largest single-particle activation in the jet divided by
    its summed activation over the jet's particles (jets where it fires at least once). 1 means
    the latent is on for exactly one particle of the jet.
  - *rank-0 share*: the share of the latent's total activation (summed over the class's jets)
    that sits on the leading particle (p_T rank 0).
  - *per-jet summaries*: mean, max and p_T-weighted mean (as the atlas), plus ``lead`` (the
    activation on the rank-0 particle), ``count`` (number of particles it is on for) and
    ``frac_on`` (count / multiplicity). ``count`` and ``frac_on`` keep only on/off information.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from jetsae.analysis_data import INACTIVE

SUMMARIES = ("mean", "max", "ptw", "lead", "count", "frac_on")


def latent_entries(idx: np.ndarray, val: np.ndarray, latents: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(token, column, value) of every firing of the latents of interest.

    idx, val: [T, k] codes. latents: [L] latent ids. column indexes ``latents``."""
    latents = np.asarray(latents, np.int64)
    lut = np.full(int(max(latents.max(), INACTIVE)) + 1, -1, np.int64)
    lut[latents] = np.arange(len(latents))
    col = lut[np.asarray(idx, np.int64)]
    v = np.asarray(val, np.float32)
    keep = (col >= 0) & (v > 0)
    tok, slot = np.nonzero(keep)
    return tok.astype(np.int64), col[tok, slot], v[tok, slot]


def jet_tables(tok: np.ndarray, col: np.ndarray, v: np.ndarray, token_jet: np.ndarray,
               rank: np.ndarray, pt_w: np.ndarray, n_jets: int, n_lat: int,
               mult: np.ndarray) -> dict[str, np.ndarray]:
    """Per-jet summaries of the latents of interest: {name: [J, L] float64}.

    token_jet, rank, pt_w: [T] jet index, p_T rank and p_T share of every token. mult: [J]
    particles per jet. Also returns ``sum`` (summed activation) for the top-1 share."""
    j = token_jet[tok]
    key = j * n_lat + col
    size = n_jets * n_lat

    def acc(w):
        return np.bincount(key, weights=w, minlength=size).reshape(n_jets, n_lat)

    out = {"sum": acc(v), "ptw": acc(v * pt_w[tok]), "count": acc(np.ones_like(v))}
    out["mean"] = out["sum"] / mult[:, None]
    out["frac_on"] = out["count"] / mult[:, None]
    mx = np.zeros(size)
    np.maximum.at(mx, key, v)
    out["max"] = mx.reshape(n_jets, n_lat)
    r0 = rank[tok] == 0
    out["lead"] = np.bincount(key[r0], weights=v[r0], minlength=size).reshape(n_jets, n_lat)
    return out


def top1_share(jt: dict[str, np.ndarray]) -> np.ndarray:
    """Per-jet top-1 share [J, L]; NaN where the latent never fires in the jet."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(jt["sum"] > 0, jt["max"] / jt["sum"], np.nan)


def binned_share(tok: np.ndarray, col: np.ndarray, v: np.ndarray, x: np.ndarray,
                 edges: list[float], n_lat: int) -> np.ndarray:
    """Share of each latent's total activation falling in bins of a token quantity x:
    [L, n_bins]; bins are [edges[i], edges[i+1]) with the last open-ended."""
    b = np.searchsorted(np.asarray(edges, float), x[tok], side="right") - 1
    nb = len(edges)
    h = np.bincount(col * nb + b, weights=v, minlength=n_lat * nb).reshape(n_lat, nb)
    tot = h.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return h / tot


def spearman_cols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman correlation of every column of X [n, m] with y [n]: [m]. Constant columns give
    0."""
    ry = rankdata(y)
    ry = (ry - ry.mean()) / (np.linalg.norm(ry - ry.mean()) or 1.0)
    R = rankdata(X, axis=0)
    R = R - R.mean(0)
    nrm = np.linalg.norm(R, axis=0)
    nrm[nrm == 0] = np.inf
    return (R / nrm).T @ ry


def partial_spearman_cols(X: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Spearman correlation of X's columns with y after removing a linear dependence of both
    ranks on z's rank (partial rank correlation given z): [m]."""
    def resid(r, rz):
        rz = rz - rz.mean()
        r = r - r.mean(0)
        return r - np.outer(rz, rz @ r / (rz @ rz))

    rz = rankdata(z)
    R = resid(rankdata(X, axis=0), rz)
    ry = resid(rankdata(y)[:, None], rz)[:, 0]
    nrm = np.linalg.norm(R, axis=0)
    nrm[nrm == 0] = np.inf
    return (R / nrm).T @ (ry / (np.linalg.norm(ry) or 1.0))


def rate_pool(freq: np.ndarray, target: int, exclude: set[int], n: int = 50) -> np.ndarray:
    """The n latents (same SAE) with firing rate nearest the target's on a log scale, excluding
    dead latents and ``exclude``: [n] latent ids."""
    ok = np.flatnonzero(freq > 0)
    ok = np.array([j for j in ok if j not in exclude and j != target])
    d = np.abs(np.log10(freq[ok]) - np.log10(freq[target]))
    return ok[np.argsort(d, kind="stable")[:n]]


def percentile_in_pool(x: float, pool: np.ndarray) -> float:
    """Share of the pool strictly below x, plus half the ties, in percent (NaNs dropped)."""
    pool = pool[np.isfinite(pool)]
    if len(pool) == 0 or not np.isfinite(x):
        return float("nan")
    return float(100 * ((pool < x).mean() + 0.5 * (pool == x).mean()))


__all__ = ["SUMMARIES", "latent_entries", "jet_tables", "top1_share", "binned_share",
           "spearman_cols", "partial_spearman_cols", "rate_pool", "percentile_in_pool"]
