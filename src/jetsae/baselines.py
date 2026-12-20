"""Helpers for the discovery baselines, floors and mass control (DECISIONS.md, Nov 26 "framing
and Freeze 2/3 direction", items C2, C4, C5).

- ``basis_summaries``: per-jet summaries of signed per-token coordinates (projections onto a
  basis such as the principal components, or the raw activation coordinates), so that they can
  enter the same k-sparse selection as SAE latent summaries. Signed coordinates get ``min`` in
  addition to the SAE's ``mean``, ``max`` and ``ptw``: a latent is ≥ 0, a coordinate is not,
  and its negative side is as informative as its positive side.
- ``binned_spearman`` / ``partial_spearman``: association of many columns with y while holding
  one control variable (jet mass) fixed, by equal-count bins or by linear partial correlation
  of ranks.
- ``jet_axis``: the jet's η and φ from the export's token table (η − Δη, φ − Δφ).

Shapes: activations [n_tokens, d]; offsets [n_jets + 1]; summaries [n_jets, m] float32.
"""

from __future__ import annotations

import numpy as np

from jetsae.atlas import std_ranks


def basis_summaries(acts: np.ndarray, offsets: np.ndarray, pt: np.ndarray,
                    basis: np.ndarray | None = None, center: np.ndarray | None = None,
                    summaries=("mean", "max", "min", "ptw"), chunk: int = 5000
                    ) -> dict[str, np.ndarray]:
    """Per-jet summaries of per-token coordinates c = (x − center) @ basis (basis [d, m];
    None = the raw coordinates, m = d). Returns {summary: [n_jets, m] float32}; ``ptw`` is the
    p_T-weighted mean (weights p_T,i / Σ p_T)."""
    n_jets = len(offsets) - 1
    m = acts.shape[1] if basis is None else basis.shape[1]
    out = {s: np.empty((n_jets, m), np.float32) for s in summaries}
    for a in range(0, n_jets, chunk):
        b = min(a + chunk, n_jets)
        t0, t1 = int(offsets[a]), int(offsets[b])
        x = np.asarray(acts[t0:t1], np.float32)
        if center is not None:
            x = x - center.astype(np.float32)
        c = x if basis is None else x @ basis.astype(np.float32)
        starts = offsets[a:b] - offsets[a]
        cnt = np.diff(offsets[a:b + 1])
        if "mean" in out:
            out["mean"][a:b] = np.add.reduceat(c, starts, axis=0) / cnt[:, None]
        if "max" in out:
            out["max"][a:b] = np.maximum.reduceat(c, starts, axis=0)
        if "min" in out:
            out["min"][a:b] = np.minimum.reduceat(c, starts, axis=0)
        if "ptw" in out:
            p = np.asarray(pt[t0:t1], np.float64)
            w = p / np.repeat(np.add.reduceat(p, starts), cnt)
            out["ptw"][a:b] = np.add.reduceat(c * w[:, None].astype(np.float32), starts, axis=0)
    return out


def top_pcs(X: np.ndarray, n: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal components of rows X [n_rows, d]: (mean [d], components [d, n] as columns,
    variance share of each [n]), largest first."""
    X = np.asarray(X, np.float64)
    mu = X.mean(0)
    C = np.cov(X - mu, rowvar=False)
    lam, V = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    n = len(lam) if n is None else n
    return mu, V[:, :n], lam[:n] / lam.sum()


def binned_spearman(X: np.ndarray, y: np.ndarray, control: np.ndarray, n_bins: int = 20,
                    min_bin: int = 50) -> np.ndarray:
    """Weighted mean (weights n_bin) of the within-bin Spearman ρ of each column of X with y,
    bins = n_bins equal-count bins of ``control``. Returns [m] signed."""
    X = X if X.ndim == 2 else X[:, None]
    order = np.argsort(control, kind="stable")
    bins = np.empty(len(y), np.int64)
    bins[order] = np.minimum(np.arange(len(y)) * n_bins // len(y), n_bins - 1)
    num, tot = np.zeros(X.shape[1]), 0
    for b in range(n_bins):
        sel = bins == b
        n = int(sel.sum())
        if n < min_bin:
            continue
        num += n * (std_ranks(X[sel]).T @ std_ranks(y[sel])[:, 0])
        tot += n
    return num / max(tot, 1)


def partial_spearman(X: np.ndarray, y: np.ndarray, control: np.ndarray) -> np.ndarray:
    """Partial Spearman ρ of each column of X with y given ``control`` (linear in ranks):
    (r_xy − r_xc r_yc) / √((1 − r_xc²)(1 − r_yc²)). Returns [m] signed."""
    X = X if X.ndim == 2 else X[:, None]
    Rx, ry, rc = std_ranks(X), std_ranks(y)[:, 0], std_ranks(control)[:, 0]
    rxy, rxc, ryc = Rx.T @ ry, Rx.T @ rc, float(ry @ rc)
    den = np.sqrt(np.clip((1 - rxc**2) * (1 - ryc**2), 1e-12, None))
    return (rxy - rxc * ryc) / den


def jet_axis(tokens, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(jet η, jet φ in (−π, π]) per jet from the first token of each jet: η − Δη, φ − Δφ."""
    first = offsets[:-1]
    eta = tokens["eta"].to_numpy()[first] - tokens["deta"].to_numpy()[first]
    phi = tokens["phi"].to_numpy()[first] - tokens["dphi"].to_numpy()[first]
    phi = np.angle(np.exp(1j * phi))
    return eta.astype(np.float64), phi.astype(np.float64)


__all__ = ["basis_summaries", "top_pcs", "binned_spearman", "partial_spearman", "jet_axis"]
