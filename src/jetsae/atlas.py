"""Jet-level association between SAE latents and jet observables (docs/ATLAS.md, part A).

Per-jet summaries of a per-token latent z (over the jet's real tokens, leading 128):
- ``mean``: Σ_i z_i / n_tokens (tokens where the latent is off count as 0);
- ``max``:  max_i z_i;
- ``ptw``:  Σ_i (p_T,i / Σ_j p_T,j) z_i, the p_T-weighted mean.

Associations are Spearman correlations (Pearson on ranks), computed pooled and within each
class. Statistical machinery, all over jets (the independent units):
- ``perm_null_max``: best-of-N permutation null, the max |ρ| over N candidate columns when
  the observable is shuffled across jets;
- ``boot_corr``: Poisson bootstrap over jets (each jet gets a Poisson(1) weight), weighted
  Pearson on ranks computed once on the full sample (differs from re-ranking by O(1/n));
- ``stratified_spearman``: Spearman within cells of nuisance bins, averaged with weights
  n_cell (the matched-nuisance re-test);
- ``random_topk_sae``: a random dictionary with the same size, k, b_dec and scale as an SAE.

Shapes: summaries [n_jets, n_latents] float32; ranks [n, m] float64 standardized per column
(mean 0, unit norm), so a correlation is a dot product.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata

from jetsae.analysis_data import INACTIVE, CodeSet
from jetsae.sae import TopKSAE

SUMMARIES = ("mean", "max", "ptw")


def jet_summaries(codes: CodeSet, pt: np.ndarray, rows: slice | None = None
                  ) -> dict[str, np.ndarray]:
    """Per-jet mean, max and p_T-weighted mean of every latent: {name: [n_jets, n_latents]}.

    pt: [n_tokens] token p_T in the codes' row order. rows: optional slice of jets."""
    off = codes.offsets
    j0, j1 = (0, codes.n_jets) if rows is None else (rows.start, rows.stop)
    t0, t1 = int(off[j0]), int(off[j1])
    idx = np.asarray(codes.idx[t0:t1]).astype(np.int64)
    val = np.asarray(codes.val[t0:t1]).astype(np.float32)
    counts = np.diff(off[j0:j1 + 1])
    tok_jet = np.repeat(np.arange(j1 - j0), counts)
    pt = np.asarray(pt[t0:t1], np.float64)
    w = (pt / np.bincount(tok_jet, weights=pt, minlength=j1 - j0)[tok_jet]).astype(np.float32)
    k = idx.shape[1]
    live = (idx != INACTIVE) & (val > 0)
    jet_k = np.repeat(tok_jet, k).reshape(-1, k)[live]
    lat = idx[live]
    v = val[live]
    wk = np.repeat(w, k).reshape(-1, k)[live]
    n_lat = codes.n_latents
    key = jet_k * n_lat + lat
    shape = (j1 - j0, n_lat)
    out = {}
    out["mean"] = (np.bincount(key, weights=v, minlength=shape[0] * n_lat).reshape(shape)
                   / counts[:, None]).astype(np.float32)
    out["ptw"] = np.bincount(key, weights=v * wk, minlength=shape[0] * n_lat).reshape(
        shape).astype(np.float32)
    mx = np.zeros(shape[0] * n_lat, np.float32)
    np.maximum.at(mx, key, v)
    out["max"] = mx.reshape(shape)
    return out


def std_ranks(X: np.ndarray) -> np.ndarray:
    """Column ranks (average ties), centred and scaled to unit norm: [n, m] float64.
    Constant columns become all-zero (correlation 0 with anything)."""
    X = np.asarray(X)
    R = rankdata(X, axis=0) if X.ndim == 2 else rankdata(X)[:, None]
    R = R - R.mean(axis=0)
    norm = np.linalg.norm(R, axis=0)
    return np.where(norm > 0, R / np.where(norm > 0, norm, 1.0), 0.0)


def spearman(Rx: np.ndarray, ry: np.ndarray) -> np.ndarray:
    """Spearman ρ of every column of Rx with ry (both from std_ranks). Returns [m]."""
    return Rx.T @ ry.reshape(-1)


def perm_null_max(Rx: np.ndarray, ry: np.ndarray, n_perm: int, rng: np.random.Generator,
                  batch: int = 64) -> np.ndarray:
    """Best-of-N null: max over the m columns of |ρ| with a shuffled observable, [n_perm]."""
    ry = ry.reshape(-1)
    out = np.empty(n_perm)
    for a in range(0, n_perm, batch):
        b = min(a + batch, n_perm)
        P = np.stack([ry[rng.permutation(len(ry))] for _ in range(b - a)], axis=1)
        out[a:b] = np.abs(Rx.T @ P).max(axis=0)
    return out


def boot_corr(Rx: np.ndarray, ry: np.ndarray, n_boot: int, rng: np.random.Generator,
              batch: int = 50) -> np.ndarray:
    """Poisson-bootstrap replicates of the Pearson correlation of each column of Rx with ry
    (jets weighted by Poisson(1) counts). Returns [n_boot, m]."""
    ry = ry.reshape(-1)
    n, m = Rx.shape
    out = np.empty((n_boot, m))
    Rxy, Rxx, ryy = Rx * ry[:, None], Rx * Rx, ry * ry
    for a in range(0, n_boot, batch):
        b = min(a + batch, n_boot)
        W = rng.poisson(1.0, size=(n, b - a)).astype(np.float64)
        sw = W.sum(0)
        sx, sy = Rx.T @ W, ry @ W
        sxy, sxx, syy = Rxy.T @ W, Rxx.T @ W, ryy @ W
        cov = sw * sxy - sx * sy
        var = (sw * sxx - sx**2) * (sw * syy - sy**2)
        out[a:b] = (cov / np.sqrt(np.where(var > 0, var, np.nan))).T
    return out


def quantile_bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin index 0..n_bins-1 by quantiles of x (ties stay together; may give fewer bins)."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.searchsorted(edges, x, side="right")


def strata(nuisances: dict[str, np.ndarray], n_bins: dict[str, int]) -> np.ndarray:
    """Cell id per jet from quantile bins of each nuisance: [n] int64."""
    cell = np.zeros(len(next(iter(nuisances.values()))), np.int64)
    for name, x in nuisances.items():
        cell = cell * (n_bins[name] + 1) + quantile_bins(x, n_bins[name])
    return np.unique(cell, return_inverse=True)[1]


def stratified_spearman(X: np.ndarray, y: np.ndarray, cells: np.ndarray, min_cell: int = 50
                        ) -> tuple[np.ndarray, dict]:
    """Weighted mean over cells (weight n_cell) of the within-cell Spearman ρ of each column
    of X with y. Cells with fewer than min_cell jets are skipped. Returns (ρ [m], info)."""
    num = np.zeros(X.shape[1] if X.ndim == 2 else 1)
    tot, used = 0, 0
    for c in np.unique(cells):
        sel = cells == c
        n = int(sel.sum())
        if n < min_cell:
            continue
        num += n * spearman(std_ranks(X[sel]), std_ranks(y[sel]))
        tot += n
        used += 1
    return num / max(tot, 1), {"n_cells_used": used, "n_jets_used": tot,
                               "n_cells": int(len(np.unique(cells)))}


def random_topk_sae(sae: TopKSAE, seed: int) -> TopKSAE:
    """A random dictionary with the SAE's size, k, b_dec and scale: unit-norm Gaussian
    directions as decoder columns, the same directions as encoder rows, b_enc = 0. Encoding
    is TopK(ReLU(W (x·s − b_dec))), so it has the same sparsity and input centring but
    learned nothing."""
    g = torch.Generator().manual_seed(int(seed))
    W = torch.randn(sae.n_latents, sae.d, generator=g)
    W = W / W.norm(dim=1, keepdim=True)
    rnd = TopKSAE(sae.d, sae.n_latents, sae.k, float(sae.scale), sae.b_dec.detach().clone())
    with torch.no_grad():
        rnd.W_enc.copy_(W)
        rnd.W_dec.copy_(W.T)
        rnd.b_enc.zero_()
    return rnd.eval()


@torch.no_grad()
def encode_codes(sae: TopKSAE, X: np.ndarray, batch: int = 262144
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Top-k codes of raw activations X [n, d]: (idx uint16 [n, k], val float16 [n, k]),
    by value descending, INACTIVE where fewer than k latents are positive (export format)."""
    n = len(X)
    idx = np.empty((n, sae.k), np.uint16)
    val = np.empty((n, sae.k), np.float16)
    for a in range(0, n, batch):
        z = sae.encode(torch.from_numpy(np.asarray(X[a:a + batch], np.float32)))
        top = torch.topk(z, sae.k, dim=-1)
        i = top.indices.numpy().astype(np.uint16)
        v = top.values.numpy()
        i[v <= 0] = INACTIVE
        idx[a:a + batch], val[a:a + batch] = i, np.maximum(v, 0).astype(np.float16)
    return idx, val


def token_freq(codes: CodeSet) -> np.ndarray:
    """Fraction of tokens on which each latent is active, [n_latents]."""
    idx = np.asarray(codes.idx).reshape(-1)
    return np.bincount(idx[idx != INACTIVE].astype(np.int64),
                       minlength=codes.n_latents) / codes.n_tokens


__all__ = ["SUMMARIES", "jet_summaries", "std_ranks", "spearman", "perm_null_max",
           "within_cell_ranks", "cell_unit_ranks", "eta_scores", "tuning_curve", "rate_pool",
           "boot_corr", "quantile_bins", "strata", "stratified_spearman", "random_topk_sae",
           "encode_codes", "token_freq", "dense_codes", "best_of_random"]


# ── additions (DECISIONS.md, Nov 26 "atlas decisions (Theo)") ─────────────────────────


def within_cell_ranks(X: np.ndarray, cells: np.ndarray, min_cell: int = 50,
                      dtype=np.float32) -> np.ndarray:
    """Column ranks standardized inside each cell and scaled by the weight n_c / N_used,
    so that ``within_cell_ranks(X).T @ within_cell_ranks(y, weight=False)`` is the
    cell-size-weighted mean of within-cell Spearman ρ (``stratified_spearman``). Rows of cells
    smaller than min_cell are 0. Returns [n, m]."""
    X = np.asarray(X)
    X2 = X if X.ndim == 2 else X[:, None]
    out = np.zeros(X2.shape, dtype)
    sizes = np.bincount(cells)
    used = np.flatnonzero(sizes >= min_cell)
    n_used = sizes[used].sum()
    for c in used:
        sel = cells == c
        out[sel] = std_ranks(X2[sel]) * (sizes[c] / n_used)
    return out


def cell_unit_ranks(y: np.ndarray, cells: np.ndarray, min_cell: int = 50) -> np.ndarray:
    """Ranks of y standardized (mean 0, unit norm) inside each cell; small cells 0. [n]."""
    out = np.zeros(len(y))
    sizes = np.bincount(cells)
    for c in np.flatnonzero(sizes >= min_cell):
        sel = cells == c
        out[sel] = std_ranks(y[sel])[:, 0]
    return out


def eta_scores(X: np.ndarray, y: np.ndarray, n_bins: int = 10, cells: np.ndarray | None = None,
               min_cell: int = 50, groups: np.ndarray | None = None) -> np.ndarray:
    """Correlation ratio η of each column of X on y binned into n_bins equal-count bins:
    η² = Σ_b n_b (x̄_b − x̄)² / Σ (x − x̄)² (the share of x's variance explained by the bin of
    y; 0 = flat response, 1 = x is a function of the bin). It catches bump-shaped responses
    that a rank correlation misses. With ``cells``, y is binned inside each cell and η is the
    cell-size-weighted mean of the within-cell η (cells < min_cell skipped). ``groups``
    (ints in [0, n_bins)) replaces the equal-count bins of y, e.g. the two values of a 0/1
    indicator, whose ties equal-count bins would split arbitrarily. Returns [m]."""
    from scipy import sparse

    X = np.asarray(X, np.float64)
    X = X if X.ndim == 2 else X[:, None]
    cells = np.zeros(len(y), np.int64) if cells is None else np.asarray(cells)
    sizes = np.bincount(cells)
    used = np.flatnonzero(sizes >= min_cell)
    keep = np.isin(cells, used)
    Xk, yk, ck = X[keep], y[keep], cells[keep]
    if groups is not None:
        b = np.asarray(groups, np.int64)[keep]
        if b.min() < 0 or b.max() >= n_bins:
            raise ValueError("groups must lie in [0, n_bins)")
    else:
        b = np.empty(len(yk), np.int64)
    for c in used if groups is None else ():
        sel = ck == c
        b[sel] = np.minimum((rankdata(yk[sel], method="ordinal") - 1) * n_bins // sel.sum(),
                            n_bins - 1)
    grp = np.unique(ck * n_bins + b, return_inverse=True)[1]
    cell_of_grp = np.zeros(grp.max() + 1, np.int64)
    cell_of_grp[grp] = ck
    ucell, cidx = np.unique(ck, return_inverse=True)
    G = sparse.csr_matrix((np.ones(len(grp)), (grp, np.arange(len(grp)))))
    C = sparse.csr_matrix((np.ones(len(cidx)), (cidx, np.arange(len(cidx)))))
    ng, nc = np.asarray(G.sum(1)).ravel(), np.asarray(C.sum(1)).ravel()
    sg, sc = G @ Xk, C @ Xk                                   # sums per group / per cell
    ss_tot = (C @ (Xk * Xk)) - sc**2 / nc[:, None]
    gc = np.searchsorted(ucell, cell_of_grp)
    ss_bet = sparse.csr_matrix((np.ones(len(gc)), (gc, np.arange(len(gc))))) @ (
        sg**2 / ng[:, None]) - sc**2 / nc[:, None]
    eta = np.sqrt(np.clip(ss_bet / np.where(ss_tot > 0, ss_tot, np.inf), 0, 1))
    return (nc[:, None] * eta).sum(0) / nc.sum()


def tuning_curve(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Mean of x in n_bins equal-count bins of y (ascending y): [n_bins]."""
    b = np.minimum((rankdata(y, method="ordinal") - 1) * n_bins // len(y), n_bins - 1)
    return np.bincount(b, weights=x, minlength=n_bins) / np.bincount(b, minlength=n_bins)


def rate_pool(freq: float, rfreq: dict, n: int = 50) -> list[tuple[int, int]]:
    """The n random latents (pooled over random dictionaries) with firing rate nearest to
    ``freq`` on a log scale: [(seed, latent)]."""
    cand = [(s, j, abs(np.log10(f) - np.log10(freq)))
            for s, rf in rfreq.items() for j, f in enumerate(rf) if f > 0]
    cand.sort(key=lambda t: t[2])
    return [(s, j) for s, j, _ in cand[:n]]


# ── positive control, dictionary level (DECISIONS.md, Nov 26, "positive control reframed") ──


def dense_codes(idx: np.ndarray, val: np.ndarray, n_latents: int) -> np.ndarray:
    """All latent activations [n_rows, n_latents] float32 (0 where off) from codes."""
    out = np.zeros((len(idx), n_latents), np.float32)
    live = idx != INACTIVE
    out[np.nonzero(live)[0], idx[live].astype(np.int64)] = val[live]
    return out


def best_of_random(rnd_sc: np.ndarray, pools: list[list[int]], n_draws: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Best of an equal number of rate-matched random latents, per draw. rnd_sc
    [n_rnd, n_props] are the scores of the pool union; pools[i] lists the rows of rnd_sc in
    qualifying latent i's pool. Each draw takes one random latent per qualifying latent
    (distinct within the draw when the pool allows) and keeps the best per property.
    Returns [n_draws, n_props], to compare with the best SAE score per property."""
    out = np.empty((n_draws, rnd_sc.shape[1]))
    for d in range(n_draws):
        used, pick = set(), []
        for pc in pools:
            free = [m for m in pc if m not in used] or pc
            m = free[int(rng.integers(len(free)))]
            used.add(m)
            pick.append(m)
        out[d] = rnd_sc[pick].max(axis=0)
    return out
