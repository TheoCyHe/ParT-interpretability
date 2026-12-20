"""Groups of latents and the subspaces they span (DECISIONS.md, Nov 26 "framing and Freeze 2/3
direction", item C1).

- Co-activation (Bhalla et al., arXiv 2604.28119): latents are grouped by how often they fire on
  the same particle, measured by normalized pointwise mutual information of their on/off codes,
  NPMI_ij = log(p_ij / (p_i p_j)) / (−log p_ij) (1 = always together, 0 = independent,
  −1 = never together). Not by decoder cosine or activation correlation, which that paper
  reports fail. Candidate groups are the clusters (2..max_size latents) of an average-linkage
  dendrogram on 1 − max(NPMI, 0).
- A group is scored by its decoder span: an orthonormal basis of its members' decoder
  directions; a probe reads the quantity from the projections of the activation onto it.
- Subspace comparison: mean squared cosine of the principal angles between two spans
  (1 = same span, r/d for random spans), and the share of the activation variance inside one
  span that survives projection onto the other.

Shapes: decoder W [d, n_latents] (columns = latents); jet features M [n_jets, d]; bases [d, r].
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

INACTIVE = 65535


def cooccurrence(idx: np.ndarray, n_latents: int) -> tuple[np.ndarray, np.ndarray, int]:
    """On/off co-occurrence over rows (particles) of a code table idx [n, k]:
    (counts [L], co [L, L] = rows where both fire, n_rows)."""
    idx = np.asarray(idx)
    live = idx != INACTIVE
    rows = np.nonzero(live)[0]
    B = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, idx[live].astype(np.int64))),
                          shape=(len(idx), n_latents))
    B.data[:] = 1.0                                  # a latent appears at most once per row
    co = np.asarray((B.T @ B).todense(), np.float64)
    return np.diag(co).copy(), co, len(idx)


def npmi(counts: np.ndarray, co: np.ndarray, n: int) -> np.ndarray:
    """Normalized PMI of every latent pair [L, L]; −1 where a pair never fires together,
    NaN for dead latents; diagonal 1."""
    p = counts / n
    pij = co / n
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.log(pij / np.outer(p, p)) / -np.log(pij)
    val = np.where(pij > 0, val, -1.0)
    dead = p == 0
    val[dead, :] = np.nan
    val[:, dead] = np.nan
    np.fill_diagonal(val, 1.0)
    return val


def dendrogram_groups(aff: np.ndarray, alive: np.ndarray, min_size: int = 2,
                      max_size: int = 16) -> list[np.ndarray]:
    """Clusters of an average-linkage dendrogram on distance 1 − max(aff, 0) over the alive
    latents, keeping every cluster with min_size..max_size members (latent ids, sorted)."""
    ids = np.flatnonzero(alive)
    D = 1.0 - np.clip(np.nan_to_num(aff[np.ix_(ids, ids)], nan=0.0), 0.0, 1.0)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    members: list[list[int]] = [[int(i)] for i in ids]
    out = []
    for a, b, _, _ in Z:
        m = members[int(a)] + members[int(b)]
        members.append(m)
        if min_size <= len(m) <= max_size:
            out.append(np.array(sorted(m)))
    return out


def orth_basis(W: np.ndarray, cols, tol: float = 1e-6) -> np.ndarray:
    """Orthonormal basis [d, r'] of the span of W[:, cols] (r' ≤ len(cols); near-dependent
    directions dropped)."""
    A = np.asarray(W[:, list(cols)], np.float64)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > tol * max(s[0], 1e-300)]


def _ols(P: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    Pm, ym = P.mean(0), y.mean()
    coef, *_ = np.linalg.lstsq(P - Pm, y - ym, rcond=None)
    return coef, float(ym - Pm @ coef)


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def span_fit(M_tr, y_tr, M_te, y_te, B: np.ndarray) -> tuple[float, float]:
    """(train R², test R²) of least squares on the projections of jet features onto span B."""
    P_tr, P_te = M_tr @ B, M_te @ B
    coef, b0 = _ols(P_tr, y_tr)
    return r2(y_tr, P_tr @ coef + b0), r2(y_te, P_te @ coef + b0)


def span_train_r2(Mc_tr: np.ndarray, yc_tr: np.ndarray, B: np.ndarray) -> float:
    """Train R² only (Mc_tr, yc_tr centred), for ranking many candidate spans quickly."""
    P = Mc_tr @ B
    coef, *_ = np.linalg.lstsq(P, yc_tr, rcond=None)
    res = yc_tr - P @ coef
    return float(1 - res @ res / (yc_tr @ yc_tr))


def overlap(U: np.ndarray, V: np.ndarray) -> float:
    """Mean squared cosine of the principal angles between spans U [d, r] and V [d, s]
    (orthonormal columns): ‖UᵀV‖²_F / min(r, s). 1 = one span contains the other."""
    if U.shape[1] == 0 or V.shape[1] == 0:
        return np.nan
    return float(((U.T @ V) ** 2).sum() / min(U.shape[1], V.shape[1]))


def variance_kept(U: np.ndarray, V: np.ndarray, C: np.ndarray) -> float:
    """Share of the activation variance inside span U that survives projecting onto span V:
    tr(Vᵀ P_U C P_U V) / tr(Uᵀ C U), with P_U = U Uᵀ and C the activation covariance."""
    A = U @ (U.T @ V)                                # P_U V
    den = float(np.trace(U.T @ C @ U))
    return float(np.trace(A.T @ C @ A)) / den if den > 0 else np.nan


def rate_neighbours(freq: np.ndarray, n_near: int = 20) -> dict[int, np.ndarray]:
    """For every alive latent, its n_near alive latents nearest in log firing rate (itself
    excluded)."""
    alive = np.flatnonzero(freq > 0)
    lf = np.log10(freq[alive])
    out = {}
    order = np.argsort(lf)
    pos = np.empty(len(alive), np.int64)
    pos[order] = np.arange(len(alive))
    for i, j in enumerate(alive):
        p = pos[i]
        lo, hi = max(0, p - n_near), min(len(alive), p + n_near + 1)
        cand = order[lo:hi]
        cand = cand[cand != i]
        near = cand[np.argsort(np.abs(lf[cand] - lf[i]))[:n_near]]
        out[int(j)] = alive[near]
    return out


def rate_matched(group, neigh: dict, rng: np.random.Generator) -> np.ndarray:
    """A random group of the same size: each member replaced by one of its rate neighbours,
    distinct within the group when possible."""
    used, out = set(), []
    for j in group:
        cand = [c for c in neigh[int(j)] if c not in used] or list(neigh[int(j)])
        c = int(cand[int(rng.integers(len(cand)))])
        used.add(c)
        out.append(c)
    return np.array(out)


def stratified_auc(score: np.ndarray, label: np.ndarray, cells: np.ndarray) -> float:
    """AUROC computed inside each cell and pooled (Σ_c U_c / Σ_c n⁺_c n⁻_c): the chance that a
    labelled particle outscores an unlabelled one of the same cell. Ties count one half."""
    from scipy.stats import rankdata

    num = den = 0.0
    for c in np.unique(cells):
        sel = cells == c
        lab = label[sel].astype(bool)
        npos, nneg = int(lab.sum()), int((~lab).sum())
        if npos == 0 or nneg == 0:
            continue
        r = rankdata(score[sel])
        num += r[lab].sum() - npos * (npos + 1) / 2
        den += npos * nneg
    return num / den if den else np.nan


__all__ = ["cooccurrence", "npmi", "dendrogram_groups", "orth_basis", "span_fit",
           "span_train_r2", "overlap", "variance_kept", "rate_neighbours", "rate_matched",
           "stratified_auc", "r2"]
