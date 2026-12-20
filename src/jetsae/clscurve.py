"""Geometry of the class token's curve (C3).

The class token (Cls0, Cls1; [n_jets, 128]) lies on a thin 1-D curve whose position is ParT's
score. This module gives
- a curve coordinate found from the activations alone (no logit): k-means nodes in the first
  principal components, the longest path through their minimum spanning tree, each jet projected
  onto its nearest path segment (``fit_curve`` / ``project_curve``; ``arc_length`` does both on
  the same jets, as in scripts/c3_curve_link.py);
- the off-curve part: the class token minus a smooth function of the score, E[x | score], fit
  on one set of jets and applied to another (``ScoreCurve``);
- small statistics used by scripts/c3_class_token.py (``rank_partial``, ``binned_auc``).

Used by scripts/c3_curve_link.py and scripts/c3_class_token.py.
"""

from __future__ import annotations

import numpy as np


def _tree_path(P: np.ndarray, n_nodes: int, seed: int) -> np.ndarray:
    """Ordered curve nodes: k-means centres on the longest path of their minimum spanning tree."""
    from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
    from scipy.spatial.distance import cdist
    from sklearn.cluster import MiniBatchKMeans

    C = MiniBatchKMeans(n_nodes, random_state=seed, n_init=3, batch_size=4096).fit(P)
    C = C.cluster_centers_
    D, pred = shortest_path(minimum_spanning_tree(cdist(C, C)), directed=False,
                            return_predecessors=True)
    a = int(np.argmax(D[0]))                       # tree diameter: farthest from any node,
    b = int(np.argmax(D[a]))                       # then farthest from that one
    path = [b]
    while path[-1] != a:
        path.append(int(pred[a, path[-1]]))
    return C[np.array(path[::-1])]


def fit_curve(P: np.ndarray, n_nodes: int, seed: int) -> np.ndarray:
    """Curve nodes [n_path, k] fit on the rows of P (e.g. half A's principal components)."""
    return _tree_path(np.asarray(P, np.float64), n_nodes, seed)


def project_curve(P: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project each row of P onto the polyline ``nodes``. Returns (arc length from the first
    node, Euclidean distance to the polyline), both [n]."""
    P = np.asarray(P, np.float64)
    seg = np.diff(nodes, axis=0)
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(seg, axis=1))]
    best_d = np.full(len(P), np.inf)
    pos = np.zeros(len(P))
    for i in range(len(seg)):
        L2 = float(seg[i] @ seg[i])
        t = np.clip((P - nodes[i]) @ seg[i] / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(P))
        d = ((P - (nodes[i] + t[:, None] * seg[i])) ** 2).sum(1)
        better = d < best_d
        best_d[better] = d[better]
        pos[better] = cum[i] + t[better] * np.sqrt(L2)
    return pos, np.sqrt(best_d)


def arc_length(P: np.ndarray, n_nodes: int, seed: int) -> np.ndarray:
    """Position along the curve, fit and projected on the same rows (no logit used)."""
    return project_curve(P, fit_curve(P, n_nodes, seed))[0]


def arc_path(P: np.ndarray, n_nodes: int, seed: int) -> np.ndarray:
    """The ordered curve nodes, for plotting (same as ``fit_curve``)."""
    return fit_curve(P, n_nodes, seed)


class ScoreCurve:
    """E[x | score] as a cubic spline in the score (knots at score quantiles), least squares
    with a tiny ridge. ``residual(X, s)`` = X − E[x | s] is the off-curve part."""

    def __init__(self, n_knots: int = 40, alpha: float = 1e-6):
        self.n_knots = n_knots
        self.alpha = alpha

    def fit(self, X: np.ndarray, s: np.ndarray) -> ScoreCurve:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import SplineTransformer

        self.spl = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                     extrapolation="linear").fit(np.asarray(s, float)[:, None])
        self.reg = Ridge(alpha=self.alpha).fit(self.spl.transform(np.asarray(s, float)[:, None]),
                                               np.asarray(X, np.float64))
        return self

    def mean(self, s: np.ndarray) -> np.ndarray:
        return self.reg.predict(self.spl.transform(np.asarray(s, float)[:, None]))

    def residual(self, X: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.asarray(X, np.float64) - self.mean(s)


def _ranks(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(x) / len(x)


def rank_partial(x: np.ndarray, y: np.ndarray, Z: np.ndarray | None) -> float:
    """Spearman correlation of x and y after removing a linear fit on the ranks of the columns
    of Z (plus their squares) from the ranks of both; Z=None gives plain Spearman."""
    rx, ry = _ranks(x), _ranks(y)
    if Z is not None:
        Z = np.asarray(Z, float).reshape(len(x), -1)
        R = np.column_stack([_ranks(z) for z in Z.T])
        A = np.column_stack([np.ones(len(x)), R, R ** 2])
        rx = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
        ry = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def binned_auc(f: np.ndarray, label: np.ndarray, bins: np.ndarray, min_per_class: int = 50
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """AUC of f for top vs QCD inside each bin with at least ``min_per_class`` of each class.
    Returns (bin ids used, AUC per bin, jets per bin)."""
    from sklearn.metrics import roc_auc_score

    ids, aucs, ns = [], [], []
    for b in np.unique(bins):
        m = bins == b
        n1, n0 = int((label[m] == 1).sum()), int((label[m] == 0).sum())
        if min(n0, n1) < min_per_class:
            continue
        ids.append(b)
        aucs.append(roc_auc_score(label[m], f[m]))
        ns.append(n0 + n1)
    return np.array(ids), np.array(aucs), np.array(ns)


__all__ = ["fit_curve", "project_curve", "arc_length", "arc_path", "ScoreCurve",
           "rank_partial", "binned_auc"]
