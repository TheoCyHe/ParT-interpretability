"""k-sparse and dense probes for jet observables (docs/ATLAS.md, part B).

k-sparse probe: from a large set of candidate features (per-jet summaries of every latent),
pick k by forward stepwise least squares (at each step, the feature that most reduces the
training residual after projecting out the features already chosen; "orthogonal least
squares"), then fit ordinary least squares on those k and score R² on held-out jets. The
selection sees only the training jets.

Dense probe: ridge on standardized features (``jetsae.probes.ridge_probe``, α = 1, as the
mass-probe replication), here on the site's mean-pooled dense activations or on all latent
summaries.

Targets are passed as given; callers choose the transform (docs/ATLAS.md: normal scores).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata


def normal_scores(y: np.ndarray) -> np.ndarray:
    """Rank-based inverse normal transform Φ⁻¹((rank − 0.5)/n), [n] float64."""
    return norm.ppf((rankdata(y) - 0.5) / len(y))


def _standardize(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X_tr.mean(0)
    sd = X_tr.std(0)
    keep = sd > 0
    return ((X_tr[:, keep] - mu[keep]) / sd[keep], (X_te[:, keep] - mu[keep]) / sd[keep],
            np.flatnonzero(keep))


def forward_select(X: np.ndarray, y: np.ndarray, k_max: int) -> list[int]:
    """Columns chosen by forward stepwise least squares on (X, y), in order of selection.
    X should be standardized; y centred. X is not modified."""
    Xp = np.array(X, dtype=np.float64)            # columns orthogonalized against chosen ones
    r = np.asarray(y, np.float64) - np.mean(y)
    chosen: list[int] = []
    for _ in range(min(k_max, X.shape[1])):
        nrm2 = (Xp * Xp).sum(0)
        score = np.where(nrm2 > 1e-9 * len(y), (Xp.T @ r) ** 2 / np.maximum(nrm2, 1e-300), -1)
        score[chosen] = -1
        j = int(np.argmax(score))
        if score[j] <= 0:
            break
        chosen.append(j)
        q = Xp[:, j] / np.sqrt(nrm2[j])
        Xp -= np.outer(q, q @ Xp)
        r -= q * (q @ r)
    return chosen


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def ksparse_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, k_max: int
                    ) -> tuple[np.ndarray, list[int]]:
    """Held-out predictions of the k-sparse probe for k = 1..k_max: ([k_max, n_te], chosen
    columns of X in selection order). Rows past the number of selectable columns are NaN."""
    Xs_tr, Xs_te, keep = _standardize(np.asarray(X_tr, np.float64), np.asarray(X_te, np.float64))
    chosen_local = forward_select(Xs_tr, y_tr, k_max)
    out = np.full((k_max, len(X_te)), np.nan)
    ym = y_tr.mean()
    for k in range(1, len(chosen_local) + 1):
        cols = chosen_local[:k]
        coef, *_ = np.linalg.lstsq(Xs_tr[:, cols], y_tr - ym, rcond=None)
        out[k - 1] = Xs_te[:, cols] @ coef + ym
    return out, [int(keep[c]) for c in chosen_local]


def ksparse_curve(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
                  k_max: int) -> tuple[np.ndarray, list[int]]:
    """Held-out R² of the k-sparse probe for k = 1..k_max, and the chosen columns (indices
    into X's columns, in selection order). Returns (r2 [k_max], chosen)."""
    pred, chosen = ksparse_predict(X_tr, y_tr, X_te, k_max)
    out = np.array([r2(y_te, p) if np.isfinite(p).all() else np.nan for p in pred])
    return out, chosen


def ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray,
                  alpha: float = 1.0) -> np.ndarray:
    """Held-out predictions [n_te] of ridge on standardized features (closed form; constant
    columns dropped)."""
    Xs_tr, Xs_te, _ = _standardize(np.asarray(X_tr, np.float64), np.asarray(X_te, np.float64))
    ym = y_tr.mean()
    A = Xs_tr.T @ Xs_tr + alpha * np.eye(Xs_tr.shape[1])
    coef = np.linalg.solve(A, Xs_tr.T @ (y_tr - ym))
    return Xs_te @ coef + ym


def ridge_r2(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
             alpha: float = 1.0) -> float:
    """Held-out R² of ridge on standardized features (closed form; constant columns dropped)."""
    return r2(y_te, ridge_predict(X_tr, y_tr, X_te, alpha))


def ridge_cv_alpha(X_tr: np.ndarray, y_tr: np.ndarray,
                   alphas=(0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0), n_folds: int = 3) -> float:
    """Ridge penalty chosen by n_folds-fold cross-validation on the training rows only
    (contiguous folds; DECISIONS.md Nov 26, proposal 4)."""
    Xs_tr, _, _ = _standardize(np.asarray(X_tr, np.float64), np.asarray(X_tr[:1], np.float64))
    n = len(y_tr)
    score = np.zeros(len(alphas))
    for f in np.array_split(np.arange(n), n_folds):
        fit = np.setdiff1d(np.arange(n), f)
        A, b = Xs_tr[fit], y_tr[fit]
        mu, ym = A.mean(0), b.mean()
        G, g = (A - mu).T @ (A - mu), (A - mu).T @ (b - ym)
        lam, V = np.linalg.eigh(G)                  # one decomposition serves every alpha
        Vg, Xf = V.T @ g, (Xs_tr[f] - mu) @ V
        for i, a in enumerate(alphas):
            score[i] += r2(y_tr[f], Xf @ (Vg / (lam + a)) + ym)
    return float(alphas[int(np.argmax(score))])


def ridge_cv_r2(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
                alphas=(0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0), n_folds: int = 3
                ) -> tuple[float, float]:
    """Ridge with alpha chosen by n_folds-fold cross-validation on the training rows only
    (contiguous folds; DECISIONS.md Nov 26, proposal 4). Returns (held-out R2, chosen alpha)."""
    best = ridge_cv_alpha(X_tr, y_tr, alphas, n_folds)
    return ridge_r2(X_tr, y_tr, X_te, y_te, best), best


def fs_latents(S: dict, y_tr_idx: np.ndarray, y_tr: np.ndarray, L: int, n_latents: int,
               k_search: int = 16, summaries=("mean", "max", "ptw")) -> np.ndarray:
    """The first n_latents distinct latents chosen by part B's forward selection on the
    training jets ``y_tr_idx`` (features: every latent's mean, max, ptw summaries; S =
    {summary: [n_jets, L]}). The "fs4" selection of DECISIONS.md Nov 27 (n_latents = 4).
    Moved here from scripts/subspaces.py unchanged."""
    X = np.concatenate([S[s][y_tr_idx] for s in summaries], axis=1).astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    keep = np.flatnonzero(sd > 0)
    Xs = (X[:, keep] - mu[keep]) / sd[keep]
    chosen = [int(keep[c]) % L for c in forward_select(Xs, y_tr - y_tr.mean(), k_search)]
    out = []
    for c in chosen:
        if c not in out:
            out.append(c)
        if len(out) == n_latents:
            break
    return np.array(out)


__all__ = ["normal_scores", "forward_select", "ksparse_curve", "ksparse_predict", "ridge_r2",
           "ridge_predict", "ridge_cv_r2", "ridge_cv_alpha", "r2", "dense_summaries", "boot_r2",
           "d2_margin",
           "fs_latents"]


# ── B3-SAE additions (Theo's B3-SAE plan, Dec 9, 2026) ──────────────────────────────────


def dense_summaries(acts: np.ndarray, offsets: np.ndarray, pt: np.ndarray, chunk: int = 20000
                    ) -> dict[str, np.ndarray]:
    """Per-jet mean, max and p_T-weighted mean of every raw activation coordinate, over each
    jet's real tokens: {name: [n_jets, d] float64}. The raw-coordinate analogue of
    ``jetsae.atlas.jet_summaries`` (acts [n_tokens, d], pt [n_tokens] in the same row order,
    offsets [n_jets + 1]). ``mean`` equals ``dense_pooled`` of ``scripts/atlas_jets.py``."""
    n, d = len(offsets) - 1, acts.shape[1]
    out = {s: np.empty((n, d)) for s in ("mean", "max", "ptw")}
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        block = np.asarray(acts[offsets[a]:offsets[b]], np.float64)
        w = np.asarray(pt[offsets[a]:offsets[b]], np.float64)
        starts = offsets[a:b] - offsets[a]
        counts = np.diff(offsets[a:b + 1])
        out["mean"][a:b] = np.add.reduceat(block, starts, axis=0) / counts[:, None]
        out["max"][a:b] = np.maximum.reduceat(block, starts, axis=0)
        wsum = np.add.reduceat(w, starts)
        out["ptw"][a:b] = np.add.reduceat(block * w[:, None], starts, axis=0) / wsum[:, None]
    return out


def boot_r2(y: np.ndarray, preds: np.ndarray, n_boot: int, rng: np.random.Generator,
            batch: int = 100) -> np.ndarray:
    """Bootstrap of held-out R² over the test rows (jets), nothing refitted: each replicate
    resamples the rows with replacement (multinomial counts) and recomputes R² of every
    prediction vector on the same resample. y [n], preds [n_pred, n]. Returns [n_boot, n_pred].
    NaN rows of preds give NaN."""
    y = np.asarray(y, np.float64)
    P = np.asarray(preds, np.float64)
    n = len(y)
    E2 = ((P - y) ** 2).T                                 # [n, n_pred]
    out = np.empty((n_boot, len(P)))
    for a in range(0, n_boot, batch):
        b = min(a + batch, n_boot)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=b - a).T.astype(np.float64)  # [n, B]
        sw, swy, swy2 = W.sum(0), y @ W, (y * y) @ W
        sst = swy2 - swy ** 2 / sw
        out[a:b] = 1.0 - (E2.T @ W).T / sst[:, None]
    return out


def d2_margin(sae: np.ndarray, random: np.ndarray, k_max: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Rule D2's margin (docs/ATLAS.md): max over k = 1..k_max of the SAE's k-sparse R² minus
    the best random dictionary's at the same k. sae [..., K], random [..., n_dict, K] (leading
    axes e.g. bootstrap replicates). Returns (margin [...], best k [...], 1-based)."""
    diff = sae[..., :k_max] - np.max(random[..., :k_max], axis=-2)
    return np.max(diff, axis=-1), np.argmax(diff, axis=-1) + 1
