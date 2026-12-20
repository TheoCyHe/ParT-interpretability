"""Linear probes on cached activations (Rai & Ganguly's ridge-probe replication).

Rai & Ganguly (arXiv 2605.09881, Sec. 7.1): "Ridge regression linear probes to predict
jet-level observables from the mean-pooled particle representation. Each probe is trained
on 7,000 jets and evaluated on 3,000 held-out jets; features are standardized before
regression and the regularization strength is set to α = 1.0."

Representation per site: particle sites (L0-L4) are mean-pooled over the jet's real
particles; class-token sites (Cls0, Cls1) use the class token itself (one vector per jet,
nothing to pool).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from jetsae.acts import CacheView


def pooled(view: CacheView, chunk_jets: int = 20000) -> np.ndarray:
    """Per-jet representation [n_jets, d] float64: the mean over real tokens (particle sites)
    or the class token (class sites)."""
    if not view.is_particle:
        return np.asarray(view.acts, dtype=np.float64)
    off = view.offsets
    out = np.empty((view.n_jets, view.acts.shape[1]))
    for a in range(0, view.n_jets, chunk_jets):
        b = min(a + chunk_jets, view.n_jets)
        block = np.asarray(view.acts[off[a]:off[b]], dtype=np.float64)
        sums = np.add.reduceat(block, off[a:b] - off[a], axis=0)
        out[a:b] = sums / np.diff(off[a:b + 1])[:, None]
    return out


def ridge_probe(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                y_test: np.ndarray, alpha: float = 1.0) -> float:
    """Standardize features on the training set, fit ridge, return held-out R²."""
    scaler = StandardScaler().fit(X_train)
    model = Ridge(alpha=alpha).fit(scaler.transform(X_train), y_train)
    return float(r2_score(y_test, model.predict(scaler.transform(X_test))))


def repeated_probe(X: np.ndarray, y: np.ndarray, n_train: int, n_test: int, n_repeats: int,
                   seed: int, alpha: float = 1.0) -> np.ndarray:
    """R² over n_repeats independent random draws of disjoint train/test jets from X."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_repeats):
        idx = rng.choice(len(X), size=n_train + n_test, replace=False)
        tr, te = idx[:n_train], idx[n_train:]
        out.append(ridge_probe(X[tr], y[tr], X[te], y[te], alpha))
    return np.array(out)
