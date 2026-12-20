"""B1: residual-information audit. How much of ParT's decision do the 18 jet observables
explain? (task B1, docs/planning/guide-daniel.md section 2; DECISIONS.md Nov 30 item 2).

Discovery only. Halves as in B2/B4 (``jetsae.bottomup``): half A (the Freeze 3 check's 40,000
jets) fits, half B (the other discovery jets) reports. Unlike B2/B4 this task needs no raw jets:
it reads the per-jet observables table and the export's per-jet table (label, logit), both
through the guarded loaders of ``jetsae.analysis_data``.

Words: the *score* is ParT's logit (before the sigmoid); a *surrogate* is a model from the 18
observables to either the label or the score; *ADO* (average decision ordering, Faucett,
Thaler & Whiteson 2021) is the fraction of top–QCD jet pairs that two classifiers order the
same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from jetsae.bottomup import HALF_A_SHA256, OBSERVABLES, half_a_rows, jet_hash

# Correlated families for group importance (drop a whole family at once).
FAMILIES: dict[str, list[str]] = {
    "mass": ["mass"],
    "multiplicity": ["multiplicity"],
    "lead_pt_frac": ["lead_pt_frac"],
    "ECF beta=1 (C1,C2,D2,C3,N3)": ["C1_b1", "C2_b1", "D2_b1", "C3_b1", "N3_b1"],
    "ECF beta=2 (C1,C2,D2,C3,N3)": ["C1_b2", "C2_b2", "D2_b2", "C3_b2", "N3_b2"],
    "N-subjettiness (tau1..tau32)": ["tau1", "tau2", "tau3", "tau21", "tau32"],
}


# ── data ───────────────────────────────────────────────────────────────────────────────


@dataclass
class B1Data:
    """Discovery jets in jet_id order with observables, label, ParT logit and half."""
    df: pd.DataFrame          # columns: jet_id, label, part_logit, jet_pt, OBSERVABLES..., half
    info: dict


def join_scores(obs: pd.DataFrame, jets: pd.DataFrame) -> pd.DataFrame:
    """The per-jet observables joined one-to-one with the export's per-jet table (jet_id,
    label, logit → ``part_logit``), labels checked, sorted by jet_id."""
    j = jets[["jet_id", "label", "logit"]].rename(columns={"logit": "part_logit",
                                                          "label": "label_export"})
    df = obs.merge(j, on="jet_id", how="inner", validate="one_to_one")
    if len(df) != len(obs) or len(df) != len(jets):
        raise RuntimeError(f"jet tables disagree: observables {len(obs)}, export {len(jets)}, "
                           f"joined {len(df)}")
    if not np.array_equal(df["label"].to_numpy(), df["label_export"].to_numpy()):
        raise RuntimeError("observables and export disagree on labels")
    return df.drop(columns="label_export").sort_values("jet_id", kind="stable").reset_index(
        drop=True)


def defined_rows(df: pd.DataFrame) -> np.ndarray:
    """Jets with every one of the 18 observables defined and finite (B1's rule)."""
    return (df[OBSERVABLES].notna().all(axis=1) & np.isfinite(df[OBSERVABLES]).all(axis=1)
            ).to_numpy()


def assemble(obs: pd.DataFrame, jets: pd.DataFrame, check_hash: bool = True) -> B1Data:
    """Join the per-jet observables (jet_id, label, 18 observables, jet_pt) with the export's
    per-jet table (jet_id, label, logit); sort by jet_id (= discovery row order, the order
    ``load_analysis_jets`` returns); draw half A exactly as ``bottomup.half_a_rows`` and check
    its jet-list hash against the Freeze 3 check. Jets with any undefined observable are then
    dropped (as B2/B4 drop jets with undefined properties). ``half``: 0 = A (fit), 1 = B."""
    df = join_scores(obs, jets)
    label = df["label"].to_numpy()
    rows_a = half_a_rows(label)
    got = jet_hash(df["jet_id"].to_numpy()[rows_a])
    if check_hash and got != HALF_A_SHA256:
        raise RuntimeError(f"half A jet hash {got} != Freeze 3 check {HALF_A_SHA256}")
    half = np.ones(len(df), np.int8)
    half[rows_a] = 0
    df["half"] = half
    defined = defined_rows(df)
    dropped = df.loc[~defined, ["jet_id", "half"]]
    df = df[defined].reset_index(drop=True)
    info = {"n_jets_total": int(len(defined)), "n_dropped_undefined": int((~defined).sum()),
            "dropped_jet_ids": dropped["jet_id"].tolist(),
            "n_half_a": int((df.half == 0).sum()), "n_half_b": int((df.half == 1).sum()),
            "n_top": int((df.label == 1).sum()), "n_qcd": int((df.label == 0).sum()),
            "half_a_sha256": got, "half_a_hash_checked": bool(check_hash)}
    return B1Data(df, info)


# ── metrics ────────────────────────────────────────────────────────────────────────────


def auc(score: np.ndarray, label: np.ndarray, weight: np.ndarray | None = None) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(label, score, sample_weight=weight))


def ado(f: np.ndarray, g: np.ndarray, label: np.ndarray, n_pairs: int,
        rng: np.random.Generator) -> float:
    """Average decision ordering of two classifiers f, g on random (top, QCD) pairs: the
    fraction of pairs that both order the same way. A pair tied in either classifier counts
    1/2. Invariant to any monotone rescaling of f or g. Higher score = more top-like for both."""
    return ado_pairs(f, g, draw_pairs(label, n_pairs, rng))


def draw_pairs(label: np.ndarray, n_pairs: int, rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray]:
    """Row indices (top, QCD) of n random pairs, for reusing the same pairs across models."""
    return (rng.choice(np.flatnonzero(label == 1), n_pairs),
            rng.choice(np.flatnonzero(label == 0), n_pairs))


def ado_pairs(f: np.ndarray, g: np.ndarray, pairs: tuple[np.ndarray, np.ndarray]) -> float:
    """ADO of f and g on fixed (top, QCD) pairs; ties count 1/2 (as ``ado``)."""
    i, k = pairs
    a = np.sign(f[i] - f[k])
    b = np.sign(g[i] - g[k])
    return float(np.where((a == 0) | (b == 0), 0.5, (a == b).astype(np.float64)).mean())


def ado_exact(f: np.ndarray, g: np.ndarray, label: np.ndarray) -> float:
    """ADO over all (top, QCD) pairs, O(n_top · n_qcd); for tests and small inputs."""
    top = np.flatnonzero(label == 1)
    qcd = np.flatnonzero(label == 0)
    a = np.sign(f[top][:, None] - f[qcd][None])
    b = np.sign(g[top][:, None] - g[qcd][None])
    agree = np.where((a == 0) | (b == 0), 0.5, (a == b).astype(np.float64))
    return float(agree.mean())


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    den = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - pred) ** 2).sum()) / den if den > 0 else float("nan")


def within_class(part: np.ndarray, sur: np.ndarray, label: np.ndarray) -> dict:
    """Within top and within QCD: R² of the surrogate for ParT's score (on the score's scale,
    so only meaningful for the score surrogate) and Spearman ρ (scale-free)."""
    out = {}
    for cname, c in (("top", 1), ("qcd", 0)):
        m = label == c
        out[f"r2_{cname}"] = r2(part[m], sur[m])
        out[f"spearman_{cname}"] = float(spearmanr(part[m], sur[m]).statistic)
    return out


def orient(x: np.ndarray, label: np.ndarray) -> float:
    """+1 if larger x is more top-like (AUC ≥ 0.5 on the given jets), else −1."""
    return 1.0 if auc(x, label) >= 0.5 else -1.0


# ── surrogates ─────────────────────────────────────────────────────────────────────────


def make_model(kind: str, task: str, seed: int, params: dict | None = None):
    """kind: 'gbm' (HistGradientBoosting, early stopping on 10% of the fit rows) or 'mlp'
    (standardized inputs, sklearn MLP with early stopping). task: 'label' or 'score'."""
    params = dict(params or {})
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        base = dict(max_iter=2000, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                    random_state=seed)
        base.update(params)
        return (HistGradientBoostingClassifier if task == "label"
                else HistGradientBoostingRegressor)(**base)
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import QuantileTransformer
        base = dict(hidden_layer_sizes=(256, 256, 256), alpha=1e-4, learning_rate_init=1e-3,
                    batch_size=256, max_iter=300, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=15, random_state=seed)
        base.update(params)
        est = (MLPClassifier if task == "label" else MLPRegressor)(**base)
        return make_pipeline(QuantileTransformer(output_distribution="normal",
                                                 n_quantiles=1000, random_state=seed), est)
    raise ValueError(f"model kind {kind!r}")


def predict(model, X: np.ndarray, task: str) -> np.ndarray:
    """Label task: log-odds of top (monotone in the probability; avoids saturation ties in ADO).
    Score task: predicted logit."""
    if task == "label":
        p = model.predict_proba(X)[:, 1]
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return np.log(p) - np.log1p(-p)
    return model.predict(X)


def fit_predict(kind: str, task: str, X: np.ndarray, y: np.ndarray, fit: np.ndarray,
                seed: int, params: dict | None = None, weight: np.ndarray | None = None
                ) -> tuple[np.ndarray, object]:
    """Fit on rows ``fit`` (boolean mask), predict every row. Returns (prediction, model)."""
    m = make_model(kind, task, seed, params)
    kw = {}
    if weight is not None:
        kw = ({"sample_weight": weight[fit]} if kind == "gbm"
              else {})   # MLP does not take weights; planing uses the GBM only
    m.fit(X[fit], y[fit], **kw)
    return predict(m, X, task), m


# ── planing (Chang, Cohen & Ostdiek 2018) ──────────────────────────────────────────────


def planing_weights(x: np.ndarray, label: np.ndarray, n_bins: int = 50) -> np.ndarray:
    """Per-jet weights that make x's distribution the same in top and QCD jets: within each
    class, w = (pooled density / class density) in quantile bins of x (pooled over both
    classes), then each class normalized to total weight equal to its count. After weighting,
    x alone has AUC 0.5 (up to binning)."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    pooled = np.bincount(b, minlength=nb) / len(x)
    w = np.empty(len(x), np.float64)
    for c in (0, 1):
        m = label == c
        dens = np.bincount(b[m], minlength=nb) / m.sum()
        wc = np.where(dens[b[m]] > 0, pooled[b[m]] / np.maximum(dens[b[m]], 1e-300), 0.0)
        w[m] = wc * m.sum() / wc.sum()
    return w


__all__ = ["FAMILIES", "B1Data", "join_scores", "defined_rows", "assemble", "auc", "ado",
           "draw_pairs", "ado_pairs", "ado_exact", "r2", "within_class", "orient", "make_model",
           "predict", "fit_predict", "planing_weights"]
