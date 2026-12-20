"""Shared machinery for the bottom-up analyses B2 (output-sensitive directions at L4) and B4
(latent attribution), both on ``discovery`` only (DECISIONS.md, Nov 30 item 4; the B2/B4 plan
of Dec 2, 2026, approved by Theo).

**Halves of discovery.** Each task selects on half A and evaluates on half B:
- half A = the RQ3 pilot / Freeze 3 check's 40,000 discovery jets (20,000 per class), drawn
  exactly as ``scripts/rq3_freeze3.py --split discovery --n-per-class 20000`` drew them
  (``np.random.default_rng(0)``, one ``choice`` per class, QCD first). The draw is checked
  against that run's jet-list hash (``HALF_A_SHA256``) so the existing L3/L4 scans
  (job 35399959) are exactly half-A data;
- half B = every other discovery jet (59,354 before dropping jets with an undefined property).

The entry scripts declare their analysis (``jetsae.guard.declare_analysis``); every read here
goes through the guarded loaders of ``jetsae.analysis_data``, so ``causal_a`` and (before
``freeze-2b``) ``validation`` are refused.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from jetsae.analysis_data import load_analysis_jets, load_jet_observables

HALF_A_SHA256 = "4d06ebac5c8bebb8eec7ba1f4e59b85a7192d19774e1269b653dd23f35ff554c"
HALF_A_SEED = 0
HALF_A_PER_CLASS = 20000
# the 18 jet observables = jetsae.observables.TARGETS (written out: importing that module pulls
# in numba, which the analysis code does not need; tests/test_bottomup.py checks they agree)
OBSERVABLES = ["mass", "multiplicity", "lead_pt_frac", "C1_b1", "C2_b1", "D2_b1", "C1_b2",
               "C2_b2", "D2_b2", "C3_b1", "C3_b2", "N3_b1", "N3_b2", "tau1", "tau2", "tau3",
               "tau21", "tau32"]


def jet_hash(jet_id: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(jet_id, np.int64)).tobytes()).hexdigest()


def half_a_rows(label: np.ndarray, seed: int = HALF_A_SEED,
                n_per_class: int = HALF_A_PER_CLASS) -> np.ndarray:
    """Sorted row indices of half A in the discovery jet order (the Freeze 3 check's draw)."""
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(label == c), n_per_class,
                                              replace=False) for c in (0, 1)]))


def subsample_per_class(keep: np.ndarray, label: np.ndarray, n_per_class: int,
                        seed: int = 0) -> np.ndarray:
    """Random subsample of the kept jets: n_per_class per class (all of a class if it has
    fewer), drawn with ``np.random.default_rng([seed, 7])``, QCD first. This is the draw of
    the B4 decoder sweep's 20,000 half-B jets (job 35474448). Returns a new boolean mask."""
    rng = np.random.default_rng([seed, 7])
    sub = np.zeros_like(keep, dtype=bool)
    for c in (0, 1):
        cand = np.flatnonzero(keep & (label == c))
        sub[rng.choice(cand, min(n_per_class, len(cand)), replace=False)] = True
    return sub


@dataclass
class Half:
    """One half of discovery: jets (JetArrays), their observables (aligned, with label), and
    bookkeeping."""
    name: str
    jets: object
    obs: pd.DataFrame
    info: dict


def load_half(half: str, props: list[str], n_per_class: int | None = None,
              subsample_seed: int = 0, check_hash: bool = True,
              n_jets: int | None = None) -> Half:
    """Half 'A' or 'B' of discovery. Jets with an undefined value of any of ``props`` are
    dropped (as Freeze 3 does). ``n_per_class``: random subsample per class of the half (seeded
    by ``subsample_seed``; for the sweep and the random-weight ParT). ``n_jets``: CPU smoke runs
    only (first n discovery jets; the half-A hash check is then skipped)."""
    if half not in ("A", "B"):
        raise ValueError(f"half {half!r}")
    jets = load_analysis_jets("discovery", n_jets=n_jets)
    all_obs = load_jet_observables("discovery").set_index("jet_id")
    label = np.asarray(jets.label)
    if n_jets is None:
        rows_a = half_a_rows(label)
        got = jet_hash(jets.jet_id[rows_a])
        if check_hash and got != HALF_A_SHA256:
            raise RuntimeError(f"half A jet hash {got} != Freeze 3 check {HALF_A_SHA256}")
    else:   # smoke: a quarter of each class in A
        rng = np.random.default_rng(HALF_A_SEED)
        rows_a = np.sort(np.concatenate([rng.choice(np.flatnonzero(label == c),
                                                    (label == c).sum() // 2, replace=False)
                                         for c in (0, 1)]))
        got = jet_hash(jets.jet_id[rows_a])
    in_a = np.zeros(len(label), bool)
    in_a[rows_a] = True
    keep = in_a if half == "A" else ~in_a
    n_half = int(keep.sum())
    defined = all_obs.loc[jets.jet_id, props].notna().all(axis=1).to_numpy()
    n_undef = int((keep & ~defined).sum())
    keep &= defined
    if n_per_class:
        keep = subsample_per_class(keep, label, n_per_class, subsample_seed)
    js = jets.subset(keep)
    obs = all_obs.loc[js.jet_id].reset_index()
    if not np.array_equal(obs["label"].to_numpy(), np.asarray(js.label)):
        raise RuntimeError("observables and jets disagree on labels")
    info = {"half": half, "n_half": n_half, "n_dropped_undefined": n_undef,
            "n_jets": int(keep.sum()), "n_top": int((js.label == 1).sum()),
            "n_qcd": int((js.label == 0).sum()), "n_per_class": n_per_class,
            "half_a_sha256": got, "half_a_hash_checked": bool(check_hash and n_jets is None),
            "jet_ids_sha256": jet_hash(js.jet_id)}
    return Half(half, js, obs, info)


def load_eval_jets(split: str, props: list[str], n_per_class: int | None = None,
                   subsample_seed: int = 0, n_jets: int | None = None) -> Half:
    """The jets a frozen bottom-up claim is tested on (Freeze 2b): on ``discovery``, half B
    (``load_half('B', ...)``, where every claim's discovery value was measured); on any other
    analysis split (``validation``), all of its jets. Jets with an undefined value of any of
    ``props`` are dropped. ``n_per_class``: the random per-class subsample of
    ``subsample_per_class`` (seed ``subsample_seed``). Reads only through the guarded loaders,
    so ``validation`` needs the analysis's freeze tag (``jetsae.guard``)."""
    if split == "discovery":
        return load_half("B", props, n_per_class=n_per_class, subsample_seed=subsample_seed,
                         n_jets=n_jets)
    jets = load_analysis_jets(split, n_jets=n_jets)
    all_obs = load_jet_observables(split).set_index("jet_id")
    label = np.asarray(jets.label)
    keep = all_obs.loc[jets.jet_id, props].notna().all(axis=1).to_numpy()
    n_undef = int((~keep).sum())
    if n_per_class:
        keep = subsample_per_class(keep, label, n_per_class, subsample_seed)
    js = jets.subset(keep)
    obs = all_obs.loc[js.jet_id].reset_index()
    if not np.array_equal(obs["label"].to_numpy(), np.asarray(js.label)):
        raise RuntimeError("observables and jets disagree on labels")
    info = {"split": split, "n_split": int(len(label)), "n_dropped_undefined": n_undef,
            "n_jets": int(keep.sum()), "n_top": int((js.label == 1).sum()),
            "n_qcd": int((js.label == 0).sum()), "n_per_class": n_per_class,
            "jet_ids_sha256": jet_hash(js.jet_id)}
    return Half(split, js, obs, info)


# ── regressions on the 18 observables ───────────────────────────────────────────────────


def split_rows(label: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed 50/50 split by jet within each class: (train rows, test rows), sorted."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in (0, 1):
        r = rng.permutation(np.flatnonzero(label == c))
        tr.append(r[:len(r) // 2])
        te.append(r[len(r) // 2:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))


def flexible_r2(X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray,
                seed: int = 0) -> tuple[float, np.ndarray]:
    """Held-out R² of gradient boosting (sklearn HistGradientBoostingRegressor, early stopping
    on 10% of the training rows) of y on X; returns (R², residual on the test rows)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=True,
                                      validation_fraction=0.1, n_iter_no_change=20,
                                      random_state=seed)
    m.fit(X[tr], y[tr])
    pred = m.predict(X[te])
    res = y[te] - pred
    den = float(((y[te] - y[te].mean()) ** 2).sum())
    return (1.0 - float((res ** 2).sum()) / den if den > 0 else float("nan")), res


def explain_by_observables(targets: dict[str, np.ndarray], obs: pd.DataFrame, label: np.ndarray,
                           seed: int, extra: dict[str, np.ndarray] | None = None,
                           n_top_leftover: int = 5) -> pd.DataFrame:
    """For each per-jet target and class: held-out R² of a flexible model on the 18
    observables (50/50 split of the given jets, fixed seed), and the leftover's strongest
    Spearman correlations with ``extra`` columns (e.g. jet p_T, the score, latent activations)
    and with each observable. One row per (target, class)."""
    X = obs[OBSERVABLES].to_numpy(np.float64)
    extra = extra or {}
    rows = []
    for cname, c in (("top", 1), ("qcd", 0)):
        m = np.flatnonzero(label == c)
        tr, te = split_rows(np.zeros(len(m), int), seed)
        for name, y in targets.items():
            yy = np.asarray(y, np.float64)[m]
            r2, res = flexible_r2(X[m], yy, tr, te, seed)
            cors = {}
            for k, v in {**extra, **{f"obs:{o}": obs[o].to_numpy() for o in OBSERVABLES}}.items():
                vv = np.asarray(v, np.float64)[m][te]
                ok = np.isfinite(vv)
                if ok.sum() > 10 and np.std(vv[ok]) > 0:
                    cors[k] = float(spearmanr(res[ok], vv[ok]).statistic)
            best = sorted(cors.items(), key=lambda kv: -abs(kv[1]))[:n_top_leftover]
            rows.append({"target": name, "class": cname, "n_train": len(tr), "n_test": len(te),
                         "r2_observables": r2,
                         "leftover_top": "; ".join(f"{k} {v:+.3f}" for k, v in best),
                         **{f"leftover_rho[{k}]": v for k, v in cors.items()
                            if not k.startswith("obs:")}})
    return pd.DataFrame(rows)


def matched_groups_sequential(rate: np.ndarray, group: list[int], n: int, k: int,
                              rng: np.random.Generator) -> np.ndarray:
    """n random groups [n, len(group)] matched member by member on log10 firing rate: member i
    is drawn uniformly among the k alive latents nearest to group[i] that are not in the group
    and not already drawn for this control group (members distinct). Unlike
    ``jetsae.rq3_freeze3.rate_matched_groups`` it never rejects a whole group, so it works for
    large groups whose members have overlapping neighbourhoods (e.g. the 20 most-attributed
    latents, which are all frequent). The first m members of each control group are matched to
    group[:m], so prefixes give nested controls. Groups need not be distinct from each other."""
    rate = np.asarray(rate, np.float64)
    ok = rate > 0
    ok[list(group)] = False
    cand = np.flatnonzero(ok)
    lr = np.log10(np.where(rate > 0, rate, np.nan))
    order = [cand[np.argsort(np.abs(lr[cand] - lr[g]) if rate[g] > 0 else np.zeros(len(cand)),
                             kind="stable")] for g in group]
    out = np.empty((n, len(group)), np.int64)
    for r in range(n):
        used: set[int] = set()
        for i, near in enumerate(order):
            pick = [int(c) for c in near if int(c) not in used][:k]
            out[r, i] = rng.choice(pick)
            used.add(int(out[r, i]))
    return out


def decoder_family(W: np.ndarray, seed: int, t: float, alive: np.ndarray) -> list[int]:
    """The seed latent plus every alive latent whose decoder column has *signed* cosine ≥ t
    with the seed's (W [d, n_latents]). Sorted."""
    Wn = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-300)
    cos = Wn[:, seed] @ Wn
    return sorted({int(seed)} | set(np.flatnonzero((cos >= t) & alive).tolist()))


def switch_off_size_sq(M: np.ndarray, groups) -> np.ndarray:
    """Σ_tokens ‖Σ_{i∈g} z_i d_i / s‖² for each group g, from M = G ∘ (WᵀW) / s² where
    G[i, j] = Σ_tokens z_i z_j over the tokens of interest. groups: [n, m] int array or a list
    of index lists. Divide by the reference Σ‖x − μ‖² and take the square root for the Freeze 3
    relative edit size."""
    if isinstance(groups, np.ndarray) and groups.ndim == 2:
        return M[groups[:, :, None], groups[:, None, :]].sum(axis=(1, 2))
    return np.array([M[np.ix_(g, g)].sum() for g in groups])


__all__ = ["HALF_A_SHA256", "matched_groups_sequential", "decoder_family", "switch_off_size_sq",
           "OBSERVABLES", "Half", "load_half", "load_eval_jets", "subsample_per_class",
           "half_a_rows", "jet_hash",
           "split_rows", "flexible_r2", "explain_by_observables"]
