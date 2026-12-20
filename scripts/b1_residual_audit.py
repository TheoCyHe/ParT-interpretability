"""B1: residual-information audit. How much of ParT's decision do the 18 observables explain,
and which observables carry it? (docs/planning/guide-daniel.md section 2). Discovery only;
half A fits every surrogate, half B reports every number (src/jetsae/b1.py, bottomup.py).

Steps (configs/bottomup/b1.yaml):
  headline     label surrogate and score surrogate (GBM), seeds; AUC, ADO with ParT,
               within-class R² / Spearman; every single observable as a reference
  bootstrap    half-B jet resamples of the headline metrics (seed 0)
  crossfit     seed 0 surrogates fit on half B, predicting half A, so every jet has a held-out
               prediction; writes results/bottomup/B1/surrogate_scores.parquet for B3
  capacity     bigger / smaller GBM, MLPs; learning curve over the size of half A
  importance   score surrogate: drop one observable, drop one family, keep one family; greedy
               forward selection (chosen on a split of half A, reported on half B)
  planing      flatten one observable's top/QCD difference by reweighting, retrain the label
               surrogate, weighted AUC of surrogate and ParT on half B
  disagree     where ParT and the score surrogate disagree: residual profiles, correlations,
               the 1% largest disagreements, plots
  models       save the fitted score surrogates for freeze-2b (GBM and 3x256 MLP, seed 0,
               half A) with SHA-256 sums, next to the scores file (shared via the Drive)

Usage: python scripts/b1_residual_audit.py --config configs/bottomup/b1.yaml [--run-id ID]
           [--steps ...] [--fast] [--no-hash-check]   (the last two: smoke runs only)
Outputs: results/bottomup/<part_run>/discovery/b1/<run-id>/
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B1")

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from jetsae.analysis_data import codes_dir, load_code_tables, load_jet_observables  # noqa: E402
from jetsae.b1 import (  # noqa: E402
    FAMILIES,
    ado_pairs,
    assemble,
    auc,
    draw_pairs,
    fit_predict,
    orient,
    planing_weights,
    r2,
    within_class,
)
from jetsae.bottomup import OBSERVABLES  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402

STEPS = ["headline", "bootstrap", "crossfit", "capacity", "importance", "planing", "disagree",
         "models"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Ctx:
    """Shared state: data, masks, fixed half-B pairs, primary surrogate predictions."""

    def __init__(self, df: pd.DataFrame, cfg: dict, n_pairs: int):
        self.df = df
        self.cfg = cfg
        self.X = df[OBSERVABLES].to_numpy(np.float64)
        self.y = df["label"].to_numpy()
        self.s = df["part_logit"].to_numpy(np.float64)
        self.A = (df["half"] == 0).to_numpy()
        self.B = ~self.A
        self.yB = self.y[self.B]
        self.sB = self.s[self.B]
        rng = np.random.default_rng(cfg["ado"]["pair_seed"])
        self.pairs = draw_pairs(self.yB, n_pairs, rng)
        self.kind = cfg["surrogate"]["kind"]
        self.params = cfg["surrogate"]["params"]
        self.pred: dict[tuple[str, int], np.ndarray] = {}   # (task, seed) → all-row prediction

    def surrogate(self, task: str, seed: int) -> np.ndarray:
        key = (task, seed)
        if key not in self.pred:
            target = self.y if task == "label" else self.s
            self.pred[key], _ = fit_predict(self.kind, task, self.X, target, self.A, seed,
                                            self.params)
        return self.pred[key]

    def metrics_B(self, fB: np.ndarray, score_scale: bool) -> dict:
        """Metrics of a half-B prediction against ParT (and the label)."""
        out = {"auc": auc(fB, self.yB), "ado_with_part": ado_pairs(fB, self.sB, self.pairs)}
        wc = within_class(self.sB, fB, self.yB)
        if not score_scale:
            wc = {k: v for k, v in wc.items() if k.startswith("spearman")}
        out.update(wc)
        return out


def step_headline(c: Ctx, out: Path, seeds: list[int]) -> dict:
    rows = [{"model": "ParT", "seed": "", "auc": auc(c.sB, c.yB), "ado_with_part": 1.0}]
    for seed in seeds:
        for task in ("label", "score"):
            log(f"headline: {task} surrogate, seed {seed}")
            fB = c.surrogate(task, seed)[c.B]
            rows.append({"model": f"{task}_surrogate", "seed": seed,
                         **c.metrics_B(fB, score_scale=task == "score")})
    singles = []
    for o in OBSERVABLES:
        sign = orient(c.X[c.A, OBSERVABLES.index(o)], c.y[c.A])   # orientation from half A
        fB = sign * c.X[c.B, OBSERVABLES.index(o)]
        singles.append({"observable": o, "sign": sign, **c.metrics_B(fB, score_scale=False)})
    singles = pd.DataFrame(singles).sort_values("ado_with_part", ascending=False)
    singles.to_csv(out / "single_observables.csv", index=False)
    best = singles.iloc[0]
    rows.append({"model": f"best single observable ({best.observable})", "seed": "",
                 **{k: best[k] for k in ("auc", "ado_with_part", "spearman_top", "spearman_qcd")}})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "headline_by_seed.csv", index=False)
    num = [k for k in tab.columns if k not in ("model", "seed")]
    summ = tab.groupby("model", sort=False)[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(out / "headline.csv", index=False)
    log("headline:\n" + summ.round(4).to_string())
    return {"headline": summ.reset_index().to_dict(orient="records"),
            "best_single_observable": str(best.observable)}


def step_bootstrap(c: Ctx, out: Path, n: int, seed: int) -> dict:
    fl = c.surrogate("label", 0)[c.B]
    fs = c.surrogate("score", 0)[c.B]
    rng = np.random.default_rng(seed)
    nB = len(c.yB)
    rows = []
    for b in range(n):
        idx = rng.integers(0, nB, nB)
        y, s, l_, s_ = c.yB[idx], c.sB[idx], fl[idx], fs[idx]
        pr = draw_pairs(y, 200_000, rng)
        row = {"b": b, "auc_part": auc(s, y), "auc_label_sur": auc(l_, y),
               "ado_label_sur": ado_pairs(l_, s, pr), "ado_score_sur": ado_pairs(s_, s, pr)}
        row.update({f"score_sur_{k}": v for k, v in within_class(s, s_, y).items()})
        rows.append(row)
    bt = pd.DataFrame(rows)
    bt.to_csv(out / "bootstrap.csv", index=False)
    q = bt.drop(columns="b").quantile([0.025, 0.05, 0.5, 0.95, 0.975]).T
    q.to_csv(out / "bootstrap_quantiles.csv")
    log("bootstrap quantiles:\n" + q.round(4).to_string())
    return {"bootstrap_quantiles": q.reset_index().to_dict(orient="records")}


def step_crossfit(c: Ctx, out: Path, parquet: Path, seed: int) -> dict:
    """Every jet's held-out prediction: half-B jets from the half-A fit (the headline models),
    half-A jets from a fit on half B."""
    res = {}
    for task in ("label", "score"):
        fwd = c.surrogate(task, seed)
        target = c.y if task == "label" else c.s
        bwd, _ = fit_predict(c.kind, task, c.X, target, c.B, seed, c.params)
        res[task] = np.where(c.B, fwd, bwd)
    lp = res["label"]
    df = pd.DataFrame({
        "jet_id": c.df["jet_id"].to_numpy(), "label": c.y.astype(np.int8),
        "half": c.df["half"].to_numpy().astype(np.int8),
        "part_logit": c.s.astype(np.float32),
        "surrogate_label_prob": (1 / (1 + np.exp(-lp))).astype(np.float32),
        "surrogate_score": res["score"].astype(np.float32),
        "fit_on_half": np.where(c.B, 0, 1).astype(np.int8),
        "seed": np.full(len(c.y), seed, np.int16)})
    parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet, index=False)
    df.to_parquet(out / "surrogate_scores.parquet", index=False)
    mA = within_class(c.s[c.A], res["score"][c.A], c.y[c.A])
    log(f"crossfit: wrote {parquet} ({len(df)} jets); half-A held-out within-class {mA}")
    return {"crossfit_halfA_within_class": mA, "parquet": str(parquet)}


def step_capacity(c: Ctx, out: Path, seeds: list[int], variants: list[dict],
                  fractions: list[float]) -> dict:
    rows = []
    for v in variants:
        for seed in seeds:
            for task in ("label", "score"):
                log(f"capacity: {v['name']} {task} seed {seed}")
                target = c.y if task == "label" else c.s
                t0 = time.time()
                f, _ = fit_predict(v["kind"], task, c.X, target, c.A, seed, v.get("params"))
                rows.append({"variant": v["name"], "task": task, "seed": seed,
                             "fit_seconds": time.time() - t0,
                             **c.metrics_B(f[c.B], score_scale=task == "score")})
    for frac in fractions:
        for seed in seeds:
            rng = np.random.default_rng([seed, 31])
            sub = np.zeros_like(c.A)
            for cl in (0, 1):
                cand = np.flatnonzero(c.A & (c.y == cl))
                sub[rng.choice(cand, int(round(frac * len(cand))), replace=False)] = True
            for task in ("label", "score"):
                target = c.y if task == "label" else c.s
                f, _ = fit_predict(c.kind, task, c.X, target, sub, seed, c.params)
                rows.append({"variant": f"primary_frac{frac}", "task": task, "seed": seed,
                             "n_fit": int(sub.sum()),
                             **c.metrics_B(f[c.B], score_scale=task == "score")})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "capacity_by_seed.csv", index=False)
    num = [k for k in tab.columns if k not in ("variant", "task", "seed")]
    summ = tab.groupby(["variant", "task"], sort=False)[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(out / "capacity.csv", index=False)
    log("capacity:\n" + summ.round(4).to_string())
    return {"capacity": summ.reset_index().to_dict(orient="records")}


def _score_metrics(c: Ctx, cols: list[int], seed: int, fit=None, evalm=None, pairs=None):
    fit = c.A if fit is None else fit
    evalm = c.B if evalm is None else evalm
    f, _ = fit_predict(c.kind, "score", c.X[:, cols], c.s, fit, seed, c.params)
    y, s, fe = c.y[evalm], c.s[evalm], f[evalm]
    pr = c.pairs if pairs is None else pairs
    return {"ado_with_part": ado_pairs(fe, s, pr), **within_class(s, fe, y)}


def step_importance(c: Ctx, out: Path, seeds: list[int], greedy_steps: int) -> dict:
    allc = list(range(len(OBSERVABLES)))
    rows = []
    for seed in seeds:
        log(f"importance: seed {seed}")
        base = _score_metrics(c, allc, seed)
        rows.append({"kind": "all", "dropped": "", "seed": seed, **base})
        for i, o in enumerate(OBSERVABLES):
            rows.append({"kind": "drop_one", "dropped": o, "seed": seed,
                         **_score_metrics(c, [j for j in allc if j != i], seed)})
        for fam, members in FAMILIES.items():
            idx = [OBSERVABLES.index(m) for m in members]
            rows.append({"kind": "drop_family", "dropped": fam, "seed": seed,
                         **_score_metrics(c, [j for j in allc if j not in idx], seed)})
            rows.append({"kind": "keep_family", "dropped": fam, "seed": seed,
                         **_score_metrics(c, idx, seed)})
    tab = pd.DataFrame(rows)
    met = ["ado_with_part", "r2_top", "r2_qcd", "spearman_top", "spearman_qcd"]
    base = tab[tab.kind == "all"].set_index("seed")[met]
    for m in met:
        tab[f"delta_{m}"] = tab[m].to_numpy() - base.loc[tab.seed, m].to_numpy()
    tab.to_csv(out / "importance_by_seed.csv", index=False)
    summ = tab.groupby(["kind", "dropped"], sort=False)[met + [f"delta_{m}" for m in met]].agg(
        ["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out / "importance.csv", index=False)
    show = summ[summ.kind == "drop_one"].sort_values("delta_ado_with_part_mean")
    show = show[["dropped", "delta_ado_with_part_mean", "delta_r2_top_mean", "delta_r2_qcd_mean"]]
    log("importance (drop one, sorted by ΔADO):\n" + show.round(4).to_string())

    # greedy forward selection: chosen on a 50/50 split of half A (by class, seed 0),
    # reported on half B with a fit on all of half A
    rng = np.random.default_rng([0, 41])
    a_idx = np.flatnonzero(c.A)
    a1 = np.zeros_like(c.A)
    for cl in (0, 1):
        cand = a_idx[c.y[a_idx] == cl]
        a1[rng.choice(cand, len(cand) // 2, replace=False)] = True
    a2 = c.A & ~a1
    pairs_a2 = draw_pairs(c.y[a2], 500_000, np.random.default_rng([0, 43]))
    chosen: list[int] = []
    grows = []
    for step in range(min(greedy_steps, len(allc))):
        best, best_v = None, -1.0
        for j in allc:
            if j in chosen:
                continue
            v = _score_metrics(c, chosen + [j], 0, fit=a1, evalm=a2,
                               pairs=pairs_a2)["ado_with_part"]
            if v > best_v:
                best, best_v = j, v
        chosen.append(best)
        rep = [_score_metrics(c, chosen, s) for s in seeds]
        grows.append({"step": step + 1, "added": OBSERVABLES[best], "ado_select_halfA": best_v,
                      **{f"{k}_mean": float(np.mean([r[k] for r in rep])) for k in met},
                      **{f"{k}_std": float(np.std([r[k] for r in rep], ddof=1)) if len(rep) > 1
                         else 0.0 for k in met}})
        log(f"greedy step {step + 1}: + {OBSERVABLES[best]} → half-B ADO "
            f"{grows[-1]['ado_with_part_mean']:.4f}")
    g = pd.DataFrame(grows)
    g.to_csv(out / "importance_greedy.csv", index=False)
    return {"greedy_order": g["added"].tolist()}


def step_planing(c: Ctx, out: Path, seeds: list[int], observables: list[str],
                 n_bins: int) -> dict:
    rows = []
    for o in [None, *observables]:
        if o is None:
            wA = np.ones(c.A.sum())
            wB = np.ones(c.B.sum())
        else:
            x = c.df[o].to_numpy(np.float64)
            wA = planing_weights(x[c.A], c.y[c.A], n_bins)
            wB = planing_weights(x[c.B], c.y[c.B], n_bins)
        w = np.zeros(len(c.y))
        w[c.A] = wA
        w[c.B] = wB
        xB = None if o is None else c.df[o].to_numpy()[c.B]
        for seed in seeds:
            log(f"planing: {o or 'none'} seed {seed}")
            f, _ = fit_predict("gbm", "label", c.X, c.y, c.A, seed, c.params, weight=w)
            rows.append({"planed": o or "none", "seed": seed,
                         "auc_surrogate": auc(f[c.B], c.yB, wB),
                         "auc_part": auc(c.sB, c.yB, wB),
                         "auc_planed_obs_alone": (auc(xB, c.yB, wB) if xB is not None
                                                  else float("nan"))})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "planing_by_seed.csv", index=False)
    summ = tab.groupby("planed", sort=False)[["auc_surrogate", "auc_part",
                                              "auc_planed_obs_alone"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(out / "planing.csv", index=False)
    log("planing:\n" + summ.round(4).to_string())
    return {"planing": summ.reset_index().to_dict(orient="records")}


def step_disagree(c: Ctx, out: Path, n_bins: int, profile_vars: list[str]) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from jetsae.plotting import style
    style()
    fs = c.surrogate("score", 0)
    dB = c.df[c.B].copy()
    dB["surrogate_score"] = fs[c.B]
    dB["residual"] = dB["part_logit"] - dB["surrogate_score"]
    cors, prof, extreme = [], [], []
    for cname, cl in (("top", 1), ("qcd", 0)):
        d = dB[dB.label == cl]
        for v in profile_vars:
            cors.append({"class": cname, "variable": v,
                         "spearman_residual": float(spearmanr(d["residual"], d[v]).statistic),
                         "spearman_abs_residual": float(spearmanr(d["residual"].abs(),
                                                                  d[v]).statistic)})
            q = pd.qcut(d[v], n_bins, duplicates="drop")
            g = d.assign(abs_res=d["residual"].abs()).groupby(q, observed=True)
            st = pd.DataFrame({"mean_residual": g["residual"].mean(),
                               "sd_residual": g["residual"].std(),
                               "mean_abs_residual": g["abs_res"].mean()})
            for iv, r in st.iterrows():
                prof.append({"class": cname, "variable": v, "bin_mid": float(iv.mid), **r})
        thr = d["residual"].abs().quantile(0.99)
        e = d[d["residual"].abs() >= thr]
        for v in profile_vars:
            extreme.append({"class": cname, "variable": v, "median_all": float(d[v].median()),
                            "median_top1pct_disagree": float(e[v].median()),
                            "median_top1pct_part_higher": float(e[e.residual > 0][v].median()),
                            "median_top1pct_part_lower": float(e[e.residual < 0][v].median())})
    pd.DataFrame(cors).to_csv(out / "disagree_correlations.csv", index=False)
    pd.DataFrame(prof).to_csv(out / "disagree_profiles.csv", index=False)
    pd.DataFrame(extreme).to_csv(out / "disagree_extremes.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (cname, cl) in zip(axes, (("top", 1), ("QCD", 0)), strict=True):
        d = dB[dB.label == cl]
        hb = ax.hexbin(d["surrogate_score"], d["part_logit"], gridsize=60, bins="log", mincnt=1,
                       cmap="viridis")
        lo, hi = np.percentile(np.r_[d.surrogate_score, d.part_logit], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "w--", lw=1)
        rr = r2(d.part_logit.to_numpy(), d.surrogate_score.to_numpy())
        ax.set(xlabel="surrogate score (18 observables)", ylabel="ParT score (logit)",
               title=f"{cname} jets, half B: R² {rr:.3f}")
        fig.colorbar(hb, ax=ax, label="jets")
    fig.tight_layout()
    fig.savefig(out / "fig_part_vs_surrogate.png", dpi=150)
    plt.close(fig)

    pv = [v for v in profile_vars if v != "jet_pt"][:6] + ["jet_pt"]
    fig, axes = plt.subplots(2, (len(pv) + 1) // 2, figsize=(4 * ((len(pv) + 1) // 2), 7))
    P = pd.DataFrame(prof)
    for ax, v in zip(axes.flat, pv, strict=False):
        for cname, col in (("top", "C3"), ("qcd", "C0")):
            p = P[(P["class"] == cname) & (P.variable == v)]
            ax.plot(p.bin_mid, p.mean_residual, "-o", ms=3, color=col, label=f"{cname} mean")
            ax.plot(p.bin_mid, p.mean_abs_residual, ":", color=col, label=f"{cname} mean |·|")
        ax.axhline(0, color="k", lw=0.5)
        ax.set(xlabel=v, ylabel="ParT − surrogate")
    for ax in list(axes.flat)[len(pv):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Where ParT and the 18-observable surrogate disagree (half B)")
    fig.tight_layout()
    fig.savefig(out / "fig_disagreement_profiles.png", dpi=150)
    plt.close(fig)
    log("disagree: correlations of residual with variables:\n"
        + pd.DataFrame(cors).round(3).to_string())
    return {"disagree_correlations": cors}


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def step_models(c: Ctx, out: Path, mcfg: dict, parquet: Path, half_a_sha: str) -> dict:
    """Save the fitted score surrogates that freeze-2b applies to validation without refitting
    (decision B3, Dec 6 check-in): the primary GBM and the 3x256 MLP, both fit on half A with
    seed mcfg['seed']. Each is reloaded from disk and must predict exactly as in memory; its
    half-B metrics are recomputed for comparison with the discovery tables. Writes the models,
    b1_models.json and SHA256SUMS (models, manifest, scores file) to mcfg['dir'] (gitignored;
    shared via the Drive), and copies the manifest and sums into the run folder."""
    import platform

    import joblib
    import sklearn

    d = Path(mcfg["dir"])
    d.mkdir(parents=True, exist_ok=True)
    seed = mcfg["seed"]
    mlp = next(v for v in c.cfg["capacity"] if v["name"] == mcfg["mlp_variant"])
    specs = [("gbm", c.kind, c.params, f"b1_score_gbm_seed{seed}.joblib"),
             (mlp["name"], mlp["kind"], mlp.get("params") or {},
              f"b1_score_mlp3x256_seed{seed}.joblib")]
    models = []
    for name, kind, params, fname in specs:
        log(f"models: fitting {name} (score task, seed {seed}) on half A")
        pred, model = fit_predict(kind, "score", c.X, c.s, c.A, seed, params)
        path = d / fname
        joblib.dump(model, path, compress=3)
        back = joblib.load(path).predict(c.X)
        if not np.array_equal(back, pred):
            raise RuntimeError(f"{path}: reloaded model predicts differently")
        m = c.metrics_B(pred[c.B], score_scale=True)
        log(f"models: {fname} half-B {json.dumps({k: round(v, 4) for k, v in m.items()})}")
        models.append({"file": fname, "sha256": _sha256(path), "name": name, "kind": kind,
                       "task": "score", "seed": seed, "params": params,
                       "halfB_metrics_discovery": m})
    manifest = {
        "what": "B1 fitted score surrogates (18 observables -> ParT logit), fit on discovery "
                "half A; freeze-2b applies them to validation without refitting",
        "inputs": {"columns_in_order": list(OBSERVABLES),
                   "source": "per-jet observables table, columns as in jetsae.bottomup."
                             "OBSERVABLES; jets with any undefined observable are dropped"},
        "output": "predicted ParT logit (model.predict(X))",
        "fit_rows": {"split": "discovery", "half": "A", "n_jets": int(c.A.sum()),
                     "half_a_sha256": half_a_sha},
        "load": "joblib.load(path); requires the same scikit-learn version",
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__},
        "models": models,
        "scores_file": {"file": parquet.name,
                        "sha256": _sha256(parquet) if parquet.exists() else None},
    }
    (d / "b1_models.json").write_text(json.dumps(manifest, indent=2, default=float) + "\n")
    files = [m["file"] for m in models] + ["b1_models.json"]
    if parquet.exists() and parquet.parent.resolve() == d.resolve():
        files.append(parquet.name)
    sums = "".join(f"{_sha256(d / f)}  {f}\n" for f in files)
    (d / "SHA256SUMS").write_text(sums)
    (out / "b1_models.json").write_text((d / "b1_models.json").read_text())
    (out / "SHA256SUMS").write_text(sums)
    log(f"models: wrote {d} \n{sums}")
    return {"saved_models": manifest}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--fast", action="store_true",
                    help="smoke: 1 seed, fewer pairs/resamples, skip MLPs and planing extras")
    ap.add_argument("--no-hash-check", action="store_true",
                    help="smoke on synthetic data only: skip the half-A hash check")
    ap.add_argument("--parquet", default="results/bottomup/B1/surrogate_scores.parquet")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_id = args.run_id or time.strftime("local-%Y%m%d-%H%M%S")
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "b1" / run_id
    out.mkdir(parents=True, exist_ok=True)
    seeds = cfg["seeds"][:1] if args.fast else cfg["seeds"]
    n_pairs = 100_000 if args.fast else cfg["ado"]["n_pairs"]
    np.random.seed(seeds[0])
    t0 = time.time()

    obs = load_jet_observables("discovery")
    _, jets = load_code_tables("discovery", root=codes_dir(cfg["codes_freeze"], cfg["part_run"]))
    data = assemble(obs, jets, check_hash=not args.no_hash_check)
    log(f"data: {json.dumps({k: v for k, v in data.info.items() if k != 'dropped_jet_ids'})}")
    c = Ctx(data.df, cfg, n_pairs)
    summary: dict = {"data": data.info, "seeds": seeds, "n_pairs": n_pairs, "fast": args.fast}
    timing = {}
    for step in args.steps:
        ts = time.time()
        if step == "headline":
            summary.update(step_headline(c, out, seeds))
        elif step == "bootstrap":
            summary.update(step_bootstrap(c, out, 20 if args.fast else cfg["bootstrap"]["n"],
                                          cfg["bootstrap"]["seed"]))
        elif step == "crossfit":
            summary.update(step_crossfit(c, out, Path(args.parquet), seeds[0]))
        elif step == "capacity":
            var = cfg["capacity"]
            if args.fast:
                var = [v for v in var if v["kind"] == "gbm"]
            summary.update(step_capacity(c, out, seeds, var, cfg["learning_curve"]))
        elif step == "importance":
            imp = cfg["importance"]
            summary.update(step_importance(c, out, imp["seeds"][:1] if args.fast else imp["seeds"],
                                           2 if args.fast else imp["greedy_steps"]))
        elif step == "planing":
            pl = cfg["planing"]
            summary.update(step_planing(c, out, seeds, pl["observables"][:2] if args.fast
                                        else pl["observables"], pl["n_bins"]))
        elif step == "disagree":
            dg = cfg["disagreement"]
            summary.update(step_disagree(c, out, dg["n_bins"], dg["profile_vars"]))
        elif step == "models":
            summary.update(step_models(c, out, cfg["models"], Path(args.parquet),
                                       data.info["half_a_sha256"]))
        timing[step] = round(time.time() - ts, 1)
        log(f"step {step} done in {timing[step]} s")
    summary["timing_seconds"] = timing
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    write_run_info(out, args.config, steps=args.steps, fast=args.fast,
                   hash_checked=not args.no_hash_check,
                   omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
                   seconds=round(time.time() - t0, 1))
    log(f"done in {time.time() - t0:.0f} s → {out}")


if __name__ == "__main__":
    main()
