"""Figures, derived tables and a plain-language summary for one atlas run (docs/ATLAS.md).
Reads what atlas_jets.py, atlas_tokens.py, atlas_control.py, cls_pca.py and ablate.py wrote
under one run folder; every part is optional.

Usage: python scripts/atlas_report.py --run results/atlas/part_seed0/<run-id>

Writes: jets/A_firing_bins.csv, jets/B_verdict.csv, latent_table.csv, figures (jets/A_*.png,
B_curves.png, tokens/C_auroc.png, control/P_control.png) and summary.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.plotting import GRID, INK_2, SERIES, style

POPS = ["pooled", "top", "qcd"]
FREQ_EDGES = [1e-4, 1e-3, 1e-2, 1e-1]
FREQ_NAMES = ["<0.01%", "0.01–0.1%", "0.1–1%", "1–10%", "≥10%"]


def md_table(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    def esc(x) -> str:                         # a "|" inside a cell would split it
        return str(x).replace("|", "\\|")

    cols = list(df.columns)
    lines = ["| " + " | ".join(map(esc, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(
            fmt.format(v) if isinstance(v, float) and np.isfinite(v) else
            ("–" if isinstance(v, float) else esc(v)) for v in r) + " |")
    return "\n".join(lines)


def best_summary(A: pd.DataFrame) -> pd.DataFrame:
    i = A.assign(a=A.rho.abs()).groupby(["observable", "population", "latent"]).a.idxmax()
    return A.loc[i]


def section_a(d: Path, plt, md: list[str]) -> None:
    A = pd.read_csv(d / "A_assoc.csv")
    N = pd.read_csv(d / "A_nulls.csv")
    L = pd.read_csv(d / "A_all_latents.csv.gz")
    obs = list(dict.fromkeys(A.observable))
    pops = [p for p in POPS if p in set(A.population)]
    Bs = best_summary(A)

    lat = Bs[["latent", "freq"]].drop_duplicates().sort_values("freq", ascending=False).latent
    fig, axes = plt.subplots(1, len(pops), figsize=(0.45 * len(obs) * len(pops) + 2,
                                                    0.24 * len(lat) + 1.8),
                             layout="constrained", squeeze=False)
    for ax, pop in zip(axes[0], pops, strict=True):
        M = Bs[Bs.population == pop].pivot(index="latent", columns="observable",
                                           values="rho").loc[list(lat), obs]
        im = ax.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(obs)), obs, rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(len(lat)), [str(j) for j in lat], fontsize=6)
        ax.grid(False)
        ax.set_title(f"{pop}: Spearman ρ (best summary)")
    fig.colorbar(im, ax=axes, shrink=0.5)
    fig.savefig(d / "A_heatmap.png")
    plt.close(fig)

    fig, axes = plt.subplots(len(pops), len(obs), figsize=(2.2 * len(obs), 2.1 * len(pops)),
                             layout="constrained", sharex=True, sharey=True, squeeze=False)
    for r, pop in enumerate(pops):
        for c, o in enumerate(obs):
            ax = axes[r, c]
            g = L[(L.population == pop) & (L.observable == o)]
            rnd, sae = g[g.dictionary.str.startswith("random")], g[g.dictionary == "sae"]
            ax.scatter(rnd.freq, rnd.best_abs_rho, s=2, color=GRID, rasterized=True,
                       label="random latents")
            ax.scatter(sae.freq, sae.best_abs_rho, s=2, color=INK_2, alpha=0.5,
                       rasterized=True, label="SAE latents")
            q = sae[sae.qualifies]
            ax.scatter(q.freq, q.best_abs_rho, s=9, color=SERIES[2], label="qualifying")
            ax.set_xscale("log")
            if r == 0:
                ax.set_title(o, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{pop}: |ρ|")
    axes[0, 0].legend(fontsize=6, markerscale=2)
    fig.supxlabel("firing rate (share of particles where the latent is on)")
    fig.savefig(d / "A_freq.png")
    plt.close(fig)

    L["bin"] = np.digitize(L.freq, FREQ_EDGES)
    rows = []
    for (o, pop, b), g in L.groupby(["observable", "population", "bin"]):
        rnd = g[g.dictionary.str.startswith("random")].best_abs_rho
        sae = g[g.dictionary == "sae"].best_abs_rho
        if len(rnd) >= 20 and len(sae):
            rows.append({"observable": o, "population": pop, "firing_bin": FREQ_NAMES[b],
                         "n_sae": len(sae), "n_random": len(rnd),
                         "random_q95": float(rnd.quantile(0.95)),
                         "share_sae_above": float((sae > rnd.quantile(0.95)).mean())})
    F = pd.DataFrame(rows)
    F.to_csv(d / "A_firing_bins.csv", index=False, float_format="%.4f")

    md.append("## A. One latent and one jet property\n")
    md.append("For each reliable (qualifying) latent we take three per-jet summaries (average, "
              "maximum, momentum-weighted average) and correlate them with each jet property. "
              "ρ is a rank correlation: 0 = unrelated, ±1 = always move together. *Matched* "
              "means computed inside groups of jets with similar mass, multiplicity and p_T, "
              "so those three can't explain it.\n")
    md.append("**Best values, SAE vs random.** The best |ρ| over the qualifying latents, next "
              "to the best over the same number of random latents that fire about as often "
              "(mean of 3 random dictionaries), and the largest value pure noise gives "
              "(99th percentile of shuffled data). Only SAE vs random is informative; noise "
              "is far below everything.\n")
    t = N[N.population != "pooled"][["observable", "population", "null_q99", "best_sae_abs_rho",
                                       "best_random_abs_rho_mean", "best_sae_abs_rho_matched",
                                       "best_random_abs_rho_matched_mean"]]
    md.append(md_table(t.rename(columns={
        "null_q99": "noise", "best_sae_abs_rho": "SAE", "best_random_abs_rho_mean": "random",
        "best_sae_abs_rho_matched": "SAE matched",
        "best_random_abs_rho_matched_mean": "random matched"})) + "\n")
    if len(F):
        s = F[F.population != "pooled"].groupby("firing_bin")[["share_sae_above"]].mean()
        s = s.reindex([n for n in FREQ_NAMES if n in s.index]).reset_index()
        md.append("**Firing-rate bins.** Latents that fire more often correlate more with "
                  "everything, so each SAE latent (all of them, not only qualifying) is "
                  "compared with random latents of a similar rate. Share of SAE latents above "
                  "the random 95th percentile of their bin, averaged over properties and both "
                  "classes (by chance: 5%):\n")
        md.append(md_table(s.rename(columns={"firing_bin": "firing rate",
                                             "share_sae_above": "share above random"})) + "\n")
    md.append("Figures: `jets/A_freq.png` (each latent's |ρ| against its firing rate, SAE vs "
              "random), `jets/A_heatmap.png`.\n")


TOP_ONLY = ("tau32", "C3_b1", "C3_b2", "N3_b1", "N3_b2")   # D1 judged in top jets alone


def d1_margins(D: pd.DataFrame, top_only=TOP_ONLY) -> pd.DataFrame:
    """Per (latent, observable, score): margin = score − bar in each class, and the margin
    that decides D1 (the weaker class, or top alone for third-prong observables)."""
    rows = []
    for (j, o), g in D.groupby(["latent", "observable"]):
        g = g.set_index("population")
        for sc in ("rho", "eta"):
            m = {p: float(g.loc[p, f"{sc}_m"] - g.loc[p, f"{sc}_threshold"]) for p in g.index}
            dec = m["top"] if o in top_only else min(m.values())
            rows.append({"latent": int(j), "observable": o, "score": sc,
                         "top": float(g.loc["top", f"{sc}_m"]),
                         "top_bar": float(g.loc["top", f"{sc}_threshold"]),
                         "qcd": float(g.loc["qcd", f"{sc}_m"]),
                         "qcd_bar": float(g.loc["qcd", f"{sc}_threshold"]),
                         "deciding_margin": dec})
    return pd.DataFrame(rows)


def section_d1(d: Path, plt, md: list[str]) -> None:
    D = pd.read_csv(d / "A_d1.csv")
    C = pd.read_csv(d / "candidates.csv")
    md.append("## Rule D1: one latent per jet property\n")
    md.append("A (latent, jet property) pair is a **candidate** if its matched score is at "
              "least the 95th percentile of the same score for its 50 random latents with the "
              "nearest firing rate, plus 0.05 (`docs/DECISIONS.md`, Nov 26). It must pass in "
              "top jets *and* in QCD jets, except for the third-prong properties (τ₃₂, C3, N3), "
              "which need top jets only: QCD jets have no real third prong. Two scores: the "
              "rank correlation |ρ|, and η, which also catches bump-shaped responses (η = how "
              "much of the latent's spread is explained by which tenth of the property the "
              "jet falls in; 0 = none, 1 = all).\n")
    if len(C):
        md.append(f"**Candidates ({len(C)} latent–property pairs):**\n")
        md.append(md_table(C) + "\n")
    else:
        md.append("**No candidates at this site.**\n")
    M = d1_margins(D)
    rows = []
    for o in dict.fromkeys(D.observable):
        for sc, lab in (("rho", "|ρ|"), ("eta", "η")):
            g = M[(M.observable == o) & (M.score == sc)].nlargest(3, "deciding_margin")
            b = g.iloc[0]
            rows.append({"property": o, "score": lab, "classes": "top" if o in TOP_ONLY
                         else "both", "best latent": int(b.latent),
                         "top (bar)": f"{b.top:.3f} ({b.top_bar:.3f})",
                         "QCD (bar)": f"{b.qcd:.3f} ({b.qcd_bar:.3f})",
                         "margin": b.deciding_margin,
                         "next": ", ".join(f"{int(r.latent)} ({r.deciding_margin:+.3f})"
                                           for r in g.iloc[1:].itertuples())})
    md.append("**Each property's best latents against their random bar.** For each property "
              "and score: the qualifying latent closest to passing, its score and bar in each "
              "class, and its deciding margin (score − bar in the deciding class; positive = "
              "candidate). *Next*: the following two latents with their margins.\n")
    md.append(md_table(pd.DataFrame(rows)) + "\n")
    T = pd.read_csv(d / "A_tuning.csv.gz")
    keys = list(T.groupby(["observable", "population"], sort=False).groups)
    ncol = min(6, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.4 * ncol, 2.0 * nrow), layout="constrained",
                             squeeze=False)
    for ax, (o, pop) in zip(axes.ravel(), keys, strict=False):
        g = T[(T.observable == o) & (T.population == pop)]
        j = g.latent.iloc[0]                       # the latent with the highest matched η
        g = g[g.latent == j]
        rnd = g[g.who != "sae"].pivot(index="bin", columns="who", values="z_mean")
        ax.fill_between(rnd.index, rnd.quantile(0.05, axis=1), rnd.quantile(0.95, axis=1),
                        color=GRID, label="random (5–95%)")
        s = g[g.who == "sae"].set_index("bin").z_mean
        ax.plot(s.index, s.values, color=SERIES[2], marker="o", markersize=2,
                label=f"latent {j}")
        ax.set_title(f"{o}, {pop}", fontsize=7)
        ax.legend(fontsize=5)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.supxlabel("tenth of the property (low → high)")
    fig.supylabel("latent summary (standardized)")
    fig.savefig(d / "A_tuning.png")
    plt.close(fig)
    md.append("Figure: `jets/A_tuning.png` (tuning curves: the latent's average in each tenth "
              "of the property, for the best latent by η, against its random latents).\n")


def section_b(d: Path, plt, md: list[str], d2_margin: float = 0.05) -> None:
    B = pd.read_csv(d / "B_probe.csv")
    Bn = B[B["transform"] == "normal_scores"]
    m = Bn.groupby(["observable", "population", "feature_set", "k"]).r2.mean().reset_index()
    obs = list(dict.fromkeys(m.observable))
    pops = [p for p in POPS if p in set(m.population)]
    ks = np.arange(1, 9)
    fig, axes = plt.subplots(len(pops), len(obs), figsize=(2.3 * len(obs), 2.1 * len(pops)),
                             layout="constrained", sharex=True, sharey=True, squeeze=False)
    rows = []
    for r, pop in enumerate(pops):
        for c, o in enumerate(obs):
            ax = axes[r, c]
            g = m[(m.observable == o) & (m.population == pop)]
            rnd = g[g.feature_set.str.startswith("random")].pivot(
                index="k", columns="feature_set", values="r2").loc[ks]
            sae = g[g.feature_set == "sae_all"].set_index("k").r2.loc[ks]
            dense = float(g[g.feature_set == "dense_ridge"].r2.iloc[0])
            ridge = g[g.feature_set == "sae_all_ridge"].r2
            ax.fill_between(ks, rnd.min(axis=1), rnd.max(axis=1), color=GRID,
                            label="random (3)")
            ax.plot(ks, sae, color=SERIES[2], marker="o", markersize=3, label="SAE")
            ax.axhline(dense, color=INK_2, linestyle="--", linewidth=1, label="dense")
            if r == 0:
                ax.set_title(o, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{pop}: R²")
            marg = sae.loc[1:4] - rnd.max(axis=1).loc[1:4]
            k = int(marg.idxmax())
            rows.append({"observable": o, "population": pop, "dense R²": dense,
                         "best k (≤4)": k, "SAE R²": float(sae.loc[k]),
                         "best random R²": float(rnd.max(axis=1).loc[k]),
                         "margin": float(marg.loc[k]),
                         "sparse feature (D2)": "yes" if marg.loc[k] >= d2_margin else "no",
                         "SAE / dense": float(sae.loc[k] / dense),
                         "all-summaries ridge": float(ridge.iloc[0]) if len(ridge) else np.nan})
    axes[0, 0].legend(fontsize=5)
    fig.supxlabel("k (number of features the probe may use)")
    fig.savefig(d / "B_curves.png")
    plt.close(fig)
    V = pd.DataFrame(rows)
    V.to_csv(d / "B_verdict.csv", index=False, float_format="%.4f")
    md.append("## B. A few latents together: sparse probes (rule D2)\n")
    md.append("A probe predicts the property from the jet. R² is the share of the property it "
              "recovers on jets it didn't train on (1 = all, 0 = none). The *dense* probe "
              "uses the jet's full average activation (128 numbers); the sparse probes may "
              "use only k latent summaries. **Rule D2:** the property is *stored as a sparse "
              "feature* if for some k ≤ 4 the SAE beats the best of 3 random dictionaries by "
              "at least 0.05. *All-summaries ridge* uses every SAE summary at once (penalty "
              "chosen by cross-validation).\n")
    md.append(md_table(V) + "\n")
    raw = B[B["transform"] == "raw"].groupby("population").r2.mean()
    md.append("Check: the dense probe recovers plain mass with R² "
              + ", ".join(f"{v:.3f} ({p})" for p, v in raw.items())
              + " (earlier mass-probe replication at L2: 0.981).\n")
    md.append("Figure: `jets/B_curves.png`.\n")


def section_c(d: Path, plt, md: list[str]) -> None:
    C = pd.read_csv(d / "C_auroc.csv")
    P = pd.read_csv(d / "C_pool.csv") if (d / "C_pool.csv").exists() else None
    Dn = pd.read_csv(d / "C_dense.csv") if (d / "C_dense.csv").exists() else None
    md.append("## C. Single particles: subjets and the W pair\n")
    md.append("Can a latent tell which particles belong to a subjet (one of the jet's three "
              "prongs, numbered by momentum) or to the W pair? AUROC: the chance that a "
              "random particle *with* the label scores higher than one without it (0.5 = no "
              "information, 1 = perfect), compared only between particles of similar "
              "momentum rank and distance from the jet axis, so position alone can't score. "
              "*Score* = |2·AUROC − 1| (0 = none, 1 = perfect). *Lift* = how many more "
              "labelled particles the latent fires on than expected from their position "
              "(1 = no preference). *Dense AUROC* is the upper reference: a logistic "
              "regression on each particle's full activation vector, trained on half the "
              "jets and tested on the other half. Near 0.5 would mean the label isn't held "
              "per particle at all.\n")
    rows = []
    for (lab, pop), g in C.groupby(["label", "population"], sort=False):
        s = g[g.dictionary == "sae"]
        r = {"label": lab, "population": pop,
             "best SAE score": float((2 * s.auc_rank_dr - 1).abs().max())}
        if P is not None:
            p = P[(P.label == lab) & (P.population == pop)]
            i = (p.score - p.score_pool_q95).idxmax()
            r |= {"its random q95": float(p.loc[i, "score_pool_q95"]),
                  "passes (+0.05)": int(p.score_pass.sum()),
                  "best SAE lift": float(p.lift.max()),
                  "its random lift q95": float(p.loc[p.lift.idxmax(), "lift_pool_q95"])}
        if Dn is not None:
            q = Dn[(Dn.label == lab) & (Dn.population == pop)]
            if len(q):
                q = q.iloc[0]
                r["dense AUROC"] = (f"{q.auc_rank_dr:.3f} [{q.auc_rank_dr_lo:.3f}, "
                                    f"{q.auc_rank_dr_hi:.3f}]")
        rows.append(r)
    md.append(md_table(pd.DataFrame(rows)) + "\n")
    keys = list(C.groupby(["label", "population"], sort=False).groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(2.4 * len(keys), 2.6), layout="constrained",
                             sharey=True, squeeze=False)
    for ax, (lab, pop) in zip(axes[0], keys, strict=True):
        g = C[(C.label == lab) & (C.population == pop)]
        for dic, col in (("random", INK_2), ("sae", SERIES[2])):
            gg = g[g.dictionary.str.startswith(dic)]
            ax.errorbar(gg.token_freq, gg.auc_rank_dr,
                        yerr=[gg.auc_rank_dr - gg.auc_rank_dr_lo,
                              gg.auc_rank_dr_hi - gg.auc_rank_dr],
                        fmt="o", markersize=3, color=col, alpha=1 if dic == "sae" else 0.35,
                        linewidth=0.8, label="qualifying" if dic == "sae" else "random")
        if Dn is not None:
            q = Dn[(Dn.label == lab) & (Dn.population == pop)]
            if len(q):
                ax.axhline(float(q.auc_rank_dr.iloc[0]), color=SERIES[3], linestyle="--",
                           linewidth=1, label="dense")
        ax.axhline(0.5, color=INK_2, linewidth=0.8)
        ax.set_xscale("log")
        ax.set_title(f"{lab}, {pop}", fontsize=8)
    axes[0, 0].set_ylabel("AUROC (same rank and distance)")
    axes[0, 0].legend(fontsize=6)
    fig.supxlabel("firing rate")
    fig.savefig(d / "C_auroc.png")
    plt.close(fig)
    md.append("Figure: `tokens/C_auroc.png`.\n")


def section_control(run: Path, plt, md: list[str]) -> None:
    d = run / "control"
    C = pd.read_csv(d / "P_control.csv")
    md.append("## Positive control: simple particle properties\n")
    md.append("Before trusting a negative result, check what the tests *can* tell apart. The "
              "targets are simple properties of each particle that the model must carry: its "
              "momentum (log p_T), its share of the jet's momentum, its distance from the jet "
              "axis, its momentum rank, and its position (Δη, Δφ). Single-latent tests may be "
              "blind here: when the particles lie on a smooth low-dimensional surface, any "
              "sparse code, learned or random, covers it with local patches (\"tiling\"), so "
              "random latents also track these properties. The questions are therefore asked "
              "for the whole dictionary.\n")
    if (d / "P_dict.csv").exists():
        Dd = pd.read_csv(d / "P_dict.csv")
        t = pd.DataFrame({
            "property": Dd.property, "score": Dd.score.map({"abs_rho": "|ρ|", "eta": "η"}),
            "best SAE latent": [f"{v:.3f} (#{j})" for v, j in zip(Dd.sae_best,
                                                               Dd.sae_best_latent,
                                                               strict=True)],
            "best random: median [5–95%]": [
                f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in
                zip(Dd.random_best_median, Dd.random_best_q05, Dd.random_best_q95,
                    strict=True)],
            "draws where random ≥ SAE": Dd.share_draws_random_ge_sae,
            "beats random (+0.05)": Dd.beats_random.map({True: "yes", False: "no"})})
        md.append(f"**Best latent vs best random latent.** The best of the "
                  f"{int(Dd.n_qualifying.iloc[0])} qualifying SAE latents, against the best of "
                  "the same number of random latents that fire about as often (one per "
                  "qualifying latent, redrawn 1,000 times). *Beats random* = SAE value ≥ the "
                  "random 95th percentile + 0.05, the D1 margin.\n")
        md.append(md_table(t) + "\n")
    if (d / "P_ksparse.csv").exists():
        K = pd.read_csv(d / "P_ksparse.csv")
        m = K.groupby(["property", "feature_set", "k"]).r2.mean().reset_index()
        rows = []
        for p in dict.fromkeys(K.property):
            g = m[m.property == p]
            sae = g[g.feature_set == "sae_all"].set_index("k").r2
            rnd = g[g.feature_set.str.startswith("random")].groupby("k").r2.max()
            marg = (sae - rnd).loc[1:4]
            rows.append({"property": p, "SAE k=1": sae.get(1), "random k=1": rnd.get(1),
                         "SAE k=4": sae.get(4), "random k=4": rnd.get(4),
                         "SAE k=8": sae.get(8), "random k=8": rnd.get(8),
                         "dense": float(g[g.feature_set == "dense_ridge"].r2.iloc[0]),
                         "best margin k≤4": float(marg.max())})
        md.append("**A few latents together (particle-level k-sparse probe).** A linear fit "
                  "of the property from k latents of one dictionary, picked one at a time on "
                  "half the jets and scored (R²) on the other half; *random* = the best of the "
                  "3 random dictionaries; *dense* = a fit on the full 128-number activation. "
                  "*Best margin* = the largest SAE − random difference for k ≤ 4 (the D2 "
                  "bar is 0.05).\n")
        md.append(md_table(pd.DataFrame(rows)) + "\n")
    props = list(dict.fromkeys(C.property))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    for ax, sc in zip(axes, ("abs_rho", "eta"), strict=True):
        q = "rho_pool_q95" if sc == "abs_rho" else "eta_pool_q95"
        for i, p in enumerate(props):
            g = C[C.property == p]
            ax.scatter(np.full(len(g), i) + np.linspace(-0.2, 0.2, len(g)), g[sc] - g[q], s=6,
                       color=SERIES[2])
        ax.axhline(0.05, color=INK_2, linestyle="--", linewidth=1)
        ax.axhline(0, color=GRID)
        ax.set_xticks(range(len(props)), props, rotation=30, ha="right")
        ax.set_ylabel(f"{'|ρ|' if sc == 'abs_rho' else 'η'} − random q95")
    fig.savefig(d / "P_control.png")
    plt.close(fig)
    md.append("Figure: `control/P_control.png` (one dot per qualifying latent: its score minus "
              "the 95th percentile of its own random latents; a description of each latent, "
              "not a pass rate).\n")
    lt = pd.read_csv(d / "P_latents.csv")
    d1 = run / "jets" / "A_d1.csv"
    if d1.exists():
        M = d1_margins(pd.read_csv(d1))
        M = M[M.score == "rho"]
        b = M.loc[M.groupby("latent").deciding_margin.idxmax()]
        lt = lt.merge(pd.DataFrame({"latent": b.latent, "jet_property": b.observable,
                                    "jet_rho_top": b.top, "jet_bar_top": b.top_bar,
                                    "jet_rho_qcd": b.qcd, "jet_bar_qcd": b.qcd_bar,
                                    "jet_margin": b.deciding_margin}),
                      on="latent", how="left")
    lt = lt.sort_values("energy_share", ascending=False)
    lt.to_csv(run / "latent_table.csv", index=False, float_format="%.4f")
    md.append("## What each reliable latent responds to\n")
    md.append("One row per qualifying latent: how often it fires, its share of the SAE's total "
              "activation (\"energy\"), the particle property it tracks best relative to "
              "random latents, and the jet property it tracks best (matched |ρ| in top and "
              "QCD jets, each with its D1 bar). Descriptive only.\n")
    cols = ["latent", "freq", "energy_share", "token_property", "token_score", "token_value",
            "token_random_q95"] + [c for c in ("jet_property", "jet_rho_top", "jet_bar_top",
                                               "jet_rho_qcd", "jet_bar_qcd", "jet_margin")
                                    if c in lt]
    md.append(md_table(lt[cols]) + "\n")
    md.append("Full table: `latent_table.csv`.\n")


def section_d(d: Path, md: list[str]) -> None:
    V = pd.read_csv(d / "D_pca.csv")
    md.append("## D. The class token\n")
    md.append("The class token is the vector the model decides from. Its points lie on a "
              "curve, and the position along the curve is the model's score (the logit). "
              "Share of spread along each principal direction:\n")
    md.append(md_table(V[V.pc <= 4].pivot(index="site", columns="pc", values="explained")
                       .reset_index(), "{:.4f}") + "\n")
    if (d / "D_logit.csv").exists():
        Lg = pd.read_csv(d / "D_logit.csv").pivot(index="observable", columns="population",
                                                   values="rho").reset_index()
        md.append("Rank correlation of the logit (the coordinate along the curve) with each "
                  "property:\n")
        md.append(md_table(Lg) + "\n")
    if (d / "D_residual.csv").exists():
        R = pd.read_csv(d / "D_residual.csv")
        sh = R.groupby("site").residual_var_share_of_total.first()
        mx = R.assign(a=R.rho.abs()).groupby(["site", "population"]).a.max()
        md.append("Appendix check (descriptive only): after removing the curve, what is left "
                  "is " + ", ".join(f"{v:.2%} of the spread at {s}" for s, v in sh.items())
                  + "; the largest |ρ| of its first 4 directions with any property is "
                  + ", ".join(f"{v:.2f} ({s}, {p})" for (s, p), v in mx.items()) + ".\n")


def section_e(d: Path, md: list[str]) -> None:
    S = pd.read_csv(d / "E_summary.csv")
    chk = pd.read_csv(d / "E_check.csv")
    md.append("## E. Switching latents off (machinery test)\n")
    md.append("Each target latent (or group) is switched off or scaled, and the change in the "
              "model's score is compared with 20 control latents that fire about as often and "
              "about as strongly. Rank 1 = moved the score more than all 21; z = distance from "
              "the controls' average in units of their spread. `affected` = only jets where "
              "the latent fires. Targets were picked on the same jets, so this tests the "
              "machinery only. Latents recomputed inside the model match the exported ones on "
              f"{chk.frac_same_active_set.iloc[0]:.2%} of particles.\n")
    g = S[S.metric.isin(["mean_abs_dlogit", "mean_abs_dlogit_affected"])][
        ["target", "edit", "alpha", "metric", "target_value", "control_mean",
         "target_rank_by_abs", "z"]]
    md.append(md_table(g, "{:.4f}") + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    import matplotlib.pyplot as plt

    style()
    md = [f"# Atlas run `{run.name}`\n",
          "Written by `scripts/atlas_report.py`. Methods and caveats: `docs/ATLAS.md`; terms: "
          "`docs/CONCEPTS.md`. Discovery split only, so everything here is a candidate, not a "
          "result.\n",
          "**How to read it.** The main comparison is always SAE latents against *random "
          "latents*: directions picked at random and used exactly like the SAE's, with "
          "nothing learned. They show what any sparse code of the model's activations gets "
          "by chance. An SAE latent is interesting only if it clearly beats them.\n"]
    j = run / "jets"
    if (j / "candidates.csv").exists():
        section_d1(j, plt, md)
    if (j / "A_assoc.csv").exists():
        section_a(j, plt, md)
    if (j / "B_probe.csv").exists():
        section_b(j, plt, md)
    if (run / "tokens" / "C_auroc.csv").exists():
        section_c(run / "tokens", plt, md)
    if (run / "control" / "P_control.csv").exists():
        section_control(run, plt, md)
    if (run / "cls" / "D_pca.csv").exists():
        section_d(run / "cls", md)
    if (run / "ablation" / "E_summary.csv").exists():
        section_e(run / "ablation", md)
    (run / "summary.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(f"wrote {run / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
