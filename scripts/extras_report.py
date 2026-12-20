"""Cross-site tables for the Nov 26 discovery analyses (DECISIONS.md, "framing and Freeze 2/3
direction", item C): gathers the per-site outputs of discovery_baselines.py and subspaces.py,
the random-weight ParT control's atlas runs, and the trained model's site runs (for the
comparison) into small tables.

Usage: python scripts/extras_report.py --extras L0=results/atlas/part_seed0/jobA ... \
           --random L0=results/atlas/part_random_s0/jobB ... \
           --trained L0=results/atlas/part_seed0/job34800211 ... \
           --out results/atlas/part_seed0/discovery

Writes into --out: baselines_kcurves.csv, baselines_k4.csv, floors.csv, mass_control.csv,
subspaces_groups.csv, subspaces_tokens.csv, subspaces_crossseed.csv, subspaces_inside.csv,
random_part_rq1.csv, random_part_d2.csv, random_part_dense.csv, random_part_d1null.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse(items):
    return {k: Path(v) for k, v in (i.split("=", 1) for i in items or [])}


def cat(runs: dict, rel: str, **kw) -> pd.DataFrame:
    parts = []
    for site, d in runs.items():
        f = d / rel
        if f.exists():
            df = pd.read_csv(f, **kw)
            df["site"] = site
            df["job"] = d.name
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def d2_from_probe(B: pd.DataFrame) -> pd.DataFrame:
    """Rule D2 from B_probe.csv: per site, observable, population: the largest (SAE − best
    random dictionary) mean R² at k ≤ 4, with the SAE's and dense R² for context."""
    B = B[B["transform"] == "normal_scores"]
    m = B.groupby(["site", "observable", "population", "feature_set", "k"]).r2.mean().reset_index()
    rows = []
    for (site, o, p), g in m.groupby(["site", "observable", "population"]):
        piv = g.pivot(index="k", columns="feature_set", values="r2")
        rnd = piv[[c for c in piv if c.startswith("random_s")]].max(axis=1)
        marg = (piv["sae_all"] - rnd).loc[1:4]
        dense = g[g.feature_set == "dense_ridge"].r2.mean()
        rows.append({"site": site, "observable": o, "population": p,
                     "sae_k1": piv["sae_all"].get(1), "sae_k4": piv["sae_all"].get(4),
                     "best_random_k4": rnd.get(4), "max_margin_k_le_4": marg.max(),
                     "best_k": int(marg.idxmax()), "d2_pass": bool(marg.max() >= 0.05),
                     "dense_r2": dense})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extras", nargs="*", default=[])
    ap.add_argument("--random", nargs="*", default=[])
    ap.add_argument("--trained", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ex, rnd, trn = parse(args.extras), parse(args.random), parse(args.trained)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w = {"index": False, "float_format": "%.4f"}

    K = cat(ex, "extras/C2_kcurves.csv")
    if len(K):
        g = K.groupby(["site", "quantity", "population", "feature_set", "k"]).r2
        A = g.agg(["mean", "std"]).reset_index().rename(columns={"mean": "r2", "std": "r2_sd"})
        A.to_csv(out / "baselines_kcurves.csv", **w)
        rows = []
        for (site, q, p), h in A.groupby(["site", "quantity", "population"]):
            v = h.set_index(["feature_set", "k"]).r2
            r = {"site": site, "quantity": q, "population": p, "dense": v.get(("dense_ridge", 128))}
            for k in (1, 4, 8):
                r[f"sae_k{k}"] = v.get(("sae", k))
                r[f"random_best_k{k}"] = max(v.get((f"random_s{s}", k), np.nan) for s in (1, 2, 3))
                r[f"pca_k{k}"] = v.get(("pca", k))
                r[f"raw_k{k}"] = v.get(("raw", k))
            r["winner_k4"] = max(("sae", "random_best", "pca", "raw"),
                                 key=lambda s, r=r: -np.inf if pd.isna(r[f"{s}_k4"])
                                 else r[f"{s}_k4"])
            rows.append(r)
        pd.DataFrame(rows).to_csv(out / "baselines_k4.csv", **w)

    F = cat(ex, "extras/C5_floors.csv")
    if len(F):
        F.groupby(["site", "quantity", "population", "row"]).r2.agg(["mean", "std"]).reset_index(
        ).rename(columns={"mean": "r2", "std": "r2_sd"}).to_csv(out / "floors.csv", **w)
    C = cat(ex, "extras/C4_mass_control.csv")
    if len(C):
        C.to_csv(out / "mass_control.csv", **w)

    G = cat(ex, "subspaces/S1b_groups.csv")
    if len(G):
        G["margin_vs_random_selected_q95"] = G.group_test_r2 - G.random_selected_q95
        G["margin_vs_pca"] = G.group_test_r2 - G.pca_same_rank_test_r2
        G["margin_vs_single"] = G.group_test_r2 - G.single_test_r2
        G.to_csv(out / "subspaces_groups.csv", **w)
    T = cat(ex, "subspaces/S1b_tokens.csv")
    if len(T):
        T.to_csv(out / "subspaces_tokens.csv", **w)
    X = cat(ex, "subspaces/S1a_crossseed.csv")
    if len(X):
        seeds = X[X.seed_pair.str.startswith("s0-")]
        agg = seeds.groupby(["site", "quantity", "population", "method"]).agg(
            overlap=("overlap", "mean"),
            random_median=("random_unselected_overlap_median", "mean"),
            random_q95=("random_unselected_overlap_q95", "mean"),
            var_kept=("var_kept_s0_in_other", "mean"),
            test_r2_s0=("test_r2_s0", "first"), test_r2_other=("test_r2_other", "mean"),
            abs_cos_best=("abs_cos_best", "mean"), nn_cos=("nn_cos_s0_best_in_other", "mean"),
            nn_cos_random_median=("nn_cos_random_latent_median", "mean")).reset_index()
        rd = X[X.seed_pair == "random dictionaries"][["site", "quantity", "population", "method",
                                                      "overlap"]].rename(
            columns={"overlap": "random_dictionaries_overlap"})
        agg = agg.merge(rd, on=["site", "quantity", "population", "method"], how="left")
        agg["above_random_q95"] = agg.overlap > agg.random_q95
        agg.to_csv(out / "subspaces_crossseed.csv", **w)
    D = cat(ex, "subspaces/S1d_groups.csv")
    if len(D):
        D.to_csv(out / "subspaces_inside.csv", **w)

    if rnd:
        Br = d2_from_probe(cat(rnd, "jets/B_probe.csv"))
        Bt = d2_from_probe(cat(trn, "jets/B_probe.csv")) if trn else pd.DataFrame()
        key = ["site", "observable", "population"]
        if len(Bt):
            Bm = Br.merge(Bt, on=key, suffixes=("_random_part", "_trained"))
        else:
            Bm = Br
        Bm.to_csv(out / "random_part_d2.csv", **w)
        dense = Bm[key + [c for c in Bm if c.startswith("dense_r2")]]
        dense.to_csv(out / "random_part_dense.csv", **w)
        S = cat(rnd, "d1null/site_summary.csv")
        S.to_csv(out / "random_part_d1null.csv", **w)
        Ct = cat(trn, "jets/candidates.csv") if trn else pd.DataFrame()
        Cr = cat(rnd, "jets/candidates.csv")
        Q = cat(rnd, "jets/A_d1.csv")
        rows = []
        for site in rnd:
            s = S[S.site == site] if len(S) else S
            rows.append({"site": site,
                         "n_qualifying_random_part": int(Q[Q.site == site].latent.nunique())
                         if len(Q) else np.nan,
                         "d1_pairs_random_part": int((Cr.site == site).sum()) if len(Cr) else 0,
                         "d1_chance_mean_random_part": float(s.chance_pairs_mean.iloc[0])
                         if len(s) else np.nan,
                         "d1_pairs_trained": int((Ct.site == site).sum()) if len(Ct) else np.nan,
                         "d1_max_margin_random_part": float(s.real_max_margin.iloc[0])
                         if len(s) else np.nan})
        pd.DataFrame(rows).to_csv(out / "random_part_rq1.csv", **w)
    print(f"wrote tables to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
