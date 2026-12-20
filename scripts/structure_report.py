"""Cross-site tables for the Nov 27 "after the follow-ups" work (fs4 group structure, coverage
curves, rotation check): gathers the per-site outputs of latent_structure.py and coverage.py.

Usage: python scripts/structure_report.py --runs L0=job34918811 L1=job34916143 ... \
           --out results/atlas/part_seed0/discovery

Writes: structure_fs4_groups.csv (every fs4 group: SAE, random dictionaries, random-weight
ParT), structure_class_counts.csv, coverage_k90_all.csv, coverage_summary.csv (median gaps
between bases at k = 1, 4, 8, 16), kurtosis_summary.csv, rotation_alignment.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True,
                    help="SITE=jobNNN (same id for both models)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)
    out = Path(args.out)
    w = {"index": False, "float_format": "%.4f"}
    base = Path("results/atlas")

    G = pd.concat([pd.read_csv(base / pr / j / "structure" / "fs4_groups.csv")
                   for j in runs.values() for pr in ("part_seed0", "part_random_s0")],
                  ignore_index=True)
    G["baseline"] = np.where(G.part_run == "part_random_s0", "random-weight ParT SAE",
                             np.where(G.dictionary == "sae", "SAE", "random dictionaries"))
    G.to_csv(out / "structure_fs4_groups.csv", **w)
    cc = G.groupby(["baseline", "class"]).size().unstack(fill_value=0)
    cc["push_pull_share_L1_L4"] = G[G.site != "L0"].groupby("baseline")["class"].apply(
        lambda c: (c == "push-pull").mean())
    cc.reset_index().to_csv(out / "structure_class_counts.csv", **w)

    K = pd.concat([pd.read_csv(base / "part_seed0" / j / "coverage" / "coverage_k90.csv")
                   for j in runs.values()], ignore_index=True)
    K.to_csv(out / "coverage_k90_all.csv", **w)
    C = pd.concat([pd.read_csv(base / "part_seed0" / j / "coverage" / "coverage_curves.csv")
                   for j in runs.values()], ignore_index=True)
    m = C.groupby(["site", "quantity", "population", "feature_set", "k"]).r2.mean().reset_index()
    m["fs"] = (m.feature_set.str.replace(r"random_s\d_3", "random3", regex=True)
               .str.replace(r"rotated\d_3", "rotated3", regex=True))
    v = m[m.k.isin([1, 2, 4, 8, 16])].groupby(["site", "quantity", "population", "fs", "k"]
                                               ).r2.mean().unstack("fs")
    pairs = {"raw3_minus_rotated3": ("raw3", "rotated3"), "raw3_minus_sae3": ("raw3", "sae3"),
             "pca3_minus_sae3": ("pca3", "sae3"), "raw3_minus_pca3": ("raw3", "pca3"),
             "sae3_minus_random3": ("sae3", "random3"), "raw4_minus_raw3": ("raw4", "raw3"),
             "pca4_minus_pca3": ("pca4", "pca3")}
    for k_, (a, b) in pairs.items():
        v[k_] = v[a] - v[b]
    s = v.groupby(["site", "k"])[list(pairs)].median()
    s["raw3_beats_rotated3_share"] = (v["raw3_minus_rotated3"] > 0).groupby(
        level=["site", "k"]).mean()
    s.reset_index().to_csv(out / "coverage_summary.csv", **w)

    Kt = pd.concat([pd.read_csv(base / "part_seed0" / j / "coverage" / "kurtosis.csv")
                    for j in runs.values()], ignore_index=True)
    Kt["basis"] = Kt.basis.str.replace(r"rotated\d", "rotated", regex=True)
    Kt.groupby(["site", "basis"]).excess_kurtosis.agg(
        median="median", q90=lambda x: x.quantile(0.9), max="max",
        n_above_5=lambda x: int((x > 5).sum())).reset_index().to_csv(
        out / "kurtosis_summary.csv", **w)
    R = pd.concat([pd.read_csv(base / "part_seed0" / j / "coverage" / "rotation.csv")
                   for j in runs.values()], ignore_index=True)
    R["basis"] = R.basis.str.replace(r"rotated\d", "rotated", regex=True)
    R.groupby(["site", "basis"])[["pattern_share_on_picked", "pattern_share_top4_possible"]
                                 ].median().reset_index().to_csv(
        out / "rotation_alignment.csv", **w)
    print(cc.to_string())
    print(f"wrote tables to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
