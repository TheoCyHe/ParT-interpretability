"""Cross-site tables for the discovery report (DECISIONS.md, Nov 26): gathers what each site's
atlas run wrote (atlas_jets.py, atlas_tokens.py, atlas_control.py, atlas_report.py) into one
folder. Rule D1 is reported per property (best latents against their bar), never as a pass
rate (CLAUDE.md, "Writing for people").

Usage: python scripts/discovery_tables.py --runs L0=results/atlas/part_seed0/job1 \
           L1=... [--cls results/atlas/part_seed0/jobN] --out results/atlas/part_seed0/discovery

Writes: candidates.csv, d1_best.csv (per site × property × score: the best three latents and
their deciding margins), B_verdict.csv, C_summary.csv, P_dict.csv, P_ksparse.csv
(mean R² at k = 1, 2, 4, 8 and dense), latent_table.csv, dense_mass.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_report import d1_margins  # noqa: E402

from jetsae.d1 import candidate_table  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="SITE=run_dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    acc: dict[str, list[pd.DataFrame]] = {}

    def add(name, df, site):
        acc.setdefault(name, []).append(df.assign(site=site))

    for item in args.runs:
        site, run = item.split("=", 1)
        run = Path(run)
        j, t, c = run / "jets", run / "tokens", run / "control"
        if (j / "A_d1.csv").exists():
            add("candidates", candidate_table(pd.read_csv(j / "A_d1.csv"), site)
                .drop(columns="site"), site)        # full spec (Nov 27, item 3)
        if (j / "A_d1.csv").exists():
            M = d1_margins(pd.read_csv(j / "A_d1.csv"))
            best = (M.sort_values("deciding_margin", ascending=False)
                    .groupby(["observable", "score"]).head(3))
            add("d1_best", best, site)
        if (j / "B_verdict.csv").exists():
            add("B_verdict", pd.read_csv(j / "B_verdict.csv"), site)
        if (j / "B_probe.csv").exists():
            B = pd.read_csv(j / "B_probe.csv")
            raw = B[(B["transform"] == "raw") & (B.feature_set == "dense_ridge")]
            add("dense_mass", raw.groupby("population").r2.mean().reset_index(), site)
        if (t / "C_pool.csv").exists():
            P = pd.read_csv(t / "C_pool.csv")
            P["margin"] = P.score - P.score_pool_q95
            best = P.sort_values("margin", ascending=False).groupby(["label", "population"]).head(1)
            if (t / "C_dense.csv").exists():
                D = pd.read_csv(t / "C_dense.csv")
                keep = [x for x in ("label", "population", "auc_rank_dr", "auc_rank_dr_lo",
                                    "auc_rank_dr_hi") if x in D]
                best = best.merge(D[keep].rename(columns={"auc_rank_dr": "dense_auc",
                                                         "auc_rank_dr_lo": "dense_auc_lo",
                                                         "auc_rank_dr_hi": "dense_auc_hi"}),
                                  on=["label", "population"], how="left")
            add("C_summary", best, site)
        if (c / "P_dict.csv").exists():
            add("P_dict", pd.read_csv(c / "P_dict.csv").drop(columns="site"), site)
        if (c / "P_ksparse.csv").exists():
            K = pd.read_csv(c / "P_ksparse.csv")
            m = K.groupby(["property", "feature_set", "k"]).r2.mean().reset_index()
            m = m[m.k.isin([1, 2, 4, 8]) | (m.feature_set == "dense_ridge")]
            add("P_ksparse", m, site)
        if (run / "latent_table.csv").exists():
            add("latent_table", pd.read_csv(run / "latent_table.csv"), site)
    for name, parts in acc.items():
        df = pd.concat(parts, ignore_index=True)
        df = df[["site"] + [x for x in df.columns if x != "site"]]
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
        print(f"{name}: {len(df)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
