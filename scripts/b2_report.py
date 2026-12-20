"""Tables for B2.md from a b2 run directory (scripts/b2_active_subspace.py): erasure targets
against their controls (percentile, p = (1 + #controls ≥ target) / (n + 1)), plus the key rows of
the spectra, stability and alignment tables.

Usage: python scripts/b2_report.py --run results/bottomup/part_seed0/discovery/b2/<run-id>
Writes <run>/tables/erasure_summary.csv and prints markdown tables to stdout.
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B2")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jetsae.rq3 import percentile_of  # noqa: E402
from jetsae.rq3_freeze3 import p_value  # noqa: E402

OUTCOMES = {"top": ["dabs_top", "shrink_tau32_top"], "qcd": ["dabs_qcd", "shrink_mass_qcd"]}
COMMON = ["d_auc", "dmean_top", "dmean_qcd", "shrink_mass_top", "shrink_tau32_qcd"]


def erasure_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in runs.groupby("id", sort=False):
        t = g[g.role == "target"].iloc[0]
        c = g[g.role == "control"]
        pop = t.get("pop")
        r = {"id": rid, "arm": t.arm, "pop": pop, "rank": t.get("rank"),
             "center": t.get("center"), "spread": t.get("spread"), "n_controls": len(c),
             "size_top": t.size_top, "size_qcd": t.size_qcd}
        for o in OUTCOMES.get(pop, []) + COMMON + [x for p in OUTCOMES for x in OUTCOMES[p]]:
            if o in r:
                continue
            r[o] = t[o]
            if len(c):
                ctrl = c[o].to_numpy()
                r[f"{o}:ctrl_mean"] = float(np.mean(ctrl))
                r[f"{o}:ctrl_q95"] = float(np.percentile(ctrl, 95))
                r[f"{o}:ctrl_max"] = float(np.max(ctrl))
                r[f"{o}:pct"] = percentile_of(t[o], ctrl)
                r[f"{o}:p"] = p_value(t[o], ctrl)
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    tdir = run / "tables"
    tdir.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 80)

    spec = pd.read_csv(run / "spectra.csv")
    print("## spectra (top 10 shares, primary and variants)")
    for (m, s, mat, pop), g in spec.groupby(["model", "scale", "matrix", "pop"]):
        g = g.sort_values("i").head(10)
        print(f"{m} {s} {mat} {pop}: k={g.k_rule.iloc[0]} shares "
              + " ".join(f"{x:.3f}" for x in g.share) + " | cum "
              + " ".join(f"{x:.2f}" for x in g.cum_share) + " | spread "
              + " ".join(f"{x:.3f}" for x in g.spread_share))
    st = pd.read_csv(run / "stability.csv")
    print("\n## stability (natural Cp)")
    print(st[(st.scale == "natural") & (st.matrix == "Cp")].to_string(index=False))
    if (run / "runs.csv.gz").exists():
        es = erasure_summary(pd.read_csv(run / "runs.csv.gz"))
        es.to_csv(tdir / "erasure_summary.csv", index=False, float_format="%.5g")
        cols = ["id", "arm", "spread", "n_controls", "dabs_top", "dabs_top:pct", "dabs_qcd",
                "dabs_qcd:pct", "shrink_tau32_top", "shrink_tau32_top:pct",
                "shrink_tau32_top:ctrl_max", "shrink_mass_qcd", "shrink_mass_qcd:pct",
                "shrink_mass_qcd:ctrl_max", "d_auc", "d_auc:pct", "d_auc:ctrl_max"]
        print("\n## erasures (half B)")
        print(es[[c for c in cols if c in es.columns]].to_string(index=False))
    al = pd.read_csv(run / "alignment.csv")
    print("\n## alignment, primary (natural Cp), per direction: best |cos| / norm fraction")
    pr = al[(al.scale == "natural") & (al.matrix == "Cp") & (al["pop"].isin(["top", "qcd"]))]
    for (pop, d), g in pr[pr.direction != "span"].groupby(["pop", "direction"]):
        a = g[g.measure == "abs_cos"].assign(v=lambda x: x.value.astype(float)).nlargest(5, "v")
        b = g[g.measure == "norm_frac_in_span"].assign(
            v=lambda x: x.value.astype(float)).nlargest(4, "v")
        print(f"{pop} d{d}: " + "; ".join(f"{r.target} {r.v:.3f}" for r in a.itertuples())
              + " || spans: " + "; ".join(f"{r.target} {r.v:.3f}" for r in b.itertuples()))
    sp = pr[(pr.direction == "span") & (pr.target.str.startswith(("pca", "fs4:tau32:top",
                                                                    "fs4:mass:qcd")))]
    print(sp[["pop", "target", "value"]].to_string(index=False))
    if (run / "regress.csv").exists():
        rg = pd.read_csv(run / "regress.csv")
        print("\n## regressions on the 18 observables (half B, held out)")
        print(rg[["target", "class", "r2_observables", "leftover_top"]].to_string(index=False))
    rp = run / "random_part"
    if (rp / "spectra.csv").exists():
        rs = pd.read_csv(rp / "spectra.csv")
        print("\n## random ParT spectra (natural Cp)")
        for pop, g in rs[(rs.scale == "natural") & (rs.matrix == "Cp")].groupby("pop"):
            g = g.sort_values("i").head(10)
            print(f"{pop}: k={g.k_rule.iloc[0]} shares " + " ".join(f"{x:.3f}" for x in g.share))
    return 0


if __name__ == "__main__":
    sys.exit(main())
