"""Tables for the B4 follow-ups (Dec 2, 2026; discovery only).

F1: attribution vs real switch-off over the top 50 / top 100 latents by real |mean Δscore|, per
    site (L3, L4), class and half (A: Freeze 3 check scans, job 35399959; B: job 35474371).
F2 / F3: summaries of scripts/b4_followups.py's run (if --followups is given).

Usage: python scripts/b4_followup_tables.py --attr <b4_attr run> --effects <b4_effects run>
           [--followups <b4_followups run>] [--sweep <sweep run>] --out <dir>
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B4")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from jetsae.rq3 import percentile_of  # noqa: E402
from jetsae.rq3_freeze3 import p_value  # noqa: E402

LINK = {"top": "shrink_tau32_top", "qcd": "shrink_mass_qcd"}


def f1(attr: pd.DataFrame, scans: dict) -> pd.DataFrame:
    rows = []
    for half, scan in scans.items():
        a_half = attr[attr.half == half]
        for site, sg in scan.groupby("site"):
            for c in ("top", "qcd"):
                a = a_half[(a_half.key == site) & (a_half["class"] == c)].set_index("latent")
                s = sg.set_index("latent")
                j = s.index.intersection(a.index)
                real = s.loc[j, f"dmean_{c}"]
                pred = -a.loc[j, "mean_attr"]
                order = real.abs().sort_values(ascending=False).index
                for n in (50, 100, len(j)):
                    k = order[:n]
                    rows.append({"half": half, "site": site, "class": c,
                                 "top_n": n if n < len(j) else "all", "n": len(k),
                                 "spearman_signed": float(spearmanr(pred[k], real[k]).statistic),
                                 "spearman_abs": float(spearmanr(pred[k].abs(),
                                                                 real[k].abs()).statistic)})
    return pd.DataFrame(rows)


def vs(target: float, ctrl: np.ndarray) -> dict:
    return {"pct": percentile_of(target, ctrl), "p": p_value(target, ctrl),
            "ctrl_median": float(np.median(ctrl)), "ctrl_q95": float(np.percentile(ctrl, 95)),
            "ctrl_max": float(np.max(ctrl))}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--attr", required=True)
    ap.add_argument("--effects", required=True)
    ap.add_argument("--half-a-scans", default="results/rq3/part_seed0/discovery/job35399959")
    ap.add_argument("--followups", default=None)
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    attr = pd.read_csv(Path(args.attr) / "attr_latents.csv.gz").query("model == 'part_seed0'")
    rd = lambda d: pd.concat([pd.read_csv(Path(d) / f"scan_{s}.csv") for s in ("L3", "L4")])  # noqa: E731
    t1 = f1(attr, {"A": rd(args.half_a_scans), "B": rd(args.effects)})
    t1.to_csv(out / "f1_attribution_top_n.csv", index=False, float_format="%.4f")
    print("## F1\n" + t1.to_string(index=False))

    if args.followups:
        F = Path(args.followups)
        r = pd.read_csv(F / "runs.csv.gz")
        # F2: per unit of edit size against the existing rate-matched controls, and against the
        # new rate-and-size-matched controls
        e = pd.read_csv(Path(args.effects) / "runs.csv.gz")
        cu = e[(e.step == "curves") & (e.site == "L4") & (e.cls == "qcd")]
        rows = []
        for name, n in (("pair", 2), ("top5", 5), ("top20", 20)):
            f2 = r[(r.step == "f2") & (r.id == name)]
            t = f2[f2.role == "target"].iloc[0]
            groups = {"rate_matched (existing, 100)": cu[(cu.n == n) & (cu.role == "control")],
                      "rate_and_size_matched (new, 100)": f2[f2.role == "control_size_matched"]}
            for gname, c in groups.items():
                for m, tv, cv in (
                        ("shrink_mass_qcd", t.shrink_mass_qcd, c.shrink_mass_qcd.to_numpy()),
                        ("shrink_per_size", t.shrink_mass_qcd / t.size_qcd,
                         (c.shrink_mass_qcd / c.size_qcd).to_numpy()),
                        ("dmean_qcd", t.dmean_qcd, c.dmean_qcd.to_numpy()),
                        ("size_qcd", t.size_qcd, c.size_qcd.to_numpy())):
                    rows.append({"set": name, "controls": gname, "measure": m, "target": tv,
                                 **vs(tv, cv)})
        t2 = pd.DataFrame(rows)
        t2.to_csv(out / "f2_size_matched.csv", index=False, float_format="%.5g")
        print("\n## F2\n" + t2.to_string(index=False))
        # F3: real family vs random families
        f3 = r[r.step == "f3"].copy()
        f3["link_shrink"] = [row[LINK[row.cls]] for _, row in f3.iterrows()]
        f3["edit_size"] = [row[f"size_{row.cls}"] for _, row in f3.iterrows()]
        f3["dmean"] = [row[f"dmean_{row.cls}"] for _, row in f3.iterrows()]
        f3["shrink_per_size"] = f3.link_shrink / f3.edit_size
        rows = []
        for (site, seed, cls, t), g in f3.groupby(["site", "seed", "cls", "t"], sort=False):
            real = g[g.role == "real"].iloc[0]
            rnd = g[g.role == "random"]
            row = {"site": site, "seed": int(seed), "class": cls, "t": t,
                   "n_random": len(rnd), "real_n_latents": int(real.n_latents),
                   "random_n_latents_median": float(rnd.n_latents.median()),
                   "random_n_latents_range":
                       f"{int(rnd.n_latents.min())}-{int(rnd.n_latents.max())}"}
            for m in ("span_share", "pattern_var_share", "edit_size", "dmean", "link_shrink",
                      "shrink_per_size"):
                row[f"real_{m}"] = real[m]
                row[f"random_{m}_median"] = float(rnd[m].median())
                row[f"random_{m}_max"] = float(rnd[m].max())
                row[f"{m}_pct"] = percentile_of(real[m], rnd[m].to_numpy())
            rows.append(row)
        t3 = pd.DataFrame(rows)
        t3.to_csv(out / "f3_families.csv", index=False, float_format="%.5g")
        print("\n## F3\n" + t3.T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
