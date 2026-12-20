"""Collect the RQ3 pilot runs ("discovery pilot") into cross-arm tables and one figure in
results/atlas/<part_run>/discovery/ (scripts/rq3_pilot.py writes the per-job folders).

Usage: python scripts/rq3_pilot_report.py --config configs/rq3/pilot_report.yaml

Outputs (prefix rq3_pilot_):
  summary.csv  every target vs its controls (all jobs; scripts/rq3_pilot.py:summarize)
  targets.csv  every target / comparison edit with its outcomes (and baseline)
  checks.csv   manipulation checks: baseline, targets, and the mean over checked controls
  scan_top.csv arm 7's top latents;  scan.csv  arm 7, every latent
  effects.png  mean |Δscore| per class: each target against its controls (span targets:
               the rate-matched SAE-group spans; random spans are in summary.csv)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.plotting import INK_2, SERIES, style
from jetsae.provenance import load_config


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = Path("results/atlas") / cfg["part_run"]
    out = base / "discovery"
    runs, summ, checks = [], [], []
    for entry in cfg["jobs"]:
        # an entry is a job folder, or {job, arms} to take only some arms from that job
        job, arms = (entry, None) if isinstance(entry, str) else (entry["job"], entry["arms"])
        def keep(df, arms=arms):
            return df if arms is None else df[df.arm.isin([*arms, "baseline"])]

        d = base / job / "rq3_pilot"
        r = keep(pd.read_csv(d / "runs.csv"))
        r.insert(0, "job", job)
        runs.append(r)
        s = keep(pd.read_csv(d / "summary.csv"))
        s.insert(0, "job", job)
        summ.append(s)
        if (d / "checks.csv").exists():
            c = keep(pd.read_csv(d / "checks.csv"))
            c.insert(0, "job", job)
            checks.append(c)
        for f in ("scan.csv", "scan_top.csv"):
            if (arms is None or "scan" in arms) and (d / f).exists():
                pd.read_csv(d / f).to_csv(out / f"rq3_pilot_{f}", index=False)
    R = pd.concat(runs, ignore_index=True)
    # the baseline row appears once per job; keep one
    R = R[~((R.arm == "baseline") & R.duplicated(["arm"]))]
    # Post hoc (added after reading jobs 34946250-1): latent switch-offs are matched on firing
    # rate and strength over both classes, not on edit size within a class, so also compare
    # the score change per unit of edit size (L4 edits; size = relative RMS change).
    extra = []
    for (arm, variant), g in R[R.arm.isin(["single", "group"])].groupby(["arm", "variant"],
                                                                          sort=False):
        t, c = g[g.role == "target"].iloc[0], g[g.role == "control"]
        for cname in ("top", "qcd"):
            if t[f"size_{cname}"] <= 0:
                continue
            ok = c[f"size_{cname}"] > 0
            cv = (c[f"dabs_{cname}"] / c[f"size_{cname}"])[ok].to_numpy()
            tv = t[f"dabs_{cname}"] / t[f"size_{cname}"]
            extra.append({"job": t.job, "arm": arm, "variant": variant,
                          "family": c.family.iloc[0], "metric": f"dabs_{cname}_per_size",
                          "compare": "value", "target": tv, "n_controls": len(cv),
                          "control_mean": cv.mean(), "control_q05": np.quantile(cv, 0.05),
                          "control_q95": np.quantile(cv, 0.95),
                          "target_percentile": 100 * ((cv < tv).mean() + 0.5 * (cv == tv).mean()),
                          "comparison": "post hoc"})
    pd.concat(summ + [pd.DataFrame(extra)], ignore_index=True).to_csv(
        out / "rq3_pilot_summary.csv", index=False, float_format="%.5g")
    T = R[R.role.isin(["baseline", "target", "comparison"])].dropna(axis=1, how="all")
    T.to_csv(out / "rq3_pilot_targets.csv", index=False, float_format="%.5g")
    C = pd.concat(checks, ignore_index=True)
    C = C[~((C.arm == "baseline") & C.duplicated(["arm", "class", "property"]))]
    ctrl = C[C.role.str.startswith("control")]
    keys = ["arm", "variant", "class", "property", "erased"]
    pcols = [c for c in ("linear_jetmean", "linear_particle", "mlp_jetmean_max", "mlp_jetmean",
                         "mlp_jetmax") if c in C]
    cm = ctrl.groupby(keys, sort=False)[pcols].mean().reset_index()
    cm["role"] = "controls (mean)"
    cm["n"] = ctrl.groupby(keys, sort=False).size().to_numpy()
    C2 = pd.concat([C[~C.role.str.startswith("control")].drop(columns=["job", "family"]), cm],
                   ignore_index=True)
    C2.to_csv(out / "rq3_pilot_checks.csv", index=False, float_format="%.4g")

    import matplotlib.pyplot as plt

    style()
    tg = R[R.role == "target"]
    labels = [f"{a}: {v}" for a, v in zip(tg.arm, tg.variant, strict=True)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(tg) + 1.4), sharey=True,
                             layout="constrained")
    rng = np.random.default_rng(0)
    for ax, cname, color in ((axes[0], "top", SERIES[1]), (axes[1], "qcd", SERIES[0])):
        col = f"dabs_{cname}"
        for i, (_, t) in enumerate(tg.iterrows()):
            c = R[(R.arm == t.arm) & (R.role == "control")
                  & (R.variant == t.variant)][col].to_numpy()   # span: SAE-group controls
            c = np.maximum(c, 1e-5)
            ax.scatter(c, i + rng.uniform(-0.25, 0.25, len(c)), s=5, color=INK_2, alpha=0.35,
                       linewidths=0)
            ax.scatter([max(t[col], 1e-5)], [i], s=36, color=color, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel(f"mean |Δscore|, {'top' if cname == 'top' else 'QCD'} jets")
    axes[0].set_yticks(range(len(tg)), labels)
    axes[1].tick_params(labelleft=False)
    axes[0].invert_yaxis()
    axes[0].set_title("discovery pilot: target (colored) vs its controls (grey)", loc="left")
    fig.savefig(out / "rq3_pilot_effects.png", dpi=150)
    plt.close(fig)
    print(f"{len(R)} edits from {len(cfg['jobs'])} jobs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
