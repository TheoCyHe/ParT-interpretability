"""Collect a sweep's per-site CSVs into tables and fidelity-vs-sparsity frontier plots.

Usage: python scripts/sweep_report.py results/sae/part_seed0/sweep/job<ID>

Writes <dir>/report/: sweep_all.csv, tables.md (one table per site: every SAE's ΔAUC, ΔCE,
mean |Δlogit|, held-out FVU, dead fraction, L0) and frontier.png (per site: ΔAUC, ΔCE and
FVU against k, one line per expansion). Label-free metrics only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.model import SITES
from jetsae.plotting import INK_2, SERIES, style

COLS = ["k", "expansion", "n_latents", "d_auc", "d_ce", "mean_abs_dlogit", "heldout_fvu",
        "heldout_dead_frac", "heldout_l0", "auc_spliced"]
HEAD = ["k", "exp.", "latents", "ΔAUC", "ΔCE", "mean abs Δlogit", "FVU", "dead", "L0",
        "spliced AUC"]
SEED_SD = 0.00048   # ParT test-AUC SD over 5 seeds (results/part/seeds_summary.md)


def fmt(c: str, v) -> str:
    if c in ("k", "expansion", "n_latents"):
        return str(int(v))
    if c in ("d_auc",):
        return f"{v:+.5f}"
    if c in ("d_ce",):
        return f"{v:+.4f}"
    if c == "auc_spliced":
        return f"{v:.5f}"
    if c == "heldout_l0":
        return f"{v:.1f}"
    return f"{v:.4f}" if c != "heldout_dead_frac" else f"{v:.3f}"


def tables(df: pd.DataFrame) -> str:
    out = []
    for site in [s for s in SITES if s in set(df["site"])]:
        g = df[df["site"] == site].sort_values(["k", "expansion"])
        base = g["auc_orig"].iloc[0]
        out += [f"### {site} (unspliced AUC {base:.5f})", "",
                "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
        out += ["| " + " | ".join(fmt(c, r[c]) for c in COLS) + " |" for _, r in g.iterrows()]
        out.append("")
    return "\n".join(out)


def frontier(df: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    style()
    sites = [s for s in SITES if s in set(df["site"])]
    metrics = [("d_auc", "ΔAUC (orig − spliced)"), ("d_ce", "ΔCE [nats/jet]"),
               ("heldout_fvu", "held-out FVU")]
    fig, axes = plt.subplots(len(metrics), len(sites), figsize=(2.3 * len(sites), 6.6),
                             layout="constrained", squeeze=False)
    exps = sorted(df["expansion"].unique())
    for j, site in enumerate(sites):
        g = df[df["site"] == site]
        for i, (m, label) in enumerate(metrics):
            ax = axes[i, j]
            for e_i, e in enumerate(exps):
                h = g[g["expansion"] == e].sort_values("k")
                ax.plot(h["k"], h[m], color=SERIES[e_i], marker="o", markersize=4,
                        linewidth=1.6, label=f"×{e}")
            if m == "d_auc":
                ax.axhspan(-SEED_SD, SEED_SD, color=INK_2, alpha=0.12, linewidth=0)
                ax.axhline(0, color=INK_2, linewidth=0.8)
            if m == "heldout_fvu":
                ax.set_yscale("log")
            ax.set_xscale("log", base=2)
            ax.set_xticks([4, 8, 16], ["4", "8", "16"])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(site)
            if j == 0:
                ax.set_ylabel(label)
            if i == len(metrics) - 1:
                ax.set_xlabel("k (active latents)")
    axes[0, -1].legend(title="expansion", loc="upper right", fontsize=7, title_fontsize=7)
    fig.suptitle("SAE sweep: fidelity vs sparsity on part_val (shaded: ±1 ParT seed SD of AUC)",
                 fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    d = Path(sys.argv[1])
    df = pd.concat([pd.read_csv(f) for f in sorted(d.glob("*.csv"))], ignore_index=True)
    out = d / "report"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "sweep_all.csv", index=False)
    (out / "tables.md").write_text(tables(df) + "\n", encoding="utf-8")
    frontier(df, out / "frontier.png")
    print(tables(df))
    print(f"wrote {out}; {len(df)} SAEs, devices {sorted(df['device'].unique())}, "
          f"jobs {sorted(df['slurm_job_id'].astype(str).unique())}")
    assert np.isfinite(df[COLS].to_numpy(float)).all(), "non-finite metric"
    return 0


if __name__ == "__main__":
    sys.exit(main())
