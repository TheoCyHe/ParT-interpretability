"""Tables and a figure for the controls / L1 baseline / extra-seed runs.

Usage: python scripts/controls_report.py results/sae/part_seed0/controls/job<ID>

Writes <dir>/report/: controls_all.csv, tables.md (per site: picked SAE, extra seeds,
frozen decoder, L1 baseline, random-weight ParT, with the sweep's columns), seeds.md (spread
over the three SAE seeds and cross-seed latent matching) and controls.png. Label-free only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.model import PARTICLE_SITES
from jetsae.plotting import SERIES, style

ORDER = ["picked", "seed1", "seed2", "frozen_decoder", "l1_baseline", "random_part"]
LABEL = {"picked": "picked (seed 0)", "seed1": "SAE seed 1", "seed2": "SAE seed 2",
         "frozen_decoder": "frozen random decoder", "l1_baseline": "ReLU + L1 baseline",
         "random_part": "random-weight ParT"}
COLS = ["d_auc", "d_ce", "mean_abs_dlogit", "heldout_fvu", "heldout_dead_frac", "heldout_l0",
        "auc_orig", "auc_spliced"]
HEAD = ["run", "ΔAUC", "ΔCE", "mean abs Δlogit", "FVU", "dead", "L0", "unspliced AUC",
        "spliced AUC"]
FMT = {"d_auc": "{:+.5f}", "d_ce": "{:+.4f}", "mean_abs_dlogit": "{:.4f}", "heldout_fvu": "{:.4f}",
       "heldout_dead_frac": "{:.3f}", "heldout_l0": "{:.2f}", "auc_orig": "{:.5f}",
       "auc_spliced": "{:.5f}"}


def tables(df: pd.DataFrame) -> str:
    out = []
    for site in [s for s in PARTICLE_SITES if s in set(df.site)]:
        g = df[df.site == site].set_index("control")
        k, e = int(g.loc["picked", "k"]), int(g.loc["picked", "expansion"])
        out += [f"### {site} (k = {k}, ×{e})",
                "", "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
        for c in [c for c in ORDER if c in g.index]:
            r = g.loc[c]
            extra = f" (λ = {r['l1_coef']:.2e})" if c == "l1_baseline" else ""
            out.append(f"| {LABEL[c]}{extra} | " + " | ".join(FMT[k].format(r[k]) for k in COLS)
                       + " |")
        out.append("")
    return "\n".join(out)


def _cell(g: pd.DataFrame, c: str, f: str) -> str:
    return f"{g[c].mean():{f}} ± {g[c].std(ddof=1):{f}}"


def seeds(df: pd.DataFrame, match: pd.DataFrame) -> str:
    out = ["| site | ΔAUC mean ± SD | ΔCE mean ± SD | FVU mean ± SD | matched latents "
           "(cos ≥ 0.9) | median best cos |", "|---|---|---|---|---|---|"]
    for site in [s for s in PARTICLE_SITES if s in set(df.site)]:
        g = df[(df.site == site) & df.control.isin(["picked", "seed1", "seed2"])]
        m = match[match.site == site]
        out.append(f"| {site} | {_cell(g, 'd_auc', '.5f')} | {_cell(g, 'd_ce', '.4f')} | "
                   f"{_cell(g, 'heldout_fvu', '.4f')} | {m.frac_matched.mean():.3f} "
                   f"({m.frac_matched.min():.3f}–{m.frac_matched.max():.3f}) | "
                   f"{m.median_best_cos.mean():.3f} |")
    out += ["", "Spread over SAE seeds 0, 1, 2 (same data, hold-out and b_dec init). Matched "
            "latents: share of one seed's alive latents whose decoder direction has cosine ≥ 0.9 "
            "with an alive latent of another seed; mean (range) over the 6 ordered pairs."]
    return "\n".join(out)


def figure(df: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    style()
    sites = [s for s in PARTICLE_SITES if s in set(df.site)]
    ctrls = ["picked", "frozen_decoder", "l1_baseline", "random_part"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    x = np.arange(len(sites))
    w = 0.2
    for ax, (col, lab) in zip(axes, [("heldout_fvu", "held-out FVU"),
                                     ("mean_abs_dlogit", "mean abs Δlogit (spliced vs original)")],
                              strict=True):
        for i, c in enumerate(ctrls):
            v = [df[(df.site == s) & (df.control == c)][col].iloc[0] for s in sites]
            ax.bar(x + (i - 1.5) * w, v, w * 0.9, color=SERIES[i], label=LABEL[c])
        ax.set_yscale("log")
        ax.set_xticks(x, sites)
        ax.set_ylabel(lab)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle("Controls at the Freeze 1 picks (k = 8; L1 baseline at L0 ≈ 8)", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    d = Path(sys.argv[1])
    df = pd.concat([pd.read_csv(f) for f in sorted(d.glob("L?.csv"))], ignore_index=True)
    # runs reused from elsewhere (e.g. the length study) carry no 'control' label
    seed = df.run.str.extract(r"_s(\d+)(?:_step\d+)?$")[0]
    missing = df.control.isna() & seed.notna()
    df.loc[missing, "control"] = "seed" + seed[missing]
    match = pd.concat([pd.read_csv(f) for f in sorted(d.glob("L?_seed_match.csv"))],
                      ignore_index=True)
    out = d / "report"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "controls_all.csv", index=False)
    (out / "tables.md").write_text(tables(df) + "\n", encoding="utf-8")
    (out / "seeds.md").write_text(seeds(df, match) + "\n", encoding="utf-8")
    figure(df, out / "controls.png")
    print(tables(df))
    print(seeds(df, match))
    return 0


if __name__ == "__main__":
    sys.exit(main())
