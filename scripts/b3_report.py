"""B3 figure: half-B gain over the 18 observables, by greedy round, against single random EFPs
and all EFPs at once (reads a b3_efp.py run directory; writes fig_rounds.png there).

Usage: python scripts/b3_report.py --run results/bottomup/part_seed0/discovery/b3/local-b3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

METRICS = [("agree_toptop", "share of top–top pairs ordered like ParT"),
           ("r2_top", "within-top R² of ParT's score"),
           ("agree_topqcd", "ADO (top–QCD pairs)")]
COLORS = {("toptop", 0): "#1f4e79", ("toptop", 1): "#5b9bd5",
          ("topqcd", 0): "#b5541b", ("topqcd", 1): "#e8a33d"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    run = Path(ap.parse_args().run)
    rd = pd.read_csv(run / "rounds.csv")
    ct = pd.read_csv(run / "controls.csv")
    base = ct[ct.control.str.startswith("B1 file")].iloc[0]
    rand = ct[ct.control == "random single EFP"]
    allx = ct[ct.control == "18 obs + all EFPs"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (m, title) in zip(axes, METRICS, strict=True):
        lo, hi = (rand[m] - base[m]).min(), (rand[m] - base[m]).max()
        ax.axhspan(lo, hi, color="0.85", label="one random EFP (20 draws, range)")
        ax.axhline(allx[m] - base[m], color="0.3", ls="--", label="all 181 EFPs at once")
        ax.axhline(0, color="0.5", lw=0.8)
        for (t, s), g in rd.groupby(["target", "seed"]):
            g0 = g[g["round"] == 0][m].iloc[0]
            ax.plot(g["round"], g[m] - g0, marker="o", ms=3, color=COLORS[(t, s)],
                    label=f"greedy, {'top–top' if t == 'toptop' else 'top–QCD'} pairs, seed {s}")
        ax.set(title=title, xlabel="greedy round (EFPs added)", ylabel="gain over 18 observables")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("B3 (discovery half B): adding EFPs to the 18 observables (GBM surrogate)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(run / "fig_rounds.png", dpi=130)
    print(f"wrote {run / 'fig_rounds.png'}")


if __name__ == "__main__":
    main()
