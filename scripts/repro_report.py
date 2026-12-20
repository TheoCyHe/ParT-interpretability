"""Tables and a figure for the SAE reproducibility check.

Usage: python scripts/repro_report.py results/sae/part_seed0/repro/job<ID> [actcorr.csv]

Writes <dir>/report/: tables.md (one table per site: every arm's FVU, ΔCE and shared
fractions under each criterion; then shared fractions by firing-frequency bin) and
repro.png (Freeze 1 picks: shared fraction and energy share by firing-frequency bin).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.model import PARTICLE_SITES
from jetsae.plotting import INK_2, SERIES, style
from jetsae.repro import FREQ_LABELS

ARMS = {"pick": "Freeze 1 pick", "x2": "k8 ×2", "x4": "k8 ×4", "pick_45k": "pick, 45k steps",
        "pick_90k": "pick, 90k steps (Freeze 1a)"}


def site_table(s: pd.DataFrame, b: pd.DataFrame, site: str) -> list[str]:
    out = [f"### {site}", "",
           "Shared fraction of alive latents, mean over the 6 ordered seed pairs "
           "(freq.-w. / energy-w.: weighted by firing frequency / activation energy). "
           "Seed 0 in all: share of seed 0's latents shared with both other seeds.", "",
           "| arm | latents | steps | FVU | ΔCE | NN≥0.7 | NN≥0.8 | NN≥0.9 | NN≥0.9 freq.-w. | "
           "NN≥0.9 energy-w. | P&B | P&B freq.-w. | P&B energy-w. | seed 0 in all: NN≥0.9 | "
           "seed 0 in all: P&B |", "|" + "---|" * 15]
    for arm in [a for a in ARMS if a in set(s.arm)]:
        g = s[s.arm == arm].set_index("criterion")
        r = g.iloc[0]
        def f(c, col="pair_frac_mean", g=g):
            return f"{g.loc[c, col]:.3f}"

        e = int(r.expansion)
        out.append(
            f"| {ARMS[arm]} | {e * 128} (×{e}) | {int(r.n_steps):,} | "
            f"{r.fvu_mean:.4f} ± {r.fvu_sd:.4f} | {r.d_ce_mean:+.4f} ± {r.d_ce_sd:.4f} | "
            f"{f('nn0.7')} | {f('nn0.8')} | {f('nn0.9')} | {f('nn0.9', 'pair_freq_weighted')} | "
            f"{f('nn0.9', 'pair_energy_weighted')} | {f('pb')} | {f('pb', 'pair_freq_weighted')} | "
            f"{f('pb', 'pair_energy_weighted')} | {f('nn0.9', 'seed0_in_all_frac')} | "
            f"{f('pb', 'seed0_in_all_frac')} |")
    out += ["", f"By firing frequency (seed 0's latents; share of {site}'s activation energy; "
            "shared fraction NN≥0.9 / P&B, mean over pairs):", "",
            "| arm | " + " | ".join(FREQ_LABELS) + " |", "|" + "---|" * (len(FREQ_LABELS) + 1)]
    for arm in [a for a in ARMS if a in set(b.arm)]:
        cells = []
        for lab in FREQ_LABELS:
            nn = b[(b.arm == arm) & (b.criterion == "nn0.9") & (b.freq_bin == lab)].iloc[0]
            pb = b[(b.arm == arm) & (b.criterion == "pb") & (b.freq_bin == lab)].iloc[0]
            if nn.n_latents_seed0 == 0:
                cells.append("–")
            else:
                cells.append(f"n={int(nn.n_latents_seed0)}, E={nn.energy_share_seed0:.0%}: "
                             f"{nn.pair_frac_mean:.2f} / {pb.pair_frac_mean:.2f}")
        out.append(f"| {ARMS[arm]} | " + " | ".join(cells) + " |")
    out.append("")
    return out


def figure(b: pd.DataFrame, path: Path, arm: str = "pick") -> None:
    import matplotlib.pyplot as plt

    style()
    sites = [s for s in PARTICLE_SITES if s in set(b.site)]
    fig, axes = plt.subplots(2, len(sites), figsize=(2.6 * len(sites), 5.2),
                             layout="constrained", sharey="row", squeeze=False)
    x = np.arange(len(FREQ_LABELS))
    for j, site in enumerate(sites):
        g = b[(b.site == site) & (b.arm == arm)]
        for i, (c, lab) in enumerate([("nn0.9", "decoder NN ≥ 0.9"),
                                      ("pb", "Paulo & Belrose")]):
            h = g[g.criterion == c].set_index("freq_bin").loc[list(FREQ_LABELS)]
            axes[0, j].plot(x, h.pair_frac_mean, color=SERIES[i], marker="o", markersize=4,
                            label=lab)
        e = g[g.criterion == "pb"].set_index("freq_bin").loc[list(FREQ_LABELS)]
        axes[1, j].bar(x, e.energy_share_seed0.fillna(0), color=INK_2, width=0.6)
        axes[0, j].set_title(site)
        for ax in axes[:, j]:
            ax.set_xticks(x, FREQ_LABELS, rotation=45, ha="right", fontsize=7)
    axes[0, 0].set_ylabel("shared fraction")
    axes[1, 0].set_ylabel("share of activation energy")
    axes[0, -1].legend(fontsize=7, loc="upper left")
    fig.supxlabel("latent firing frequency (share of held-out tokens)", fontsize=9)
    fig.suptitle(f"{ARMS[arm]}: which latents recur across 3 SAE seeds", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    d = Path(sys.argv[1])
    s = pd.concat([pd.read_csv(f) for f in sorted(d.glob("L?_summary.csv"))], ignore_index=True)
    b = pd.concat([pd.read_csv(f) for f in sorted(d.glob("L?_bins.csv"))], ignore_index=True)
    out = d / "report"
    out.mkdir(exist_ok=True)
    lines = []
    for site in [x for x in PARTICLE_SITES if x in set(s.site)]:
        lines += site_table(s[s.site == site], b[b.site == site], site)
    if len(sys.argv) > 2:      # activation correlation of decoder-matched pairs (picks)
        a = pd.read_csv(sys.argv[2])
        lines += ["### Do decoder-matched latents fire on the same tokens? (Freeze 1 picks)", "",
                  "Each alive seed-0 latent paired with its decoder nearest neighbour in seed 1; "
                  "Pearson correlation of their activations on held-out rows "
                  f"(`{Path(sys.argv[2]).as_posix()}`).", "",
                  "| site | decoder cos | latents | energy share | median r | r q10–q90 | "
                  "share r ≥ 0.7 |", "|---|---|---|---|---|---|---|"]
        for _, r in a.iterrows():
            lines.append(f"| {r.site} | {r.decoder_cos} | {int(r.n_latents)} | "
                         f"{r.energy_share:.0%} | {r.act_corr_median:.2f} | "
                         f"{r.act_corr_q10:.2f}–{r.act_corr_q90:.2f} | "
                         f"{r['frac_corr_ge_0.7']:.0%} |")
        lines.append("")
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    arm = next((a for a in ("pick_90k", "pick") if a in set(b.arm)), None)
    if arm:
        figure(b, out / "repro.png", arm)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
