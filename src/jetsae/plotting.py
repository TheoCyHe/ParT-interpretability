"""Shared matplotlib style for static result figures (PNG in results/).

Colors are the validated reference categorical palette, assigned in fixed order and by
entity, never by rank: QCD is always slot 1 (blue), top always slot 2 (orange). Further
series take slots 3+ in order.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
          "#e34948"]
CLASS_COLORS = {0: SERIES[0], 1: SERIES[1]}      # 0 = QCD, 1 = top
CLASS_NAMES = {0: "QCD", 1: "top"}
INK, INK_2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlesize": 10,
        "axes.titlecolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })
