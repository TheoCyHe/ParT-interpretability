"""Tables for the B4 rotated controls (scripts/b4_rotated.py): each target against its
covariance-shaped ("cov") and plain ("haar") rotations; percentile and p as in Freeze 3.

Usage: python scripts/b4_rotated_tables.py --run <b4_rotated run dir>
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B4")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jetsae.rq3 import percentile_of  # noqa: E402
from jetsae.rq3_freeze3 import p_value  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    r = pd.read_csv(run / "runs.csv.gz")
    rows = []
    for name, g in r.groupby("id", sort=False):
        cls = "top" if name.startswith("L3") else "qcd"
        link = "shrink_tau32_top" if cls == "top" else "shrink_mass_qcd"
        t = g[g.role == "target"].iloc[0]
        for kind in ("cov", "haar"):
            c = g[g.role == kind]
            for m, sign in ((link, 1), (f"dmean_{cls}", -1 if cls == "top" else 1)):
                tv, cv = sign * t[m], sign * c[m].to_numpy()
                rows.append({"target": name, "n_latents": int(t.n_latents), "class": cls,
                             "edit_size": t[f"size_{cls}"], "rotation": kind,
                             "n_controls": len(c), "measure": m,
                             "target_value": t[m], "ctrl_mean": float(c[m].mean()),
                             "ctrl_q95_or_q05": float(np.percentile(c[m], 95 if sign > 0 else 5)),
                             "ctrl_extreme": float(c[m].max() if sign > 0 else c[m].min()),
                             "pct": percentile_of(tv, cv), "p": p_value(tv, cv)})
    tab = pd.DataFrame(rows)
    (run / "tables").mkdir(exist_ok=True)
    tab.to_csv(run / "tables" / "rotated.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(tab.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
