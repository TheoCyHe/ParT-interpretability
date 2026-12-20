"""Freeze 3 record: the other class's link after each edit (reporting only, not deciding).

Reads the existing runner outputs (no recomputation): for the τ₃₂ edits (P1, P2, P4 and the
τ₃₂ pattern-direction reference) the QCD-jet mass link; for the mass edits (P3, P5 and the mass
pattern-direction reference) the top-jet τ₃₂ link; with the same edit's controls' 95th
percentile and largest value of that link's shrink, from the control rows the runner wrote.
Freeze 3 reporting, not a bottom-up analysis: no ``declare_analysis``.

Usage: python scripts/rq3_crosslinks.py --out <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = {"discovery check": ["results/rq3/part_seed0/discovery/job35408230/runs.csv.gz"],
        "causal_a": ["results/rq3/part_seed0/causal_a/job35415785/runs.csv.gz"]}
EDITS = [("P1", "target", "mass", "qcd"), ("P2", "target", "mass", "qcd"),
         ("P4", "target", "mass", "qcd"), ("N-ridge-tau32-pattern", "target", "mass", "qcd"),
         ("P3", "target", "tau32", "top"), ("P5", "target", "tau32", "top"),
         ("N-ridge-mass-pattern", "target", "tau32", "top")]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for split, files in RUNS.items():
        r = pd.concat([pd.read_csv(f) for f in files])
        base = r[r.role == "baseline"]
        for eid, role, prop, cname in EDITS:
            col_rho, col_sh = f"rho_{prop}_{cname}", f"shrink_{prop}_{cname}"
            t = r[(r.id == eid) & (r.role == role)]
            if t.empty or col_sh not in t:
                rows.append({"split": split, "edit": eid, "link": f"{prop} ({cname})",
                             "note": "not in the existing tables"})
                continue
            t = t.iloc[0]
            c = r[(r.id == eid) & (r.role == "control")][col_sh].dropna().to_numpy()
            rows.append({"split": split, "edit": eid, "link": f"{prop} ({cname})",
                         "rho_before": float(base[col_rho].iloc[0]) if len(base) else np.nan,
                         "rho_after": t[col_rho], "shrink": t[col_sh], "n_controls": len(c),
                         "controls_q95": float(np.percentile(c, 95)) if len(c) else np.nan,
                         "controls_max": float(c.max()) if len(c) else np.nan, "note": ""})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "crosslinks.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
