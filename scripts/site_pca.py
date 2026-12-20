"""PCA spectrum of each site's sae_train activations (label-free diagnostic).

Usage: python scripts/site_pca.py --config configs/acts/seed0.yaml [--max-rows 300000]

Writes results/acts/<part_run>/<job>/pca/pca.csv: per site, the variance-to-mean-squared-norm
ratio, the number of principal components needed for 90/99/99.9/99.99% of the variance,
and the top-10 explained-variance fractions. Rows: the first max-rows of the cache (whole
jets for class-token sites; a contiguous block of jets for particle sites).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae import paths
from jetsae.acts import open_cache
from jetsae.provenance import load_config, write_run_info

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_acts import job_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="sae_train")
    ap.add_argument("--max-rows", type=int, default=300000)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = paths.scratch_root() / "acts" / cfg["part_run"]
    out = job_dir("results/acts", cfg["part_run"]) / "pca"
    write_run_info(out, args.config, split=args.split, max_rows=args.max_rows)
    rows = []
    for site in cfg["sites"]:
        v = open_cache(root, site, args.split, read_meta=False)
        X = np.asarray(v.acts[:args.max_rows], dtype=np.float64)
        ev = np.linalg.eigvalsh(np.cov((X - X.mean(0)).T))[::-1].clip(min=0)
        frac = ev / ev.sum()
        c = np.cumsum(frac)
        row = {"site": site, "n_rows": len(X),
               "var_over_mean_sq_norm": ev.sum() / (X**2).sum(1).mean(),
               **{f"pcs_{q}": int(np.searchsorted(c, q / 100) + 1)
                  for q in (90, 99, 99.9, 99.99)},
               **{f"frac_pc{i + 1}": frac[i] for i in range(10)}}
        rows.append(row)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()
               if not k.startswith("frac_pc") or k in ("frac_pc1", "frac_pc2", "frac_pc3")})
    pd.DataFrame(rows).to_csv(out / "pca.csv", index=False, float_format="%.6g")
    return 0


if __name__ == "__main__":
    sys.exit(main())
