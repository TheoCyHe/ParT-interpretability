"""Jet-mass ridge probe at every site (Rai & Ganguly replication), inside sae_train.

Usage: python scripts/mass_probe.py --config configs/probe/mass_seed0.yaml [--root DIR]
           [--observables PATH]

Reads the activation cache and observables/<split>.parquet, writes
results/probe/<part_run>/<job>/mass_probe.csv, mass_probe.md and mass_probe.png. Exits 2
(after writing the results) if the mean R² at L1 is below stop_below_at_L1.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae import paths
from jetsae.acts import open_cache
from jetsae.plotting import INK_2, SERIES, style
from jetsae.probes import pooled, repeated_probe
from jetsae.provenance import load_config, write_run_info


def plot(df: pd.DataFrame, ref: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    style()
    sites = list(dict.fromkeys(df["site"]))
    x = np.arange(len(sites))
    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    for i, (name, g) in enumerate(df.groupby("protocol", sort=False)):
        g = g.set_index("site").loc[sites]
        ax.errorbar(x, g["r2_mean"], yerr=g["r2_sd"], color=SERIES[i], marker="o",
                    markersize=5, linewidth=2, capsize=3, label=f"ours, {name}")
    ax.plot(x, [ref[s] for s in sites], color=INK_2, marker="s", markersize=5,
            linewidth=1, linestyle="--", label="Rai & Ganguly (Table 9)")
    ax.set_xticks(x, sites)
    ax.set_ylabel("held-out R² (jet mass)")
    ax.set_title("Ridge probe for jet mass by site")
    ax.legend(loc="lower right")
    fig.savefig(out / "mass_probe.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", default=None, help="default: $JETSAE_SCRATCH/acts/<part_run>")
    ap.add_argument("--observables", default=None)
    ap.add_argument("--results-dir", default="results/probe")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(args.root) if args.root else paths.scratch_root() / "acts" / cfg["part_run"]
    obs_path = Path(args.observables) if args.observables else paths.observables_path(cfg["split"])
    job = os.environ.get("SLURM_JOB_ID")
    out = Path(args.results_dir) / cfg["part_run"] / (
        f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    write_run_info(out, args.config, acts_root=str(root), observables=str(obs_path))

    obs = pd.read_parquet(obs_path, columns=["jet_id", cfg["target"]]).set_index("jet_id")
    rows = []
    for site in cfg["sites"]:
        t0 = time.time()
        view = open_cache(root, site, cfg["split"])
        jet_ids = (view.meta["jet_id"].to_numpy()[view.offsets[:-1]] if view.is_particle
                   else view.meta["jet_id"].to_numpy())
        y = obs[cfg["target"]].reindex(jet_ids).to_numpy()
        if np.isnan(y).any():
            raise ValueError(f"{site}: {int(np.isnan(y).sum())} jets lack a {cfg['target']}")
        X = pooled(view)
        for p in cfg["protocols"]:
            r2 = repeated_probe(X, y, p["n_train"], p["n_test"], p["n_repeats"],
                                seed=cfg["seed"], alpha=cfg["alpha"])
            rows.append({"site": site, "protocol": p["name"], "n_train": p["n_train"],
                         "n_test": p["n_test"], "n_repeats": p["n_repeats"],
                         "r2_mean": r2.mean(), "r2_sd": r2.std(ddof=1), "r2_min": r2.min(),
                         "r2_max": r2.max(), "reference_r2": cfg["reference_r2"][site]})
            print(f"{site:5s} {p['name']:14s} R² {r2.mean():.4f} ± {r2.std(ddof=1):.4f} "
                  f"(R&G {cfg['reference_r2'][site]:.3f})")
        print(f"{site}: {view.n_jets:,} jets pooled and probed in {time.time() - t0:.0f} s")
    df = pd.DataFrame(rows)
    df.to_csv(out / "mass_probe.csv", index=False, float_format="%.5f")
    piv = df.pivot(index="protocol", columns="site", values="r2_mean")[cfg["sites"]]
    ref = pd.DataFrame([cfg["reference_r2"]], index=["Rai & Ganguly"])[cfg["sites"]]
    table = pd.concat([piv, ref])
    md = ["| | " + " | ".join(table.columns) + " |", "|---" * (len(table.columns) + 1) + "|"]
    md += [f"| {i} | " + " | ".join(f"{v:.4f}" for v in r) + " |" for i, r in table.iterrows()]
    (out / "mass_probe.md").write_text("\n".join(md) + "\n")
    plot(df, cfg["reference_r2"], out)
    l1 = df[(df["site"] == "L1") & (df["protocol"] == cfg["protocols"][0]["name"])]["r2_mean"]
    print(pd.concat([piv, ref]).to_string(float_format=lambda v: f"{v:.4f}"))
    if len(l1) and float(l1.iloc[0]) < cfg["stop_below_at_L1"]:
        print(f"STOP: L1 R² {float(l1.iloc[0]):.4f} < {cfg['stop_below_at_L1']}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
