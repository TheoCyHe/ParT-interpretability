"""Cache ParT activations at every site for the SAE and analysis splits.

Usage: python scripts/cache_acts.py --config configs/acts/seed0.yaml [--n-jets N]
           [--splits sae_train ...] [--sites L2 ...] [--root DIR]

Writes $JETSAE_SCRATCH/acts/<part_run>/<site>/<split>/ (src/jetsae/acts.py) and a summary
table to results/acts/<part_run>/<job>/cache_summary.csv. Refuses to overwrite an existing
cache directory.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jetsae import paths
from jetsae.acts import write_cache
from jetsae.data import EXCLUSIONS_PATH, FILE_NAMES, load_exclusions, load_split, read_rows
from jetsae.forward import load_part
from jetsae.provenance import git_info, load_config, write_run_info


def load_split_with_axes(split_cfg: dict, n_jets: int | None, max_particles: int):
    """The split's arrays (duplicates excluded) plus jet_eta, jet_phi aligned to them."""
    arrays = load_split(split_cfg, n_jets=n_jets, max_particles=max_particles,
                        exclusions=load_exclusions())
    start = split_cfg["start"]
    stop = split_cfg["stop"] if n_jets is None else min(split_cfg["stop"], start + n_jets)
    t = read_rows(paths.raw_dir() / FILE_NAMES[split_cfg["file"]], start, stop,
                  ["jet_eta", "jet_phi"])
    rows = arrays.jet_id - paths.jet_id(split_cfg["file"], start)
    eta = t["jet_eta"].to_numpy().astype(np.float64)[rows]
    phi = t["jet_phi"].to_numpy().astype(np.float64)[rows]
    return arrays, eta, phi


def job_dir(base: str | Path, part_run: str) -> Path:
    job = os.environ.get("SLURM_JOB_ID")
    return Path(base) / part_run / (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits-config", default="configs/splits.yaml")
    ap.add_argument("--n-jets", type=int, default=None, help="first N rows per split (small runs)")
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--root", default=None, help="default: $JETSAE_SCRATCH/acts/<part_run>")
    ap.add_argument("--results-dir", default="results/acts")
    args = ap.parse_args()
    cfg = load_config(args.config)
    splits_cfg = load_config(args.splits_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.root) if args.root else paths.scratch_root() / "acts" / cfg["part_run"]
    sites = args.sites or cfg["sites"]
    splits = args.splits or cfg["splits"]

    model, ckpt = load_part(cfg["part_run"], cfg["checkpoint"], device)
    print(f"checkpoint {ckpt['path']} sha256 {ckpt['sha256'][:16]}… epoch {ckpt['epoch']} "
          f"(listed: {ckpt['checksum_listed']}) | device {device} | root {root}")
    excl_sha = hashlib.sha256(Path(EXCLUSIONS_PATH).read_bytes()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    out = job_dir(args.results_dir, cfg["part_run"])
    write_run_info(out, args.config, root=str(root), checkpoint=ckpt, n_jets=args.n_jets)
    provenance = {"part_run": cfg["part_run"], "checkpoint": ckpt, "git": git_info(),
                  "config": args.config, "exclusions_sha256": excl_sha,
                  "n_jets_arg": args.n_jets, "max_particles": cfg["max_particles"]}

    rows = []
    for split in splits:
        t0 = time.time()
        arrays, eta, phi = load_split_with_axes(splits_cfg[split], args.n_jets,
                                                cfg["max_particles"])
        print(f"{split}: {len(arrays):,} jets, {int(arrays.mask.sum()):,} tokens "
              f"(loaded in {time.time() - t0:.0f} s)")
        manifests = write_cache(model, arrays, root, split, sites, eta, phi,
                                batch_size=cfg["batch_size"], dtype=cfg["dtype"],
                                provenance={**provenance, "split_rows": splits_cfg[split]},
                                device=device)
        for site, m in manifests.items():
            rows.append({"split": split, "site": site, "n_jets": m["n_jets"],
                         "n_tokens": m["n_tokens"], **m["stats"]})
        print(f"{split}: done in {time.time() - t0:.0f} s")
    df = pd.DataFrame(rows)
    df.to_csv(out / "cache_summary.csv", index=False)
    print(df.to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
