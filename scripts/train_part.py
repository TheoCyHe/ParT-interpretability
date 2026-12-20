"""Train the small ParT top tagger.

Usage:
  python scripts/train_part.py --config configs/part/seed0.yaml
  python scripts/train_part.py --config configs/part/seed0.yaml --n-jets 5000 --epochs 2 \
      --run-name part_seed0_cpusmoke          # small CPU run for development

Outputs go to $JETSAE_DATA/runs/part/<run_name>/ (checkpoints, history, metrics, test
predictions, config copy, git hash); an existing run is never overwritten. metrics.json,
history.csv and run_info.json are also copied to results/part/<run_name>/<job>/ for
committing, where <job> is job<SLURM_JOB_ID> on the cluster and local-<timestamp> otherwise,
so each job writes to its own path (CLAUDE.md, Compute).
"""

from __future__ import annotations

import argparse
import copy
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from jetsae import paths
from jetsae.data import load_split
from jetsae.provenance import load_config, write_run_info
from jetsae.train import Tensors, train


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", default="configs/splits.yaml")
    ap.add_argument("--n-jets", type=int, default=None, help="cap every split (small runs)")
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    ap.add_argument("--run-name", default=None, help="override run_name")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results-dir", default="results/part")
    args = ap.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.run_name is not None:
        cfg["run_name"] = args.run_name
    splits = load_config(args.splits)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    run_dir = paths.part_run_dir(cfg["run_name"])
    if (run_dir / "metrics.json").exists():
        print(f"ERROR: {run_dir} already holds a finished run; use another --run-name",
              file=sys.stderr)
        return 1
    run_dir.mkdir(parents=True, exist_ok=True)
    info = write_run_info(run_dir, args.config, overrides={
        "n_jets": args.n_jets, "epochs": args.epochs, "run_name": args.run_name,
    }, device=str(device))
    print(f"run dir {run_dir} | git {info['git']['hash'][:10]} dirty={info['git']['dirty']} | "
          f"device {device}")

    t0 = time.time()
    data = {}
    for role in ("train", "val", "test"):
        name = cfg["data"][f"{role}_split"]
        arrays = load_split(splits[name], n_jets=args.n_jets,
                            max_particles=cfg["data"]["max_particles"])
        data[role] = Tensors.from_arrays(arrays, device)
        print(f"loaded {name}: {len(arrays):,} jets, top fraction {arrays.label.mean():.4f}")
    print(f"data loaded in {time.time() - t0:.0f} s")

    train(cfg, data["train"], data["val"], data["test"], run_dir)

    job = os.environ.get("SLURM_JOB_ID")
    out = Path(args.results_dir) / cfg["run_name"] / (
        f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    for f in ("metrics.json", "history.csv", "run_info.json"):
        shutil.copy2(run_dir / f, out / f)
    print(f"small results copied to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
