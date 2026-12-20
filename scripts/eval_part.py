"""Evaluate saved ParT checkpoints (best and last) on a split; no training.

Usage: python scripts/eval_part.py --config configs/part/seed0.yaml [--split part_test]

Reads $JETSAE_DATA/runs/part/<run_name>/{best,last}.pt and writes eval.json to
results/part/<run_name>/<job>/ (job<SLURM_JOB_ID> or local-<timestamp>).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from jetsae import paths
from jetsae.data import load_split
from jetsae.model import ParT
from jetsae.provenance import git_info, load_config
from jetsae.train import Tensors, metrics, predict


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", default="configs/splits.yaml")
    ap.add_argument("--split", default=None, help="default: the config's test split")
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--results-dir", default="results/part")
    args = ap.parse_args()
    cfg = load_config(args.config)
    split = args.split or cfg["data"]["test_split"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"].get("amp")) and device.type == "cuda"
    run_dir = paths.part_run_dir(cfg["run_name"])
    arrays = load_split(load_config(args.splits)[split], n_jets=args.n_jets,
                        max_particles=cfg["data"]["max_particles"])
    data = Tensors.from_arrays(arrays, device)
    labels = arrays.label

    result = {"run_name": cfg["run_name"], "split": split, "n_jets": len(labels),
              "git": git_info(), "device": str(device)}
    for name in ("best", "last"):
        path = run_dir / f"{name}.pt"
        if not path.exists():
            result[name] = "missing"
            print(f"{name}: {path} does not exist")
            continue
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = ParT.from_config(ckpt["config"]["model"]).to(device)
        model.load_state_dict(ckpt["model"])
        m = metrics(labels, predict(model, data, 1024, amp))
        result[name] = {"epoch": ckpt["epoch"], **m}
        print(f"{name} (epoch {ckpt['epoch']}): auc {m['auc']:.5f} rej30 {m['rej30']:.1f} "
              f"rej50 {m['rej50']:.1f}")

    job = os.environ.get("SLURM_JOB_ID")
    out = Path(args.results_dir) / cfg["run_name"] / (
        f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out / 'eval.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
