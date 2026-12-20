"""Build the random-weight ParT control: seed-0 architecture, random weights, filled BatchNorms.

Usage: python scripts/make_random_part.py --config configs/part/random_s0.yaml [--n-jets N]

Writes $JETSAE_DATA/runs/part/<run_name>/random.pt (loadable with
jetsae.forward.load_part(run_name, "random")), a config copy and run_info.json, and prints
the model's part_val AUC on the float32 path. Refuses to overwrite.

BatchNorm running statistics are filled with a cumulative average (momentum=None) over the
first bn_jets jets of bn_split, in train mode with dropout off and no gradients. Without
this the input BatchNorms would use their initial mean 0 / variance 1, so the random model
would see unnormalized features and its activations would not be comparable in scale.
"""

from __future__ import annotations

import argparse
import sys

import torch
from sklearn.metrics import roc_auc_score

from jetsae import paths
from jetsae.data import load_split
from jetsae.forward import fill_batchnorm, predict_logits, set_fp32_precision, sha256_file
from jetsae.model import ParT
from jetsae.provenance import load_config, write_run_info
from jetsae.train import Tensors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-jets", type=int, default=None, help="val jets for the AUC printout")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rc = cfg["random"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_fp32_precision()
    run_dir = paths.part_run_dir(cfg["run_name"])
    out = run_dir / "random.pt"
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it by hand to regenerate")
    splits = load_config("configs/splits.yaml")
    torch.manual_seed(rc["init_seed"])
    model = ParT.from_config(cfg["model"]).to(device)
    bn_data = Tensors.from_arrays(load_split(splits[rc["bn_split"]], n_jets=rc["bn_jets"]),
                                  device)
    n_bn = fill_batchnorm(model, bn_data, rc["bn_batch"])
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": 0, "config": cfg}, out)
    val = load_split(splits[cfg["data"]["val_split"]], n_jets=args.n_jets)
    logits = predict_logits(model, Tensors.from_arrays(val, device))
    auc = float(roc_auc_score(val.label, logits))
    info = write_run_info(run_dir, args.config, n_batchnorms=n_bn, part_val_auc=auc,
                          sha256=sha256_file(out))
    print(f"wrote {out} (sha256 {info['sha256'][:16]}…); {n_bn} BatchNorms filled from "
          f"{len(bn_data):,} {rc['bn_split']} jets; part_val AUC {auc:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
