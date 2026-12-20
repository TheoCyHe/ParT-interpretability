"""Train TopK SAEs at one site: the learning-rate pilot or the k × expansion sweep.

Usage:
  python scripts/train_saes.py --config configs/sae/sweep_seed0.yaml --site L2
  python scripts/train_saes.py --config configs/sae/sweep_seed0.yaml --pilot
  (--site defaults to the config's sites[$SLURM_ARRAY_TASK_ID] in an array job)

For each SAE: train on sae_train minus a held-out 5% of jets; held-out FVU, dead fraction
and L0; splice metrics on part_val; weights and metrics.json under
$JETSAE_DATA/sae/<part_run>/<site>/<run>/ (an existing run with metrics.json is skipped,
never overwritten). One row per SAE in results/sae/<part_run>/<mode>/job<id>/<site>.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jetsae import paths
from jetsae.acts import open_cache, scale_factor
from jetsae.data import load_split
from jetsae.forward import load_part, predict_logits, set_fp32_precision
from jetsae.planted import run_planted
from jetsae.provenance import git_info, load_config, write_run_info
from jetsae.sae import SAEConfig, eval_sae, geometric_median, save_sae, train_sae
from jetsae.splice import splice_metrics
from jetsae.train import Tensors


def holdout_rows(view, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean row masks (train, held-out); held-out = all rows of a random frac of jets."""
    rng = np.random.default_rng(seed)
    jets = rng.random(view.n_jets) < frac
    rows = np.repeat(jets, np.diff(view.offsets)) if view.is_particle else jets
    return ~rows, rows


def run_site(cfg: dict, site: str, runs: list[dict], mode: str, out: Path, device) -> None:
    t0 = time.time()
    root = paths.scratch_root() / "acts" / cfg["part_run"]
    view = open_cache(root, site, cfg["split"], read_meta=False)
    scale = scale_factor(view.manifest)
    tr, ho = holdout_rows(view, cfg["holdout_frac"], cfg["seed"])
    acts = np.asarray(view.acts)          # float16 [n_rows, d], read once
    X = torch.from_numpy(acts[tr]).to(device)
    X_ho = torch.from_numpy(acts[ho]).to(device)
    del acts
    rng = np.random.default_rng(cfg["seed"])
    sample = X[torch.from_numpy(rng.choice(len(X), min(cfg["gm_sample"], len(X)),
                                           replace=False)).to(device)]
    b0, gm_iters = geometric_median(sample.float().cpu().numpy() * scale)
    b0_sha = hashlib.sha256(b0.astype(np.float32).tobytes()).hexdigest()[:16]
    print(f"{site}: {len(X):,} train / {len(X_ho):,} held-out rows, scale {scale:.5f}, "
          f"GM {gm_iters} iters (sha {b0_sha}), loaded in {time.time() - t0:.0f} s")

    set_fp32_precision()
    model, ckpt = load_part(cfg["part_run"], "best", device)
    splits = load_config("configs/splits.yaml")
    pv = load_split(splits[cfg["splice"]["split"]],      # ParT splits: no exclusions
                    n_jets=cfg["splice"].get("n_jets"))  # n_jets only for small test runs
    data = Tensors.from_arrays(pv, device)
    base = predict_logits(model, data, cfg["splice"]["batch_size"])
    kind = "particle" if view.is_particle else "class"
    tc = cfg["train"]
    rows = []
    for r in runs:
        name = f"{cfg['arch']}_k{r['k']}_x{r['expansion']}_s{cfg['seed']}" + r.get("suffix", "")
        run_dir = paths.sae_run_dir(cfg["part_run"], site, name)
        if (run_dir / "metrics.json").exists():
            print(f"{site} {name}: exists, skipped")
            rows.append(json.loads((run_dir / "metrics.json").read_text()))
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        scfg = SAEConfig(
            d=view.acts.shape[1], n_latents=view.acts.shape[1] * r["expansion"], k=r["k"],
            arch=cfg["arch"], k_aux=tc["k_aux"], aux_coef=tc["aux_coef"], lr=r["lr"],
            weight_decay=tc["weight_decay"], batch_size=tc[kind]["batch_size"],
            n_steps=tc[kind]["n_steps"], grad_clip=tc["grad_clip"],
            dead_rows_threshold=tc["dead_rows_threshold"], seed=cfg["seed"])
        print(f"{site} {name}: lr {r['lr']:g}, {scfg.n_latents} latents")
        sae, summary = train_sae(scfg, X, scale, b0, log_every=2500)
        ev = eval_sae(sae, X_ho)
        sp = splice_metrics(model, data, site, sae, base, cfg["splice"]["batch_size"])
        metrics = {"site": site, "run": name, "k": r["k"], "expansion": r["expansion"],
                   "n_latents": scfg.n_latents, "arch": cfg["arch"], "lr": r["lr"],
                   **{f"heldout_{k}": v for k, v in ev.items()}, **sp, **summary,
                   "scale": scale, "b_dec_init_sha256_16": b0_sha, "gm_iters": gm_iters,
                   "checkpoint_sha256": ckpt["sha256"], "git": git_info(),
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                   "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
        save_sae(sae, scfg, run_dir / "weights.pt", {"site": site, "part_run": cfg["part_run"],
                                                     "b_dec_init_sha256_16": b0_sha})
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        rows.append(metrics)
        print(f"{site} {name}: FVU {ev['fvu']:.4f} dead {ev['dead_frac']:.3f} L0 {ev['l0']:.2f}"
              f" | AUC {sp['auc_orig']:.5f} -> {sp['auc_spliced']:.5f} (d {sp["d_auc"]:+.5f})"
              f" dCE {sp["d_ce"]:+.4f} |dlogit| {sp['mean_abs_dlogit']:.3f}"
              f" | {summary['train_s']:.0f} s")
        df = pd.DataFrame([{k: v for k, v in m.items() if k != "git"} for m in rows])
        df.to_csv(out / f"{site}.csv", index=False)
    print(f"{site}: done in {(time.time() - t0) / 60:.1f} min")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--site", default=None)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--planted", action="store_true",
                    help="also run the planted-signal test at d=128 on this device")
    ap.add_argument("--results-dir", default="results/sae")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = "pilot" if args.pilot else "sweep"
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    out = Path(args.results_dir) / cfg["part_run"] / mode / (
        f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)

    if args.planted:
        rows = [run_planted(d=128, m=256, k_true=8, n_train=200000, n_test=20000, expansion=4,
                            n_steps=6000, batch_size=4096, lr=cfg["train"]["lr"], broken=b,
                            device=str(device), arch=a)
                for a, b in (("topk", None), ("batchtopk", None), ("topk", "frozen_decoder"),
                             ("topk", "shuffled_latents"))]
        df = pd.DataFrame([{k: v for k, v in r.items() if k != "config"} for r in rows])
        df.to_csv(out / "planted_signal.csv", index=False)
        print(df.to_string(index=False))
        ok = df["passed"].tolist() == [True, True, False, False]
        print("PLANTED-SIGNAL", "PASSED" if ok else "FAILED")
        if not ok:
            return 1

    if args.pilot:
        p = cfg["pilot"]
        write_run_info(out, args.config, mode=mode)
        for site in p["sites"]:
            runs = [{"k": p["k"], "expansion": p["expansion"], "lr": lr,
                     "suffix": f"_pilot_lr{lr:g}"} for lr in p["lrs"]]
            run_site(cfg, site, runs, mode, out, device)
        return 0

    site = args.site or cfg["sites"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
    write_run_info(out / site, args.config, mode=mode, site=site)
    runs = [{"k": k, "expansion": e, "lr": cfg["train"]["lr"]}
            for k in cfg["grid"]["k"] for e in cfg["grid"]["expansion"]]
    run_site(cfg, site, runs, mode, out, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
