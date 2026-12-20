"""SAE training-length study: long runs with snapshots, then the per-snapshot analysis.

Usage:
  python scripts/length_study.py --config configs/sae/length_seed0.yaml train
      (array task i -> site sites[i // n_seeds], seed seeds[i % n_seeds]; or --site/--seed)
  python scripts/length_study.py --config configs/sae/length_seed0.yaml analyze

train: one SAE (Freeze 1 config) to n_steps, keeping snapshots; each snapshot is saved as
its own run topk_k8_x<e>_s<seed>_step<N> (weights + metrics: held-out FVU/dead/L0 and splice
metrics on part_val). The 15k snapshot is compared with the existing 15k SAE of the same
seed (snapshot-equivalence check).
analyze: per site and snapshot, the seeds' metrics (mean ± SD) and the number of seed-0
latents qualifying under the single-latent rule against seeds 1 and 2 at the same step;
then the length rule (jetsae.length). Writes results/sae/part_seed0/length/job<id>/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jetsae import repro
from jetsae.length import choose_length
from jetsae.provenance import git_info, load_config, write_run_info
from jetsae.sae import TopKSAE, eval_sae, load_sae, save_sae, train_sae
from jetsae.sae_runs import load_site, make_splicer, run_dir_of, sae_config
from jetsae.splice import splice_metrics


def snap_name(k: int, e: int, seed: int, step: int) -> str:
    return f"topk_k{k}_x{e}_s{seed}_step{step}"


def job_out(cfg: dict) -> Path:
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    return Path("results/sae") / cfg["part_run"] / "length" / (
        f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))


def train(lc: dict, cfg: dict, site: str, seed: int, device) -> None:
    k, e = 8, lc["picks"][site]
    out = job_out(cfg)
    write_run_info(out / f"{site}_s{seed}", lc["_path"], site=site, seed=seed)
    sd = load_site(cfg["part_run"], site, cfg, device)
    sp = make_splicer(cfg["part_run"], cfg.get("checkpoint", "best"), cfg["splice"], device)
    scfg = sae_config(sd, cfg["train"], k, e, cfg["train"]["lr"], seed=seed,
                      n_steps=lc["n_steps"])
    t0 = time.time()
    _, summary = train_sae(scfg, sd.X, sd.scale, sd.b0, log_every=15000,
                           snapshot_steps=lc["snapshots"])
    print(f"{site} s{seed}: trained {lc['n_steps']} steps in {time.time() - t0:.0f} s")
    rows = []
    for step, state in summary["snapshots"].items():
        sae = TopKSAE(sd.d, scfg.n_latents, k, sd.scale, None).to(device)
        sae.load_state_dict(state)
        sae.eval()
        ev = eval_sae(sae, sd.X_ho)
        spl = splice_metrics(sp.model, sp.data, site, sae, sp.base, sp.batch_size)
        name = snap_name(k, e, seed, step)
        m = {"site": site, "run": name, "k": k, "expansion": e, "sae_seed": seed, "step": step,
             **{f"heldout_{kk}": v for kk, v in ev.items()}, **spl,
             **summary["snapshot_info"][step], "scale": sd.scale,
             "b_dec_init_sha256_16": sd.b0_sha, "checkpoint_sha256": sp.ckpt["sha256"],
             "git": git_info(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
             "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
        ref = run_dir_of(cfg["part_run"], site, f"topk_k{k}_x{e}_s{seed}")
        if step == 15000 and (ref / "weights.pt").exists():   # snapshot-equivalence check
            old, _ = load_sae(ref / "weights.pt", device)
            diff = max(float((old.state_dict()[kk].float() - v.to(device).float()).abs().max())
                       for kk, v in state.items() if kk != "theta")
            m["equiv_max_abs_weight_diff_vs_15k_run"] = diff
            m["equiv_fvu_15k_run"] = json.loads((ref / "metrics.json").read_text())["heldout_fvu"]
        d = run_dir_of(cfg["part_run"], site, name)
        if (d / "metrics.json").exists():
            raise FileExistsError(f"{d} exists; remove it by hand to regenerate")
        d.mkdir(parents=True, exist_ok=True)
        save_sae(sae, scfg, d / "weights.pt", {"site": site, "part_run": cfg["part_run"],
                                               "b_dec_init_sha256_16": sd.b0_sha, "step": step})
        (d / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
        rows.append({kk: v for kk, v in m.items() if kk != "git"})
        print(f"{site} s{seed} step {step}: FVU {ev['fvu']:.4f} dead {ev['dead_frac']:.3f} "
              f"dAUC {spl['d_auc']:+.5f} dCE {spl['d_ce']:+.4f} "
              f"|dlogit| {spl['mean_abs_dlogit']:.3f}"
              + (f" | vs 15k run: max |dW| {m['equiv_max_abs_weight_diff_vs_15k_run']:.2e}, "
                 f"FVU {m['equiv_fvu_15k_run']:.4f}" if "equiv_fvu_15k_run" in m else ""))
    pd.DataFrame(rows).to_csv(out / f"{site}_s{seed}.csv", index=False)


def analyze(lc: dict, cfg: dict, device) -> int:
    out = job_out(cfg)
    write_run_info(out, lc["_path"], mode="analyze")
    rows = []
    for site in lc["sites"]:
        sd = load_site(cfg["part_run"], site, cfg, device)
        e = lc["picks"][site]
        for step in lc["snapshots"]:
            ms, saes = [], {}
            for s in lc["seeds"]:
                d = run_dir_of(cfg["part_run"], site, snap_name(8, e, s, step))
                ms.append(json.loads((d / "metrics.json").read_text()))
                saes[s] = load_sae(d / "weights.pt", device)[0]
            s0, rest = lc["seeds"][0], {s: saes[s] for s in lc["seeds"][1:]}
            q = repro.qualifying_latents(saes[s0], rest, sd.X_ho)
            q.to_csv(out / f"{site}_step{step}_qualifying.csv", index=False)
            agg = {c: [m[c] for m in ms] for c in ("heldout_fvu", "heldout_dead_frac", "d_auc",
                                                   "d_ce", "mean_abs_dlogit")}
            rows.append({"site": site, "step": step, "n_qualifying": int(q.qualifies.sum()),
                         "qualifying_energy_share": float(q.energy[q.qualifies].sum()
                                                          / q.energy.sum()),
                         "n_alive_seed0": len(q),
                         **{f"{c.replace('heldout_', '')}_mean": np.mean(v)
                            for c, v in agg.items()},
                         **{f"{c.replace('heldout_', '')}_sd": np.std(v, ddof=1)
                            for c, v in agg.items()}})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(out / "length_summary.csv", index=False)
    r = lc["rule"]
    decision = choose_length(df, r["fvu_within"], r["count_within"], r["max_d_ce"],
                             r["max_d_auc"])
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(df.to_string(index=False))
    print(json.dumps(decision, indent=2))
    return 0 if decision["step"] is not None else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("mode", choices=["train", "analyze", "decide"])
    ap.add_argument("--summary", default=None, help="decide: an existing length_summary.csv")
    ap.add_argument("--site", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    lc = load_config(args.config)
    lc["_path"] = args.config
    cfg = load_config(lc["base"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "analyze":
        return analyze(lc, cfg, device)
    if args.mode == "decide":       # re-apply the rule to an existing summary (no recompute)
        df = pd.read_csv(args.summary)
        r = lc["rule"]
        dec = choose_length(df, r["fvu_within"], r["count_within"], r["max_d_ce"],
                            r["max_d_auc"])
        dec["summary"] = Path(args.summary).as_posix()
        out = Path(args.summary).parent / "decision_amended.json"
        out.write_text(json.dumps(dec, indent=2) + "\n")
        print(df[["site", "step", "fvu_mean", "n_qualifying", "d_ce_mean", "d_auc_mean"]]
              .to_string(index=False))
        print(json.dumps(dec, indent=2))
        return 0 if dec["step"] is not None else 3
    if args.site is None:
        i = int(os.environ["SLURM_ARRAY_TASK_ID"])
        site, seed = lc["sites"][i // len(lc["seeds"])], lc["seeds"][i % len(lc["seeds"])]
    else:
        site, seed = args.site, args.seed
    train(lc, cfg, site, seed, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
