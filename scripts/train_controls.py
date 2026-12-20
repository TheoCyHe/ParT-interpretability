"""Control SAEs, L1 baseline and extra SAE seeds at one site's Freeze 1 pick.

Usage: python scripts/train_controls.py --config configs/sae/controls_seed0.yaml --site L2
       (--site defaults to sites[$SLURM_ARRAY_TASK_ID])

At the site's picked (k, expansion), all label-free:
- seed1, seed2: the picked TopK SAE with SAE seeds 1 and 2 (same data, hold-out and b_dec
  init); then cross-seed decoder matching between seeds 0, 1, 2 (alive latents).
- frozen_decoder: decoder fixed at its random initialization; encoder and biases train.
- l1_baseline: ReLU + L1 SAE, λ tuned by short runs to held-out L0 ≈ 8.
- random_part: the picked TopK recipe on activations of the random-weight ParT, spliced
  into that same random model.
Writes results/sae/part_seed0/controls/job<id>/<site>.csv (+ _seed_match.csv, _l1_search.csv)
and each SAE under $JETSAE_DATA/sae/<part_run>/<site>/<run>/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jetsae.provenance import load_config, write_run_info
from jetsae.sae import decoder_match, firing_counts, load_sae
from jetsae.sae_runs import (
    l1_search,
    load_site,
    make_splicer,
    run_dir_of,
    sae_config,
    train_eval,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--site", default=None)
    ap.add_argument("--results-dir", default="results/sae")
    args = ap.parse_args()
    cc = load_config(args.config)
    cfg = load_config(cc["base"])
    tc, lr = cfg["train"], cfg["train"]["lr"]
    site = args.site or cc["sites"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
    n_steps = cc.get("n_steps")          # None: the sweep's length (Freeze 1); else e.g. 45000
    sfx = f"_step{n_steps}" if n_steps else ""
    k, e = cc["picks"][site]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    out = Path(args.results_dir) / cfg["part_run"] / "controls" / (
        f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    write_run_info(out / site, args.config, site=site, base=cc["base"])
    t0 = time.time()
    rows = []

    def save_rows():
        pd.DataFrame([{kk: v for kk, v in r.items() if kk != "git"} for r in rows]).to_csv(
            out / f"{site}.csv", index=False)

    # ── trained ParT: picked SAE (seed 0, from the sweep), extra seeds, frozen, L1 ──────
    sd = load_site(cfg["part_run"], site, cfg, device)
    picked = f"topk_k{k}_x{e}_s{cfg['seed']}{sfx}"
    pm = json.loads((run_dir_of(cfg["part_run"], site, picked) / "metrics.json").read_text())
    if pm["b_dec_init_sha256_16"] != sd.b0_sha:
        raise RuntimeError(f"{site}: b_dec init {sd.b0_sha} != picked SAE's "
                           f"{pm['b_dec_init_sha256_16']}; data handling differs from the sweep")
    print(f"{site}: {len(sd.X):,} train / {len(sd.X_ho):,} held-out rows; b_dec init matches "
          f"the picked SAE ({sd.b0_sha}); loaded in {time.time() - t0:.0f} s")
    sp = make_splicer(cfg["part_run"], cfg.get("checkpoint", "best"), cfg["splice"], device)
    rows.append({**pm, "control": "picked"})
    for s in cc["extra_seeds"]:
        m = train_eval(sd, sp, sae_config(sd, tc, k, e, lr, seed=s, n_steps=n_steps),
                       f"topk_k{k}_x{e}_s{s}{sfx}", f"seed{s}")
        rows.append({**m, "control": f"seed{s}"})   # also when reusing an existing run
        save_rows()
    rows.append(train_eval(sd, sp, sae_config(sd, tc, k, e, lr, seed=cfg["seed"],
                                              n_steps=n_steps),
                           f"topk_k{k}_x{e}_s{cfg['seed']}{sfx}_frozendec", "frozen_decoder",
                           frozen_decoder=True))
    save_rows()

    lc = cc["l1"]
    lam, table = l1_search(sd, tc, e, lr, cfg["seed"], lc["search_lambdas"],
                           lc["search_steps"], lc["target_l0"])
    pd.DataFrame(table).to_csv(out / f"{site}_l1_search.csv", index=False)
    m = train_eval(sd, sp, sae_config(sd, tc, k, e, lr, cfg["seed"], "relu_l1", lam,
                                      n_steps=n_steps),
                   f"relu_l1_x{e}_s{cfg['seed']}{sfx}", "l1_baseline", extra={"l1_attempt": 1})
    lo, hi = lc["accept_l0"]
    if not lo <= m["heldout_l0"] <= hi:     # one correction from the full run's own L0
        t = pd.DataFrame(table)
        t = t[t.heldout_l0 > 0]
        slope = np.polyfit(np.log(t.l1_coef), np.log(t.heldout_l0), 1)[0]  # d log L0 / d log λ
        lam2 = float(lam * np.exp((np.log(lc["target_l0"]) - np.log(m["heldout_l0"])) / slope))
        print(f"{site}: L1 full run gave L0 {m['heldout_l0']:.2f}; retrying with λ {lam2:.2e}")
        m = train_eval(sd, sp, sae_config(sd, tc, k, e, lr, cfg["seed"], "relu_l1", lam2,
                                          n_steps=n_steps),
                       f"relu_l1_x{e}_s{cfg['seed']}{sfx}_retry", "l1_baseline",
                       extra={"l1_attempt": 2})
    rows.append(m)
    save_rows()

    # ── cross-seed decoder matching (alive latents on the held-out rows) ───────────────
    W, alive = {}, {}
    for s in [cfg["seed"], *cc["extra_seeds"]]:
        sae, _ = load_sae(run_dir_of(cfg["part_run"], site, f"topk_k{k}_x{e}_s{s}{sfx}") /
                          "weights.pt", device)
        W[s] = sae.W_dec.detach().cpu().numpy()
        alive[s] = firing_counts(sae, sd.X_ho) > 0
    match = [{"site": site, "seed_a": a, "seed_b": b,
              **decoder_match(W[a], W[b], alive[a], alive[b], cc["match_threshold"])}
             for a, b in permutations(W, 2)]
    pd.DataFrame(match).to_csv(out / f"{site}_seed_match.csv", index=False)
    print(pd.DataFrame(match).to_string(index=False))

    # ── random-weight ParT control ──────────────────────────────────────────────────────
    rp = cc["random_part"]
    del sd, sp
    torch.cuda.empty_cache()
    sdr = load_site(rp["part_run"], site, cfg, device)
    spr = make_splicer(rp["part_run"], rp["checkpoint"], cfg["splice"], device)
    rows.append(train_eval(sdr, spr, sae_config(sdr, tc, k, e, lr, seed=cfg["seed"],
                                                n_steps=n_steps),
                           f"topk_k{k}_x{e}_s{cfg['seed']}{sfx}", "random_part"))
    save_rows()
    print(f"{site}: done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
