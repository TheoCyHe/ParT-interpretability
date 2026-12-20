"""SAE seeds 1 and 2 and the single-latent rule for the random-weight ParT control (DECISIONS.md,
Nov 26 "framing and Freeze 2/3 direction", item C3). Label-free.

The control's seed-0 SAEs exist (Freeze 1a recipe, 90k steps; controls job 34689064). For each
site this trains seeds 1 and 2 the same way (same data, hold-out and b_dec init, checked by
hash against the seed-0 SAE) and applies the single-latent rule (``repro.qualifying_latents``:
decoder cosine ≥ 0.9 and activation correlation ≥ 0.7 with the same partner in each other
seed, on the held-out sae_train rows), as for the trained model's Freeze 1a picks
(``scripts/length_study.py``). Existing runs are reused, never overwritten.

Usage: python scripts/random_part_seeds.py --config configs/control/random_part_seeds.yaml
           [--sites L0,L1] [--run-id ID]

Outputs: SAEs under $JETSAE_DATA/sae/part_random_s0/<site>/topk_k8_x<e>_s<seed>_step90000/;
results/sae/part_random_s0/seeds/<run-id>/<site>_qualifying.csv and summary.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from jetsae import repro
from jetsae.provenance import load_config, write_run_info
from jetsae.sae import load_sae
from jetsae.sae_runs import load_site, make_splicer, run_dir_of, sae_config, train_eval


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--sites", default=None, help="comma list (default: all picks)")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    cc = load_config(args.config)
    cfg = load_config(cc["base"])
    tc, lr, pr, n_steps = cfg["train"], cfg["train"]["lr"], cc["part_run"], cc["n_steps"]
    sites = args.sites.split(",") if args.sites else list(cc["picks"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/sae") / pr / "seeds" / run_id
    write_run_info(out, args.config, sites=sites)
    t0 = time.time()
    sp = make_splicer(pr, cc["checkpoint"], cfg["splice"], device)
    rows = []
    for site in sites:
        k, e = cc["picks"][site]
        sd = load_site(pr, site, cfg, device)
        name0 = f"topk_k{k}_x{e}_s{cfg['seed']}_step{n_steps}"
        m0 = json.loads((run_dir_of(pr, site, name0) / "metrics.json").read_text())
        if m0["b_dec_init_sha256_16"] != sd.b0_sha:
            raise RuntimeError(f"{site}: b_dec init {sd.b0_sha} != seed-0 SAE's "
                               f"{m0['b_dec_init_sha256_16']}")
        print(f"{site}: {len(sd.X):,} train / {len(sd.X_ho):,} held-out rows; b_dec init "
              f"matches the seed-0 SAE ({sd.b0_sha})")
        rows.append({**{kk: v for kk, v in m0.items() if kk != "git"}, "control": "seed0"})
        for s in cc["extra_seeds"]:
            m = train_eval(sd, sp, sae_config(sd, tc, k, e, lr, seed=s, n_steps=n_steps),
                           f"topk_k{k}_x{e}_s{s}_step{n_steps}", f"seed{s}")
            rows.append({**{kk: v for kk, v in m.items() if kk != "git"}, "control": f"seed{s}"})
        saes = {s: load_sae(run_dir_of(pr, site, f"topk_k{k}_x{e}_s{s}_step{n_steps}")
                            / "weights.pt", device)[0]
                for s in [cfg["seed"], *cc["extra_seeds"]]}
        s0 = saes.pop(cfg["seed"])
        q = repro.qualifying_latents(s0, saes, sd.X_ho)
        q.to_csv(out / f"{site}_qualifying.csv", index=False)
        rows[-1]["n_qualifying"] = int(q.qualifies.sum())
        rows[-1]["qualifying_energy_share"] = float(q.energy[q.qualifies].sum() / q.energy.sum())
        print(f"{site}: {int(q.qualifies.sum())} of {len(q)} alive latents qualify "
              f"({time.time() - t0:.0f} s)")
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
        del sd
        torch.cuda.empty_cache()
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
