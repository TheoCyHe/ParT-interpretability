"""SAE reproducibility check at one site: train missing seeds, then compare seeds.

Usage: python scripts/repro_check.py --config configs/sae/repro_seed0.yaml --site L2
       (--site defaults to sites[$SLURM_ARRAY_TASK_ID])

For every arm that includes the site (Freeze 1 pick, smaller dictionaries, 3x longer
training): trains any SAE seed that does not exist yet (existing runs are reused, never
overwritten), then compares the seeds with jetsae.repro on the held-out sae_train rows.
Writes results/sae/part_seed0/repro/job<id>/<site>_summary.csv and <site>_bins.csv.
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

from jetsae import repro
from jetsae.provenance import load_config, write_run_info
from jetsae.sae import load_sae
from jetsae.sae_runs import load_site, make_splicer, run_dir_of, sae_config, train_eval

CRITERIA = ["nn0.7", "nn0.8", "nn0.9", "pb"]


def frac_in_bin(flag: np.ndarray, lat: dict, bi: int) -> float:
    """Share of one seed's alive latents in firing-frequency bin bi that match."""
    m = lat["alive"] & (repro.freq_bin(lat["freq"]) == bi)
    return float(flag[m].mean()) if m.any() else np.nan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--site", default=None)
    ap.add_argument("--results-dir", default="results/sae")
    args = ap.parse_args()
    rc = load_config(args.config)
    cfg = load_config(rc["base"])
    tc, lr = cfg["train"], cfg["train"]["lr"]
    site = args.site or rc["sites"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    out = Path(args.results_dir) / cfg["part_run"] / "repro" / (
        f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    write_run_info(out / site, args.config, site=site)
    t0 = time.time()
    sd = load_site(cfg["part_run"], site, cfg, device)
    sp = None
    summary, bins = [], []
    for arm, a in rc["arms"].items():
        if site not in a["sites"]:
            continue
        e = rc["picks"][site] if a["expansion"] == "pick" else a["expansion"]
        k = a["k"]
        names = {s: f"topk_k{k}_x{e}_s{s}{a.get('suffix', '')}" for s in rc["seeds"]}
        metrics = {}
        for s, name in names.items():
            path = run_dir_of(cfg["part_run"], site, name) / "metrics.json"
            if not path.exists():
                if sp is None:
                    sp = make_splicer(cfg["part_run"], cfg.get("checkpoint", "best"),
                                      cfg["splice"], device)
                train_eval(sd, sp, sae_config(sd, tc, k, e, lr, seed=s,
                                              n_steps=a.get("n_steps")), name, f"repro_{arm}")
            metrics[s] = json.loads(path.read_text())
            if metrics[s]["b_dec_init_sha256_16"] != sd.b0_sha:
                raise RuntimeError(f"{site} {name}: b_dec init differs from the sweep's")
        # per-seed latent data on held-out rows
        lat = {}
        for s, name in names.items():
            sae, _ = load_sae(run_dir_of(cfg["part_run"], site, name) / "weights.pt", device)
            st = repro.latent_stats(sae, sd.X_ho)
            enc, dec = repro.directions(sae)
            lat[s] = {"enc": enc, "dec": dec, "alive": st["freq"] > 0, **st}
        flags = {(sa, sb): repro.compare(lat[sa], lat[sb]) for sa, sb in permutations(lat, 2)}
        s0, others = rc["seeds"][0], rc["seeds"][1:]
        both = {c: np.logical_and.reduce([flags[(s0, o)][c] for o in others]) for c in CRITERIA}
        A0 = lat[s0]
        fvu = [metrics[s]["heldout_fvu"] for s in names]
        dce = [metrics[s]["d_ce"] for s in names]
        dauc = [metrics[s]["d_auc"] for s in names]
        for c in CRITERIA:
            pair = [flags[p][c][lat[p[0]]["alive"]].mean() for p in flags]
            summary.append({
                "site": site, "arm": arm, "k": k, "expansion": e,
                "n_steps": a.get("n_steps") or tc["particle"]["n_steps"], "criterion": c,
                "pair_frac_mean": np.mean(pair), "pair_frac_min": np.min(pair),
                "pair_frac_max": np.max(pair),
                "pair_freq_weighted": np.mean([repro.weighted(flags[p][c], lat[p[0]]["freq"],
                                                              lat[p[0]]["alive"]) for p in flags]),
                "pair_energy_weighted": np.mean([repro.weighted(
                    flags[p][c], lat[p[0]]["energy"], lat[p[0]]["alive"]) for p in flags]),
                "seed0_in_all_frac": both[c][A0["alive"]].mean(),
                "seed0_in_all_freq_weighted": repro.weighted(both[c], A0["freq"], A0["alive"]),
                "seed0_in_all_energy_weighted": repro.weighted(both[c], A0["energy"],
                                                               A0["alive"]),
                "n_alive_mean": np.mean([lat[s]["alive"].sum() for s in lat]),
                "fvu_mean": np.mean(fvu), "fvu_sd": np.std(fvu, ddof=1),
                "d_ce_mean": np.mean(dce), "d_ce_sd": np.std(dce, ddof=1),
                "d_auc_mean": np.mean(dauc), "d_auc_sd": np.std(dauc, ddof=1)})
            b0 = repro.freq_bin(A0["freq"])
            for bi, lab in enumerate(repro.FREQ_LABELS):
                m = A0["alive"] & (b0 == bi)
                pair_b = [frac_in_bin(flags[p][c], lat[p[0]], bi) for p in flags]
                bins.append({"site": site, "arm": arm, "criterion": c, "freq_bin": lab,
                             "n_latents_seed0": int(m.sum()),
                             "energy_share_seed0": float(A0["energy"][m].sum()
                                                         / A0["energy"][A0["alive"]].sum()),
                             "pair_frac_mean": float(np.nanmean(pair_b))
                             if not np.all(np.isnan(pair_b)) else np.nan,
                             "seed0_in_all_frac": float(both[c][m].mean()) if m.any()
                             else np.nan})
        pd.DataFrame(summary).to_csv(out / f"{site}_summary.csv", index=False)
        pd.DataFrame(bins).to_csv(out / f"{site}_bins.csv", index=False)
        row = pd.DataFrame(summary)
        print(row[row.arm == arm][["arm", "criterion", "pair_frac_mean", "pair_energy_weighted",
                                   "seed0_in_all_frac", "fvu_mean"]].to_string(index=False))
    print(f"{site}: done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
