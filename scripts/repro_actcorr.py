"""Do decoder-matched latents fire on the same tokens? Activation correlation across seeds.

Usage: python scripts/repro_actcorr.py --config configs/sae/repro_seed0.yaml [--sites ...]

For the Freeze 1 picks: each alive latent of seed 0 is paired with its decoder nearest
neighbour among seed 1's alive latents; the Pearson correlation of their activations on the
held-out sae_train rows is binned by the pair's decoder cosine. Label-free. Writes
results/sae/part_seed0/repro/<job>/actcorr.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jetsae import repro
from jetsae.provenance import load_config, write_run_info
from jetsae.sae import load_sae
from jetsae.sae_runs import load_site, run_dir_of

COS_BINS = (-1.0, 0.7, 0.8, 0.9, 1.01)
COS_LABELS = ("<0.7", "0.7–0.8", "0.8–0.9", "≥0.9")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--sites", nargs="*", default=None)
    args = ap.parse_args()
    rc = load_config(args.config)
    cfg = load_config(rc["base"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    job = os.environ.get("SLURM_JOB_ID")
    out = Path("results/sae") / cfg["part_run"] / "repro" / (
        f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    write_run_info(out, args.config, mode="actcorr")
    rows = []
    for site in args.sites or rc["sites"]:
        t0 = time.time()
        sd = load_site(cfg["part_run"], site, cfg, device)
        e = rc["picks"][site]
        sae = {s: load_sae(run_dir_of(cfg["part_run"], site,
                                      f"topk_k8_x{e}_s{s}{rc.get('pick_suffix', '')}")
                           / "weights.pt", device)[0] for s in (0, 1)}
        st = {s: repro.latent_stats(sae[s], sd.X_ho) for s in sae}
        enc0, dec0 = repro.directions(sae[0])
        _, dec1 = repro.directions(sae[1])
        alive0, alive1 = st[0]["freq"] > 0, st[1]["freq"] > 0
        cos = dec0 @ dec1[alive1].T
        ia = np.flatnonzero(alive0)
        ib = np.flatnonzero(alive1)[cos[ia].argmax(1)]
        best = cos[ia].max(1)
        r = repro.activation_corr(sae[0], sae[1], ia, ib, sd.X_ho)
        b = np.digitize(best, COS_BINS[1:-1])
        for bi, lab in enumerate(COS_LABELS):
            m = b == bi
            rows.append({"site": site, "decoder_cos": lab, "n_latents": int(m.sum()),
                         "energy_share": float(st[0]["energy"][ia][m].sum()
                                               / st[0]["energy"][ia].sum()),
                         "act_corr_median": float(np.nanmedian(r[m])) if m.any() else np.nan,
                         "act_corr_q10": float(np.nanquantile(r[m], 0.1)) if m.any() else np.nan,
                         "act_corr_q90": float(np.nanquantile(r[m], 0.9)) if m.any() else np.nan,
                         "frac_corr_ge_0.7": float(np.nanmean(r[m] >= 0.7)) if m.any()
                         else np.nan})
        print(pd.DataFrame([x for x in rows if x["site"] == site]).to_string(index=False))
        print(f"{site}: {time.time() - t0:.0f} s")
        del sd
    pd.DataFrame(rows).to_csv(out / "actcorr.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
