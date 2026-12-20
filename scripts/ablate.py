"""Atlas part E (docs/ATLAS.md): ablation machinery. Error-preserving edits of single latents
and latent groups at one particle site (zero, mean, dose-response rescaling), outcome = change
of each jet's top-vs-QCD logit, against firing-rate-matched control latents.

Built and tested on `discovery` only. The `causal` split stays locked (jetsae.guard) until
freeze-3; this script loads its jets through the guarded loader.

Usage: python scripts/ablate.py --config configs/atlas/pilot_L2.yaml [--run-id ID]

Outputs in results/atlas/<part_run>/<run-id>/ablation/:
  E_runs.csv      one row per (target, role = target | control_i, edit): mean Δlogit over all,
                  top and QCD jets, mean |Δlogit|, ΔAUC, share of jets changed, latents edited
  E_summary.csv   per target and edit: the target's value, the controls' mean/SD/min/max, the
                  target's rank among target + controls (1 = largest mean |Δlogit|), z-score
  E_check.csv     agreement of on-the-fly codes with the exported codes on the sampled jets
  E_dose.png, E_controls.png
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
from sklearn.metrics import roc_auc_score

from jetsae.ablation import control_groups, edit_intervention, matched_controls
from jetsae.analysis_data import (
    INACTIVE,
    load_analysis_jets,
    load_qualifying,
    open_codes,
    sae_run_dir,
)
from jetsae.forward import load_part, predict_logits, run_forward, set_fp32_precision
from jetsae.plotting import INK_2, SERIES, style
from jetsae.provenance import load_config, write_run_info
from jetsae.sae import load_sae
from jetsae.train import Tensors


def outcome(dl: np.ndarray, label: np.ndarray, base: np.ndarray) -> dict:
    return {"mean_dlogit": float(dl.mean()), "mean_dlogit_top": float(dl[label == 1].mean()),
            "mean_dlogit_qcd": float(dl[label == 0].mean()),
            "mean_abs_dlogit": float(np.abs(dl).mean()),
            "d_auc": float(roc_auc_score(label, base) - roc_auc_score(label, base + dl)),
            "frac_changed": float((np.abs(dl) > 1e-4).mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ac = cfg["ablation"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "ablation"
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    split, site = cfg["split"], cfg["site"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32 = set_fp32_precision()
    t_start = time.time()

    model, part_info = load_part(cfg["part_run"], device=device)
    sae, _ = load_sae(sae_run_dir(site) / "sae.pt", device=device)
    codes = open_codes(site, split)
    arrays = load_analysis_jets(split)
    if not np.array_equal(np.diff(codes.offsets), arrays.mask.sum(1)):
        raise RuntimeError("codes and analysis jets disagree on tokens per jet")
    # class-balanced random sample of jets (rows of the split)
    lab_all = arrays.label
    per = ac["n_jets"] // 2
    rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(lab_all == c), per, replace=False)
                                   for c in (0, 1)]))
    data = Tensors.from_arrays(arrays.subset(np.isin(np.arange(len(lab_all)), rows)), device)
    label = data.label.cpu().numpy()
    write_run_info(out, args.config, part=part_info, device=str(device), forward=fp32,
                   n_jets=len(rows))

    # label-free firing rates (held-out sae_train rows) for control matching; latent means
    # over all discovery tokens (zeros included) for mean ablation
    qtab = load_qualifying(site).set_index("latent").reindex(range(codes.n_latents))
    freq = qtab["freq"].fillna(0).to_numpy()
    # strength when on: mean z² over firing rows (∝ energy / rate; the constant factor drops
    # out of the log-scale, SD-scaled matching; DECISIONS.md Nov 26, item 9)
    strength = (qtab["energy"].fillna(0) / qtab["freq"].where(qtab["freq"] > 0)).fillna(0)
    strength = strength.to_numpy()
    idx = np.asarray(codes.idx).astype(np.int64)
    val = np.asarray(codes.val).astype(np.float64)
    live = idx != INACTIVE
    means = np.bincount(idx[live], weights=val[live], minlength=codes.n_latents) / codes.n_tokens

    # check: on-the-fly codes vs exported codes on the sampled jets
    same, n_tok = 0, 0
    for b in run_forward(model, data, ac["batch_size"], capture=(site,)):
        x = b.acts[site][b.mask]
        with torch.no_grad():
            top = torch.topk(sae.encode(x), sae.k, dim=-1).indices.cpu().numpy()
        jr = rows[b.idx.cpu().numpy()]
        exp = np.concatenate([idx[codes.offsets[j]:codes.offsets[j + 1]] for j in jr])
        same += int((np.sort(top, 1) == np.sort(exp, 1)).all(1).sum())
        n_tok += len(top)
    pd.DataFrame([{"n_tokens": n_tok, "frac_same_active_set": same / n_tok,
                   "device": str(device)}]).to_csv(out / "E_check.csv", index=False)
    print(f"on-the-fly vs exported codes: {same / n_tok:.4%} of {n_tok:,} tokens identical")

    with torch.no_grad():
        base = predict_logits(model, data, ac["batch_size"])
    print(f"{len(rows)} jets; base AUC {roc_auc_score(label, base):.5f} "
          f"({time.time() - t_start:.0f} s)")

    targets = ([(f"latent{j}", [int(j)]) for j in ac["singles"]]
               + [(g["name"], [int(j) for j in g["latents"]]) for g in ac["groups"]])
    edits = [("zero", 0.0), ("mean", 0.0)] + [("scale", a) for a in ac["doses"] if a != 0.0]
    runs = []
    for name, lat in targets:
        if len(lat) == 1:
            ctrl = [[int(c)] for c in matched_controls(freq, lat, ac["n_controls"], rng,
                                                       strength=strength)[0]]
        else:
            ctrl = [list(map(int, g)) for g in control_groups(freq, lat, ac["n_controls"], rng,
                                                              strength=strength)]
        sets = [("target", lat)] + [(f"control{i + 1}", c) for i, c in enumerate(ctrl)]
        t0 = time.time()
        for role, ls in sets:
            fires = np.isin(idx, ls).any(1)                      # per token, exported codes
            affected = np.array([fires[codes.offsets[j]:codes.offsets[j + 1]].any()
                                 for j in rows])
            for mode, alpha in edits:
                fn = edit_intervention(sae, ls, mode, alpha=alpha, means=means)
                with torch.no_grad():
                    lg = predict_logits(model, data, ac["batch_size"], interventions={site: fn})
                runs.append({"target": name, "role": role, "latents": " ".join(map(str, ls)),
                             "freq": float(np.mean(freq[ls])),
                             "strength": float(np.mean(strength[ls])), "edit": mode,
                             "alpha": alpha, **outcome(lg - base, label, base),
                             "n_affected": int(affected.sum()),
                             "mean_dlogit_affected": float((lg - base)[affected].mean())
                             if affected.any() else float("nan"),
                             "mean_abs_dlogit_affected": float(np.abs(lg - base)[affected].mean())
                             if affected.any() else float("nan")})
        print(f"{name}: {len(sets)} latent sets x {len(edits)} edits "
              f"({time.time() - t0:.0f} s)")
    R = pd.DataFrame(runs)
    R.to_csv(out / "E_runs.csv", index=False, float_format="%.6f")

    summ = []
    for (name, mode, alpha), g in R.groupby(["target", "edit", "alpha"], sort=False):
        t = g[g.role == "target"].iloc[0]
        c = g[g.role != "target"]
        for metric in ("mean_abs_dlogit", "mean_dlogit_top", "mean_dlogit_qcd",
                       "mean_abs_dlogit_affected"):
            vals = np.r_[t[metric], c[metric].to_numpy()]
            order = np.argsort(-np.abs(vals), kind="stable")
            summ.append({"target": name, "edit": mode, "alpha": alpha, "metric": metric,
                         "target_value": t[metric], "control_mean": c[metric].mean(),
                         "control_sd": c[metric].std(ddof=1), "control_min": c[metric].min(),
                         "control_max": c[metric].max(),
                         "target_rank_by_abs": int(np.flatnonzero(order == 0)[0]) + 1,
                         "n_sets": len(vals),
                         "z": (t[metric] - c[metric].mean()) / c[metric].std(ddof=1)})
    S = pd.DataFrame(summ)
    S.to_csv(out / "E_summary.csv", index=False, float_format="%.6f")

    import matplotlib.pyplot as plt

    style()
    names = [n for n, _ in targets]
    alphas = sorted({0.0, 1.0, *[a for a in ac["doses"]]})
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4),
                             layout="constrained", squeeze=False)
    for ax, name in zip(axes[0], names, strict=True):
        g = R[(R.target == name) & ((R.edit == "scale") | (R.edit == "zero"))].copy()
        g.loc[g.edit == "zero", "alpha"] = 0.0
        for col, color, lab in (("mean_dlogit_top", SERIES[1], "top jets"),
                                ("mean_dlogit_qcd", SERIES[0], "QCD jets")):
            for role, gg in g.groupby("role"):
                gg = gg.set_index("alpha")[col].reindex(alphas).fillna(0.0)
                if role == "target":
                    ax.plot(alphas, gg.values, color=color, marker="o", label=f"target, {lab}")
                else:
                    ax.plot(alphas, gg.values, color=color, alpha=0.15, linewidth=1)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xlabel("dose α (z → α z)")
        ax.set_ylabel("mean Δlogit")
        ax.set_title(f"{name} (thin: {ac['n_controls']} matched controls)")
        ax.legend(fontsize=7)
    fig.savefig(out / "E_dose.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.2),
                             layout="constrained", squeeze=False)
    labels_e = [f"{m}" if m != "scale" else f"α={a:g}" for m, a in edits]
    for ax, name in zip(axes[0], names, strict=True):
        g = R[R.target == name]
        for i, (mode, alpha) in enumerate(edits):
            e = g[(g.edit == mode) & (g.alpha == alpha)]
            c = e[e.role != "target"]["mean_abs_dlogit"].to_numpy()
            ax.scatter(np.full(len(c), i) + rng.uniform(-0.15, 0.15, len(c)), c, s=8,
                       color=INK_2, alpha=0.5)
            ax.scatter([i], e[e.role == "target"]["mean_abs_dlogit"], s=40, color=SERIES[2],
                       zorder=3)
        ax.set_xticks(range(len(edits)), labels_e)
        ax.set_yscale("log")
        ax.set_ylabel("mean |Δlogit|")
        ax.set_title(f"{name}: target (green) vs controls")
    fig.savefig(out / "E_controls.png")
    plt.close(fig)
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
