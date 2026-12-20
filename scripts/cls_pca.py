"""Atlas part D (docs/ATLAS.md): PCA of the class token (Cls0, Cls1) on the analysis split,
and what the leading components track (ParT logit, jet observables), pooled and within class.

Usage: python scripts/cls_pca.py --config configs/atlas/pilot_L2.yaml [--run-id ID]

Outputs in results/atlas/<part_run>/<run-id>/cls/:
  D_pca.csv      explained-variance ratio per component and site
  D_assoc.csv    Spearman ρ of each leading PC with the logit and each observable, by
                 population; R² of a linear fit of the logit on the first 1..n PCs
  D_pcs.png      PC1 vs PC2 coloured by class, and PC1 vs logit, per site
  D_assoc.png    ρ heatmaps (PCs × targets) per site and population
  D_logit.csv    Spearman ρ of the logit (the coordinate along the class token's curve) with
                 each observable, by population (DECISIONS.md Nov 26, item 8a)
  D_residual.csv appendix check (item 8b): the class token minus its mean in 100 equal-count
                 logit bins; share of variance left, and ρ of the residual's first PCs (fit
                 within class) with the observables. Descriptive only, never a source of
                 Freeze 2 candidates.
PC signs are fixed so that ρ(PC, logit) ≥ 0 on the pooled sample.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.analysis_data import load_class_tokens, load_code_tables, load_jet_observables
from jetsae.atlas import spearman, std_ranks
from jetsae.plotting import CLASS_COLORS, CLASS_NAMES, INK_2, style
from jetsae.provenance import load_config, write_run_info
from jetsae.sparse_probe import r2

POPS = {"pooled": None, "top": 1, "qcd": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cc = cfg["cls"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "cls"
    write_run_info(out, args.config)
    split = cfg["split"]
    _, jets = load_code_tables(split)
    obs = load_jet_observables(split)
    if not np.array_equal(jets["jet_id"], obs["jet_id"]):
        raise RuntimeError("jets table and observables are not in the same order")
    targets = ["logit", *cc["observables"]]
    T = pd.concat([jets[["logit"]], obs[cc["observables"]]], axis=1)
    keep = np.isfinite(T.to_numpy()).all(1)
    label = obs["label"].to_numpy()
    print(f"dropped {int((~keep).sum())} jets with an undefined target")

    import matplotlib.pyplot as plt

    style()
    n_pcs = cc["n_pcs"]
    var_rows, assoc_rows = [], []
    fig, axes = plt.subplots(len(cc["sites"]), 2, figsize=(9, 3.6 * len(cc["sites"])),
                             layout="constrained", squeeze=False)
    rng = np.random.default_rng(cfg["seed"])
    show = rng.choice(np.flatnonzero(keep), size=min(8000, int(keep.sum())), replace=False)
    pcs_by_site = {}
    for si, site in enumerate(cc["sites"]):
        X = load_class_tokens(site, split).astype(np.float64)
        Xc = X - X.mean(0)
        _, sv, Vt = np.linalg.svd(Xc[keep], full_matrices=False)
        ratio = sv**2 / (sv**2).sum()
        P = Xc @ Vt[:n_pcs].T
        logit = jets["logit"].to_numpy()
        for c in range(n_pcs):          # sign: positive correlation with the logit
            if spearman(std_ranks(P[keep, c]), std_ranks(logit[keep]))[0] < 0:
                P[:, c] *= -1
        pcs_by_site[site] = P
        var_rows += [{"site": site, "pc": c + 1, "explained": ratio[c],
                      "cumulative": ratio[:c + 1].sum()} for c in range(min(10, len(ratio)))]
        for pop, cls in POPS.items():
            sel = keep & (np.ones_like(keep) if cls is None else label == cls)
            RP = std_ranks(P[sel])
            for t in targets:
                rho = spearman(RP, std_ranks(T[t].to_numpy()[sel]))
                assoc_rows += [{"site": site, "population": pop, "pc": c + 1, "target": t,
                                "rho": rho[c]} for c in range(n_pcs)]
            y = logit[sel]
            for m in range(1, n_pcs + 1):
                A = np.c_[np.ones(sel.sum()), P[sel, :m]]
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
                assoc_rows.append({"site": site, "population": pop, "pc": m,
                                   "target": "logit_linear_r2_first_m_pcs",
                                   "rho": r2(y, A @ coef)})
        ax = axes[si, 0]
        for cls in (0, 1):
            s = show[label[show] == cls]
            ax.scatter(P[s, 0], P[s, 1], s=2, alpha=0.4, color=CLASS_COLORS[cls],
                       label=CLASS_NAMES[cls], rasterized=True)
        ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
        ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")
        ax.set_title(f"{site}: class token, first two PCs ({split}, 8k jets)")
        ax.legend(markerscale=4, loc="best")
        ax = axes[si, 1]
        for cls in (0, 1):
            s = show[label[show] == cls]
            ax.scatter(P[s, 0], logit[s], s=2, alpha=0.4, color=CLASS_COLORS[cls],
                       rasterized=True)
        ax.set_xlabel("PC1")
        ax.set_ylabel("ParT top-vs-QCD logit")
        ax.set_title(f"{site}: PC1 vs logit")
        print(f"{site}: explained variance {np.round(ratio[:n_pcs], 4)}")
    fig.savefig(out / "D_pcs.png")
    plt.close(fig)
    V = pd.DataFrame(var_rows)
    V.to_csv(out / "D_pca.csv", index=False, float_format="%.6f")
    D = pd.DataFrame(assoc_rows)
    D.to_csv(out / "D_assoc.csv", index=False, float_format="%.4f")

    fig, axes = plt.subplots(len(cc["sites"]), 3, figsize=(12, 2.9 * len(cc["sites"])),
                             layout="constrained", squeeze=False)
    for si, site in enumerate(cc["sites"]):
        for pi, pop in enumerate(POPS):
            M = (D[(D.site == site) & (D.population == pop) & D.target.isin(targets)]
                 .pivot(index="pc", columns="target", values="rho")[targets])
            ax = axes[si, pi]
            im = ax.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(targets)), targets, rotation=60, ha="right")
            ax.set_yticks(range(n_pcs), [f"PC{c + 1}" for c in range(n_pcs)])
            ax.grid(False)
            for (r, c), v in np.ndenumerate(M.to_numpy()):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(v) > 0.6 else INK_2)
            ax.set_title(f"{site}, {pop}: Spearman ρ")
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.savefig(out / "D_assoc.png")
    plt.close(fig)
    # 8a: the logit as the coordinate along the curve, with the observables
    logit = jets["logit"].to_numpy()
    lrows = []
    for pop, cls in POPS.items():
        sel = keep & (np.ones_like(keep) if cls is None else label == cls)
        rl = std_ranks(logit[sel])
        for t in cc["observables"]:
            lrows.append({"population": pop, "observable": t,
                          "rho": float(spearman(rl, std_ranks(T[t].to_numpy()[sel]))[0])})
    pd.DataFrame(lrows).to_csv(out / "D_logit.csv", index=False, float_format="%.4f")
    # 8b: residual off the curve (appendix check only)
    rrows = []
    nbin = cc.get("residual_bins", 100)
    order = np.argsort(logit[keep], kind="stable")
    b = np.empty(int(keep.sum()), np.int64)
    b[order] = np.arange(len(order)) * nbin // len(order)
    for site in cc["sites"]:
        X = load_class_tokens(site, split).astype(np.float64)[keep]
        means = np.stack([X[b == i].mean(0) for i in range(nbin)])
        R = X - means[b]
        share = float(((R - R.mean(0)) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())
        for pop, cls in (("top", 1), ("qcd", 0)):
            sel = label[keep] == cls
            Rc = R[sel] - R[sel].mean(0)
            _, sv, Vt = np.linalg.svd(Rc, full_matrices=False)
            P = Rc @ Vt[:n_pcs].T
            RP = std_ranks(P)
            for t in cc["observables"]:
                rho = spearman(RP, std_ranks(T[t].to_numpy()[keep][sel]))
                rrows += [{"site": site, "population": pop, "pc": c + 1,
                           "residual_var_share_of_total": share,
                           "pc_share_of_residual": float(sv[c] ** 2 / (sv**2).sum()),
                           "observable": t, "rho": float(rho[c])} for c in range(n_pcs)]
    pd.DataFrame(rrows).to_csv(out / "D_residual.csv", index=False, float_format="%.4f")
    print(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
