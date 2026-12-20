"""C3 groundwork: does B1's 18-observable surrogate reproduce where jets sit on the class
token's curve? (C3 step 3; the optional extra of B1). Discovery only; declared as C3, so any
claim-worthy result belongs to freeze-2c, not freeze-2b.

By the project's definition (DECISIONS.md Nov 26 item 8a; discovery REPORT section 8) the
position along the curve at Cls1 is the logit, so at Cls1 this is B1's within-class R². What is
new here:
  1. geometric check: Spearman of each site's first principal component with the logit,
     within class (is the curve coordinate the logit at Cls0 too?);
  2. surrogate vs curve position at each site, within class (Spearman; linear R² of the
     position on the surrogate);
  3. off-curve residual (class token minus its mean in equal-count logit bins, as REPORT 8b):
     per-jet off-curve distance vs |ParT − surrogate|, within class.
The surrogate scores are B1's cross-fitted predictions (each jet predicted by a model that
never saw it), so every discovery jet is used.

Usage: python scripts/c3_curve_link.py --config configs/bottomup/c3_link.yaml [--run-id ID]
Outputs: results/bottomup/<part_run>/discovery/c3_link/<run-id>/
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("C3")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from jetsae.analysis_data import codes_dir, load_class_tokens, load_code_tables  # noqa: E402
from jetsae.b1 import r2  # noqa: E402
from jetsae.clscurve import arc_length  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402

CLASSES = (("top", 1), ("qcd", 0))


def rho(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def linear_r2(y: np.ndarray, x: np.ndarray) -> float:
    A = np.c_[np.ones(len(x)), x]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return r2(y, A @ coef)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_id = args.run_id or time.strftime("local-%Y%m%d-%H%M%S")
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "c3_link" / run_id
    out.mkdir(parents=True, exist_ok=True)
    root = codes_dir(cfg["codes_freeze"], cfg["part_run"])

    _, jets = load_code_tables("discovery", root=root)          # export order = token rows
    sur = pd.read_parquet(cfg["surrogate_scores"])
    m = jets[["jet_id", "label", "logit"]].merge(sur, on="jet_id", how="left",
                                                 validate="one_to_one", suffixes=("", "_b1"))
    if not np.allclose(m.loc[m.part_logit.notna(), "logit"],
                       m.loc[m.part_logit.notna(), "part_logit"], atol=1e-3):
        raise RuntimeError("B1 parquet logits disagree with the export")
    keep = m["surrogate_score"].notna().to_numpy()   # B1 dropped 1 jet (undefined observable)
    label = m["label"].to_numpy()
    logit = m["logit"].to_numpy(np.float64)
    s = m["surrogate_score"].to_numpy(np.float64)
    resid = logit - s

    # equal-count logit bins over the kept jets (REPORT 8b)
    nbin = cfg["residual_bins"]
    order = np.argsort(logit[keep], kind="stable")
    b = np.empty(int(keep.sum()), np.int64)
    b[order] = np.arange(len(order)) * nbin // len(order)

    rows, off_rows = [], []
    curves = {}
    for site in cfg["sites"]:
        X = load_class_tokens(site, "discovery", root=root).astype(np.float64)
        if len(X) != len(m):
            raise RuntimeError(f"{site}: {len(X)} rows vs {len(m)} jets")
        X = X[keep]
        Xc = X - X.mean(0)
        _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
        P = Xc @ Vt[:cfg["n_pcs"]].T
        lk, sk, yk, rk = logit[keep], s[keep], label[keep], resid[keep]
        if rho(P[:, 0], lk) < 0:
            P[:, 0] *= -1
        arc = arc_length(P, cfg["arc_nodes"], cfg["seed"])
        if rho(arc, lk) < 0:                       # orientation only (sign) uses the logit
            arc = arc.max() - arc
        curves[site] = arc
        means = np.stack([X[b == i].mean(0) for i in range(nbin)])
        R = X - means[b]
        off = np.linalg.norm(R, axis=1)
        share = float(((R - R.mean(0)) ** 2).sum() / (Xc ** 2).sum())
        for cname, c in (("pooled", None), *CLASSES):
            sel = np.ones_like(yk, bool) if c is None else yk == c
            rows.append({
                "site": site, "population": cname, "n": int(sel.sum()),
                "pc1_explained": float(sv[0] ** 2 / (sv ** 2).sum()),
                "rho_pc1_logit": rho(P[sel, 0], lk[sel]),
                "rho_pc1_surrogate": rho(P[sel, 0], sk[sel]),
                "r2_pc1_on_surrogate_linear": linear_r2(P[sel, 0], sk[sel]),
                "rho_arc_logit": rho(arc[sel], lk[sel]),
                "rho_arc_surrogate": rho(arc[sel], sk[sel]),
                "rho_logit_surrogate": rho(lk[sel], sk[sel]),
                "r2_logit_from_surrogate": r2(lk[sel], sk[sel]),
            })
            if c is not None:
                off_rows.append({
                    "site": site, "population": cname,
                    "off_curve_share_of_variance": share,
                    "rho_offcurve_abs_disagreement": rho(off[sel], np.abs(rk[sel])),
                    "rho_offcurve_signed_disagreement": rho(off[sel], rk[sel]),
                    "median_offcurve_top1pct_disagree": float(np.median(
                        off[sel][np.abs(rk[sel]) >= np.quantile(np.abs(rk[sel]), 0.99)])),
                    "median_offcurve_all": float(np.median(off[sel])),
                })
    T = pd.DataFrame(rows)
    Off = pd.DataFrame(off_rows)
    T.to_csv(out / "curve_vs_surrogate.csv", index=False, float_format="%.4f")
    Off.to_csv(out / "offcurve_vs_disagreement.csv", index=False, float_format="%.4f")
    print(T.round(4).to_string())
    print(Off.round(4).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from jetsae.plotting import style
    style()
    fig, axes = plt.subplots(len(cfg["sites"]), 2, figsize=(10, 4.2 * len(cfg["sites"])),
                             squeeze=False)
    yk, sk = label[keep], s[keep]
    for si, site in enumerate(cfg["sites"]):
        for ci, (cname, c) in enumerate(CLASSES):
            ax = axes[si, ci]
            sel = yk == c
            hb = ax.hexbin(sk[sel], curves[site][sel], gridsize=60, bins="log", mincnt=1,
                           cmap="viridis")
            ax.set(xlabel="B1 surrogate score (18 observables, held out)",
                   ylabel=f"{site} position along the curve (arc length)",
                   title=f"{site}, {cname} jets: ρ {rho(curves[site][sel], sk[sel]):.3f}")
            fig.colorbar(hb, ax=ax, label="jets")
    fig.tight_layout()
    fig.savefig(out / "fig_curve_vs_surrogate.png", dpi=150)
    plt.close(fig)
    (out / "summary.json").write_text(json.dumps(
        {"n_jets": int(keep.sum()), "n_dropped": int((~keep).sum()),
         "curve_vs_surrogate": T.to_dict(orient="records"),
         "offcurve_vs_disagreement": Off.to_dict(orient="records")}, indent=2) + "\n")
    write_run_info(out, args.config, surrogate_scores=cfg["surrogate_scores"])
    print(f"done → {out}")


if __name__ == "__main__":
    main()
