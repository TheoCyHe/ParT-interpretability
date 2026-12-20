"""Compute jet- and token-level observables for the SAE/analysis splits, with sanity plots.

Usage: python scripts/compute_observables.py --config configs/observables/default.yaml
           [--n-jets N] [--splits ...] [--out-dir DIR]

Writes <out-dir>/<split>.parquet and <split>_tokens.parquet (default out-dir
$JETSAE_DATA/observables; refuses to overwrite), and results/observables/<job>/ with
summary.csv (per observable: medians by class, single-observable AUC), checks.csv
(our mass, p_T and multiplicity vs the dataset's columns) and top-vs-QCD distribution plots.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from jetsae import paths
from jetsae.data import FILE_NAMES, load_exclusions, read_rows
from jetsae.observables import TARGETS, jet_observables, load_constituents, token_observables
from jetsae.plotting import CLASS_COLORS, CLASS_NAMES, INK_2, style
from jetsae.provenance import load_config, write_run_info

LABELS = {
    "mass": "jet mass [GeV]", "multiplicity": "constituents",
    "lead_pt_frac": "leading-constituent p_T fraction", "tau21": "τ21", "tau32": "τ32",
    "tau1": "τ1", "tau2": "τ2", "tau3": "τ3", "w_candidate_mass": "W-candidate mass [GeV]",
    "token_w_pair_frac": "fraction of tokens in W pair",
}
LOG_X = {"C2_b1", "C2_b2", "D2_b1", "D2_b2", "C3_b1", "C3_b2", "N3_b1", "N3_b2", "C1_b2"}


def dataset_checks(split_cfg: dict, df: pd.DataFrame, n_jets: int | None) -> dict:
    """Compare our mass, p_T and multiplicity with the dataset's own jet columns."""
    start = split_cfg["start"]
    stop = split_cfg["stop"] if n_jets is None else min(split_cfg["stop"], start + n_jets)
    t = read_rows(paths.raw_dir() / FILE_NAMES[split_cfg["file"]], start, stop,
                  ["jet_mass", "jet_pt", "jet_nparticles"]).to_pandas()
    t = t.iloc[(df["jet_id"] - paths.jet_id(split_cfg["file"], start)).to_numpy()]
    dm = np.abs(df["mass"].to_numpy() - t["jet_mass"].to_numpy())
    dpt = np.abs(df["jet_pt"].to_numpy() - t["jet_pt"].to_numpy()) / t["jet_pt"].to_numpy()
    return {"max_abs_mass_diff_gev": float(np.nanmax(dm)),   # the dataset has a NaN jet_mass
            "median_abs_mass_diff_gev": float(np.nanmedian(dm)),
            "n_dataset_mass_nan": int(np.isnan(t["jet_mass"].to_numpy()).sum()),
            "max_rel_pt_diff": float(dpt.max()),
            "multiplicity_equal": bool((df["multiplicity"].to_numpy()
                                        == t["jet_nparticles"].to_numpy()).all())}


def plot_distributions(df: pd.DataFrame, wmass: np.ndarray, tok: pd.DataFrame, out: Path,
                       split: str) -> None:
    import matplotlib.pyplot as plt

    style()
    cols = list(TARGETS) + ["w_candidate_mass", "token_w_pair_frac"]
    ncol = 4
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.3 * nrow), layout="constrained")
    wfrac = tok.groupby("jet_id")["w_pair"].mean().reindex(df["jet_id"]).to_numpy()
    y = df["label"].to_numpy()
    for ax, c in zip(axes.flat, cols, strict=False):
        extra = {"w_candidate_mass": wmass, "token_w_pair_frac": wfrac}
        x = extra[c] if c in extra else df[c].to_numpy(float)
        ok = np.isfinite(x) & ((x > 0) if c in LOG_X else True)
        lo, hi = np.quantile(x[ok], [0.001, 0.995])
        if c == "multiplicity":
            bins = np.arange(lo - 0.5, hi + 1.5, 2)
        elif c in LOG_X:
            bins = np.geomspace(max(lo, 1e-12), hi, 60)
        else:
            bins = np.linspace(lo, hi, 60)
        for lab in (0, 1):
            ax.hist(x[ok & (y == lab)], bins=bins, histtype="step", density=True,
                    color=CLASS_COLORS[lab], linewidth=1.6, label=CLASS_NAMES[lab])
        if c in LOG_X:
            from matplotlib.ticker import NullFormatter

            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
        if c == "w_candidate_mass":
            ax.axvline(80.4, color=INK_2, linewidth=0.8, linestyle=":")
        ax.set_xlabel(LABELS.get(c, c.replace("_b", ", β=")))
        ax.set_yticks([])
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper right")
    fig.suptitle(f"Observables, top vs QCD (normalized; {split}, {len(df):,} jets)",
                 fontsize=11)
    fig.savefig(out / "distributions.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits-config", default="configs/splits.yaml")
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--results-dir", default="results/observables")
    args = ap.parse_args()
    cfg = load_config(args.config)
    splits_cfg = load_config(args.splits_config)
    out_dir = Path(args.out_dir) if args.out_dir else paths.data_root() / "observables"
    out_dir.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID")
    res = Path(args.results_dir) / (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    write_run_info(res, args.config, observables_dir=str(out_dir), n_jets=args.n_jets)
    excl = load_exclusions()
    summary, checks = [], []
    for split in args.splits or cfg["splits"]:
        f_jet, f_tok = out_dir / f"{split}.parquet", out_dir / f"{split}_tokens.parquet"
        if f_jet.exists() or f_tok.exists():
            raise FileExistsError(f"{f_jet} exists; remove it by hand to regenerate")
        t0 = time.time()
        c = load_constituents(splits_cfg[split], args.n_jets, excl)
        df = jet_observables(c)
        tok, wmass = token_observables(c)
        df.to_parquet(f_jet, index=False)
        tok.to_parquet(f_tok, index=False)
        checks.append({"split": split, "n_jets": len(df), "n_tokens": len(tok),
                       "n_nan": int(df[list(TARGETS)].isna().sum().sum()),
                       **dataset_checks(splits_cfg[split], df, args.n_jets),
                       "seconds": round(time.time() - t0, 1)})
        print(checks[-1])
        if split == cfg["plot_split"]:
            plot_distributions(df, wmass, tok, res, split)
            y = df["label"].to_numpy()
            for col in TARGETS:
                x = df[col].to_numpy(float)
                ok = np.isfinite(x)
                summary.append({"observable": col, "median_qcd": np.median(x[ok & (y == 0)]),
                                "median_top": np.median(x[ok & (y == 1)]),
                                "auc_top_vs_qcd": roc_auc_score(y[ok], x[ok]),
                                "n_nan": int((~ok).sum())})
            summary.append({"observable": "w_candidate_mass",
                            "median_qcd": np.nanmedian(wmass[y == 0]),
                            "median_top": np.nanmedian(wmass[y == 1]),
                            "auc_top_vs_qcd": np.nan, "n_nan": int(np.isnan(wmass).sum())})
    pd.DataFrame(checks).to_csv(res / "checks.csv", index=False)
    if summary:
        s = pd.DataFrame(summary)
        s.to_csv(res / "summary.csv", index=False, float_format="%.6g")
        print(s.to_string(index=False))
    print(f"wrote {out_dir} and {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
