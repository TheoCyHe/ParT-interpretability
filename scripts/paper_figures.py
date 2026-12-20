"""Supplement figures (Figures S1-S6) from committed output tables only.

Reads the files listed under ``inputs`` in the config (all under ``results/``, all tracked by
git; the script refuses untracked inputs), draws six vector PDFs in one style and writes them,
with ``provenance.json`` (git hash, config, input files and their SHA-256), to ``out_dir``.
No values are hard-coded: every plotted number, reference line and annotation is read from an
input table. Where two tables hold the same number (e.g. a drop in the link, column ``shrink``,
in ``runs.csv.gz`` and in ``decisions/primary.csv``) the script checks that they agree.

The figures are drawn at their printed size: ``WIDTH`` is the supplement's text width, so the
LaTeX includes them unscaled and the fonts come out at the sizes set in ``STYLE``.

Usage: python scripts/paper_figures.py --config paper/supplement/figures.yaml [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jetsae.provenance import git_info, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colours (colour-blind safe). Each colour means one thing in every figure:
# vermilion = top jets, blue = QCD jets, purple = SAE latents, green = raw coordinates,
# grey = random controls, black = the real edit or the dense probe, dark grey = edits along a
# span, sky blue = the energy-flow polynomials.
TOP, QCD = "#D55E00", "#0072B2"
SAE, RAW, DENSE, RANDOM = "#CC79A7", "#009E73", "#000000", "#999999"
EFP, SPAN = "#56B4E9", "#555555"
WIDTH = 6.3  # inches: the text width (6.5 in at 1-inch margins), less a small allowance
HALF = 3.2   # inches: for a square panel that needs no more
DROP = r"$\Delta|\rho|$"  # the drop in a link (column ``shrink`` in the tables)

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def panel_label(ax, text: str) -> None:
    ax.text(-0.02, 1.02, text, transform=ax.transAxes, ha="right", va="bottom",
            fontweight="bold", fontsize=8)


def check_close(a: float, b: float, what: str, tol: float = 1e-4) -> None:
    if not np.isclose(a, b, atol=tol):
        raise ValueError(f"{what}: tables disagree ({a} vs {b})")


def tracked(paths: list[Path]) -> None:
    """Refuse inputs that git does not track (the working tree holds untracked results)."""
    rel = [str(p.relative_to(ROOT)).replace("\\", "/") for p in paths]
    try:
        out = subprocess.run(["git", "ls-files", "--", *rel], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return  # not a git checkout: nothing to check against
    missing = sorted(set(rel) - set(out))
    if missing:
        raise FileNotFoundError(f"inputs not committed: {missing}")


# ── Figure S1 ────────────────────────────────────────────────────────────────────────────

def fig_represented(inp: dict, cfg: dict, out: Path) -> dict:
    b = pd.read_csv(inp["baselines_k4"])
    b = b[b.site == cfg["site"]]
    obs = cfg["observables"]
    probes = [("dense", "dense probe (128 coordinates)", DENSE, "o"),
              ("raw_k4", "4 raw coordinates", RAW, "s"),
              ("sae_k4", "4 SAE latents", SAE, "D"),
              ("random_best_k4", "4 random latents", RANDOM, "^")]
    # SAE and random latents often land on the same value: draw them just above and just below
    # the row's line, so that both stay visible.
    dy = {"dense": 0.0, "raw_k4": 0.0, "sae_k4": 0.2, "random_best_k4": -0.2}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.15), sharey=True)
    for ax, (pop, name) in zip(axes, [("top", "top jets"), ("qcd", "QCD jets")], strict=True):
        d = b[b.population == pop].set_index("quantity")
        ys = np.arange(len(obs))[::-1]
        for y, q in zip(ys, obs, strict=True):
            vals = [d.loc[q, c] for c, *_ in probes]
            ax.plot([min(vals), max(vals)], [y, y], color="#DDDDDD", lw=2.2, zorder=1,
                    solid_capstyle="round")
            for (c, lab, col, m) in probes:
                ax.scatter(d.loc[q, c], y + dy[c], color=col, marker=m, s=20, zorder=3,
                           linewidths=0,
                           label=lab if y == ys[0] else None)
        ax.set_yticks(ys, [obs[q] for q in obs])
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(obs) - 0.4)
        ax.text(0.0, 1.0, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
                color=TOP if pop == "top" else QCD, fontweight="bold")
        ax.grid(axis="x", color="#EEEEEE", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel(r"probe $R^2$ on held-out jets (layer 4)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.12),
               handletextpad=0.3, columnspacing=1.4)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(out / "fig_S1_represented.pdf")
    plt.close(fig)
    t = b[(b.population == "top") & (b.quantity == "tau32")].iloc[0]
    return {"tau32_top_L4": {c: round(float(t[c]), 4) for c, *_ in probes}}


# ── Figure S2 ────────────────────────────────────────────────────────────────────────────

def fig_spans(inp: dict, cfg: dict, out: Path) -> dict:
    d = pd.read_csv(inp["span_details"])
    fig, ax = plt.subplots(figsize=(HALF, 2.9))
    lim = (0.2, 0.85)
    ax.plot(lim, lim, color="#666666", lw=0.8, dashes=(4, 2), zorder=1)
    for pop, col, m, name in [("top", TOP, "o", "top jets"), ("qcd", QCD, "s", "QCD jets")]:
        s = d[d.population == pop]
        ax.scatter(s.random_q, s.overlap, color=col, marker=m, s=14, linewidths=0,
                   label=name, zorder=3)
    n_above, n = int(d.above.sum()), len(d)
    ax.text(0.04, 0.95, f"{n_above} of {n} cases above the line", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel("overlap of random groups (95th percentile)")
    ax.set_ylabel("overlap of the four-latent span\nacross SAE seeds")
    ax.legend(loc="lower right", handletextpad=0.2)
    fig.savefig(out / "fig_S2_spans.pdf")
    plt.close(fig)
    return {"n_above": n_above, "n_cases": n, "median_overlap": round(float(d.overlap.median()), 4),
            "median_random_q95": round(float(d.random_q.median()), 4),
            "median_random_median": round(float(np.median(
                (d.random_median_s0_s1 + d.random_median_s0_s2) / 2)), 4)}


# ── shared: control strip ────────────────────────────────────────────────────────────────

def strip(ax, y: float, controls: np.ndarray, real: float, rng: np.random.Generator,
          real_color: str = DENSE) -> None:
    jit = rng.uniform(-0.22, 0.22, size=len(controls))
    ax.scatter(controls, y + jit, s=2.0, color=RANDOM, alpha=0.45, linewidths=0, zorder=2,
               rasterized=False)
    ax.plot([np.percentile(controls, 95)] * 2, [y - 0.3, y + 0.3], color="#555555", lw=0.8,
            zorder=3)
    ax.scatter([real], [y], marker="D", s=22, color=real_color, linewidths=0, zorder=4)


# ── Figure S3 ────────────────────────────────────────────────────────────────────────────

def fig_causal(inp: dict, cfg: dict, out: Path) -> dict:
    r = pd.read_csv(inp["rq3_runs"])
    prim = pd.read_csv(inp["rq3_primary"]).set_index("id")
    arms = [("P1", "shrink_tau32_top", r"erase $\tau_{32}$ (top)"),
            ("P2", "shrink_tau32_top", r"erase $\tau_{32}$ beyond mass, mult. (top)"),
            ("P3", "shrink_mass_qcd", r"erase mass (QCD)"),
            ("P4", "shrink_tau32_top", r"remove $\tau_{32}$ span (top)"),
            ("P5", "shrink_mass_qcd", r"remove mass span (QCD)")]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.2))
    res = {}
    for i, (aid, col, _lab) in enumerate(arms):
        y = len(arms) - 1 - i
        ctrl = r[(r.id == aid) & (r.role == "control")][col].to_numpy()
        real = float(r[(r.id == aid) & (r.role == "target")][col].iloc[0])
        check_close(real, prim.loc[aid, "shrink"], f"{aid} shrink")
        check_close(ctrl.max(), prim.loc[aid, "control_max"], f"{aid} control max")
        strip(ax, y, ctrl, real, rng)
        p = prim.loc[aid, "p"]
        ax.text(max(real + 0.02, ctrl.max() + 0.02), y, f"{real:.3f}  (p = {p:.3f})", va="center",
                fontsize=7.5)
        res[aid] = {"shrink": round(real, 4), "n_controls": len(ctrl),
                    "control_q95": round(float(np.percentile(ctrl, 95)), 4),
                    "control_max": round(float(ctrl.max()), 4), "p": round(float(p), 4)}
    ax.axhline(1.5, color="#DDDDDD", lw=0.6)
    ax.axvline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.set_yticks(range(len(arms))[::-1], [a[2] for a in arms])
    ax.set_xlim(-0.05, 0.98)
    ax.set_xlabel(r"drop in the link, $\Delta|\rho| = |\rho_\mathrm{before}| - "
                  r"|\rho_\mathrm{after}|$")
    fig.savefig(out / "fig_S3_causal.pdf")
    plt.close(fig)
    return res


# ── Figure S4 ────────────────────────────────────────────────────────────────────────────

def fig_directions(inp: dict, cfg: dict, out: Path) -> dict:
    c = pd.read_csv(inp["b2_controls"])
    v = json.loads(Path(inp["b2_values"]).read_text())
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(WIDTH, 2.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[1.5, 0.85], hspace=0.95,
                          wspace=0.42)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[:, 1])

    rows = [("b2_1", "shrink_tau32_top", "top direction 1:\n" r"$\tau_{32}$ link (top)"),
            ("b2_2", "shrink_mass_qcd", "QCD direction 2:\nmass link (QCD)")]
    res = {}
    for i, (arm, col, _lab) in enumerate(rows):
        y = len(rows) - 1 - i
        ctrl = c[(c.arm == arm) & (c.role == "control")][col].to_numpy()
        real = float(c[(c.arm == arm) & (c.role == "target")][col].iloc[0])
        check_close(real, v[f"{arm}_shrink"], f"{arm} shrink")
        strip(ax_a, y, ctrl, real, rng)
        ax_a.text(real + 0.02, y, f"{real:.3f}", va="center", fontsize=7.5)
        res[arm] = {"shrink": round(real, 4), "control_max": round(float(ctrl.max()), 4)}
    ax_a.set_yticks([1, 0], [r[2] for r in rows])
    ax_a.set_xlim(-0.03, 0.5)
    ax_a.axvline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax_a.set_xlabel(f"drop in the link, {DROP}")
    panel_label(ax_a, "a")

    ctrl = c[(c.arm == "b2_3") & (c.role == "control")]["dabs_top"].to_numpy()
    real = float(c[(c.arm == "b2_3") & (c.role == "target")]["dabs_top"].iloc[0])
    check_close(real, v["b2_3_dabs_top"], "b2_3 mean |dscore|")
    strip(ax_b, 0, ctrl, real, rng)
    ax_b.set_yticks([0], ["top direction 2\n(largest variance)"])
    ax_b.set_ylim(-0.5, 0.5)
    ax_b.set_xlabel(r"mean $|\Delta\,\mathrm{score}|$ in top jets (logit units)")
    panel_label(ax_b, "b")
    pct = float(np.mean(ctrl < real) * 100)
    res["b2_3"] = {"dabs_top": round(real, 4),
                   "control_q95": round(float(np.percentile(ctrl, 95)), 4),
                   "percentile": round(pct, 1)}

    for model, path, ls, mk in [("trained", inp["b2_spectrum_trained"], "-", "o"),
                                ("random-weight", inp["b2_spectrum_random"], (0, (4, 2)), "^")]:
        s = pd.read_csv(path)
        s = s[(s.scale == "natural") & (s.matrix == "Cp")]
        for pop, col, name in [("top", TOP, "top"), ("qcd", QCD, "QCD")]:
            q = s[s["pop"] == pop].sort_values("i").head(8)
            ax_c.plot(q.i, q.cum_share, ls=ls, color=col, marker=mk, ms=3, lw=1.0,
                      label=f"{model}, {name} jets")
            res[f"spectrum_{model}_{pop}_first"] = round(float(q.share.iloc[0]), 4)
            res[f"spectrum_{model}_{pop}_first3"] = round(float(q.cum_share.iloc[2]), 4)
    ax_c.set_ylim(0, 1.02)
    ax_c.set_xticks(range(1, 9))
    ax_c.set_xlabel("number of score-sensitive directions")
    ax_c.set_ylabel("cumulative share\nof the sensitivity")
    ax_c.legend(loc="lower right", ncol=1, handlelength=2.2)
    ax_c.grid(axis="y", color="#EEEEEE", lw=0.5)
    panel_label(ax_c, "c")
    fig.savefig(out / "fig_S4_directions.pdf")
    plt.close(fig)
    return res


# ── Figure S5 ────────────────────────────────────────────────────────────────────────────

def fig_not_packaged(inp: dict, cfg: dict, out: Path) -> dict:
    s = pd.read_csv(inp["b4_scan_L4"])
    parts = pd.read_csv(inp["b4_group_parts"]).set_index("part")
    claims = pd.read_csv(inp["b4_claims"]).set_index("check")
    v2 = json.loads(Path(inp["b2_values"]).read_text())
    fig = plt.figure(figsize=(WIDTH, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.75)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    res = {}
    for pop, dcol, scol, col, m, name in [
            ("top", "dmean_top", "shrink_tau32_top", TOP, "o", r"top jets: $\tau_{32}$ link"),
            ("qcd", "dmean_qcd", "shrink_mass_qcd", QCD, "s", "QCD jets: mass link")]:
        x = s[dcol].abs().clip(lower=1e-5)
        ax_a.scatter(x, s[scol], s=4, color=col, marker=m, alpha=0.55, linewidths=0,
                     label=name, zorder=2)
        res[f"max_latent_shrink_{pop}"] = round(float(s[scol].max()), 4)
    ref = [(v2["b2_1_shrink"], TOP, r"remove top direction 1 ($\tau_{32}$ link)"),
           (v2["b2_2_shrink"], QCD, "remove QCD direction 2 (mass link)")]
    for val, col, lab in ref:
        ax_a.axhline(val, color=col, lw=0.8, dashes=(4, 2), zorder=1)
        ax_a.text(1.2e-5, val + 0.012, f"{lab}: {val:.3f}", fontsize=7, color=col, va="bottom")
    offsets = {0: (-14, 15), 1: (-28, 6), 2: (12, 10), 3: (-2, 16)}  # label offsets, by position
    for j, lat in enumerate(cfg["label_latents"]):
        row = s[s.latent == lat].iloc[0]
        top_side = abs(row.dmean_top) >= abs(row.dmean_qcd)
        x = abs(row.dmean_top if top_side else row.dmean_qcd)
        y = row.shrink_tau32_top if top_side else row.shrink_mass_qcd
        ax_a.annotate(f"#{lat}", (x, y), xytext=offsets.get(j, (0, 9)), textcoords="offset points",
                      ha="center", fontsize=7,
                      arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "#444444"})
    ax_a.set_xscale("log")
    ax_a.set_xlim(1e-5, 3)
    ax_a.set_ylim(-0.02, 0.5)
    ax_a.set_xlabel(r"mean $|\Delta\,\mathrm{score}|$ when one layer-4 latent is switched off"
                    "\n(logit units)")
    ax_a.set_ylabel(f"drop in the link, {DROP}")
    ax_a.legend(loc="center left", bbox_to_anchor=(0.0, 0.55), handletextpad=0.2,
                markerscale=2.5)
    panel_label(ax_a, "a")

    group = cfg["group_565"]
    bars = [(f"switch off #{group[0]} group", parts.loc["group_uncentered", "shrink_tau32_top"]),
            ("switch off top 20 latents", claims.loc["b4_4_shrink", "value"]),
            ("(i) group's part of span", parts.loc["group_centered", "shrink_tau32_top"]),
            ("(ii) rest of span", parts.loc["nongroup_centered", "shrink_tau32_top"]),
            ("(iii) whole span", parts.loc["full_span", "shrink_tau32_top"])]
    check_close(bars[2][1], claims.loc["(i) group part, centered", "value"], "B4-6 (i)")
    check_close(bars[3][1], claims.loc["(ii) everything else in S, centered", "value"], "B4-6 (ii)")
    check_close(bars[4][1], claims.loc["(iii) full span removal", "value"], "B4-6 (iii)")
    ys = np.arange(len(bars))[::-1]
    cols = [SAE, SAE, SPAN, SPAN, SPAN]  # latents switched off; edits along the span (caption)
    ax_b.barh(ys, [b[1] for b in bars], height=0.62, color=cols, edgecolor="none")
    for y, (_, val) in zip(ys, bars, strict=True):
        ax_b.text(val + 0.01, y, f"{val:.3f}", va="center", fontsize=7.5)
    ax_b.axvline(v2["b2_1_shrink"], color=TOP, lw=0.8, dashes=(4, 2), zorder=3)
    ax_b.text(v2["b2_1_shrink"] + 0.008, ys[0],
              f"remove top\ndirection 1: {v2['b2_1_shrink']:.3f}", color=TOP, fontsize=7,
              va="center")
    ax_b.set_yticks(ys, [b[0] for b in bars])
    ax_b.set_xlim(0, 0.7)
    ax_b.set_xlabel(r"drop in the top-jet $\tau_{32}$ link, " + DROP)
    panel_label(ax_b, "b")
    res["bars"] = {b[0]: round(float(b[1]), 4) for b in bars}
    fig.savefig(out / "fig_S5_not_packaged.pdf")
    plt.close(fig)
    top10 = pd.read_csv(inp["b4_top10"])
    res["top10_raw"] = top10.iloc[0]["top10"]
    return res


# ── Figure S6 ────────────────────────────────────────────────────────────────────────────

def fig_beyond(inp: dict, cfg: dict, out: Path) -> dict:
    b3 = json.loads(Path(inp["b3_values"]).read_text())
    ver = pd.read_csv(inp["b3s_verdict"])
    fig = plt.figure(figsize=(WIDTH, 2.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.6)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    res = {}
    for y, pop in [(1, "top"), (0, "qcd")]:
        base = b3[f"b3_start_r2_{pop}"]
        gain = b3[f"b3_all181_r2_{pop}"] - base
        ax_a.barh(y, base, height=0.55, color="#555555", edgecolor="none",
                  label="18 observables" if y == 1 else None)
        ax_a.barh(y, gain, left=base, height=0.55, color=EFP, edgecolor="none",
                  label="+ 181 EFPs" if y == 1 else None)
        ax_a.barh(y, 1 - base - gain, left=base + gain, height=0.55, color="white",
                  edgecolor="#999999", lw=0.6, hatch="//////",
                  label="not captured" if y == 1 else None)
        ax_a.text(base / 2, y, f"{base:.3f}", ha="center", va="center", color="white",
                  fontsize=7.5)
        ax_a.text(1.01, y, f"+{gain:.4f}", ha="left", va="center", fontsize=7, color="#333333")
        res[pop] = {"r2": round(base, 4), "efp_gain": round(gain, 4)}
    ax_a.set_yticks([1, 0], ["top jets", "QCD jets"])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(-0.7, 1.7)
    ax_a.set_xlabel(r"within-class $R^2$ of the score (surrogate)")
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, handlelength=1.2,
                handletextpad=0.3, columnspacing=0.9, borderaxespad=0)
    panel_label(ax_a, "a")

    d = ver[(ver.target == "disagreement") & (ver.population == "top")].set_index("site")
    series = [("sae_r2", "few SAE latents", SAE),
              ("best_random_r2", "few random latents", RANDOM),
              ("dense_r2", "dense probe", DENSE),
              ("sae_all_ridge_r2", "all SAE latents (ridge)", "white")]
    sites = ["L3", "L4"]
    h = 0.19
    for j, (col, lab, colr) in enumerate(series):
        ys = np.array([1, 0]) + (1.5 - j) * h
        vals = [d.loc[s, col] for s in sites]
        hollow = colr == "white"  # all SAE latents: the SAE colour as a hatched outline
        ax_b.barh(ys, vals, height=h * 0.9, color=colr, edgecolor=SAE if hollow else "none",
                  lw=0.8 if hollow else 0, hatch="////" if hollow else None, label=lab)
        for y, val in zip(ys, vals, strict=True):
            ax_b.text(val + 0.006, y, f"{val:.3f}", va="center", fontsize=6.8)
    for y, s in zip([1, 0], sites, strict=True):
        margin = f"{d.loc[s, 'margin']:+.3f}".replace("-", "\u2212")
        ax_b.text(0.615, y + 1.5 * h,
                  f"margin {margin} (k = {int(d.loc[s, 'best_k'])})",
                  va="center", ha="right", fontsize=7)
        res[f"residual_{s}"] = {c: round(float(d.loc[s, c]), 4)
                                for c in ["best_k", "sae_r2", "best_random_r2", "margin",
                                          "dense_r2", "sae_all_ridge_r2"]}
    ax_b.set_yticks([1, 0], ["layer 3", "layer 4"])
    ax_b.set_xlim(0, 0.62)
    ax_b.set_xlabel(r"$R^2$ for the top-jet surrogate residual (score $-$ surrogate)")
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, handlelength=1.0,
                handletextpad=0.3, columnspacing=1.0, borderaxespad=0)
    panel_label(ax_b, "b")
    fig.savefig(out / "fig_S6_beyond.pdf")
    plt.close(fig)
    return res


FIGURES = [fig_represented, fig_spans, fig_causal, fig_directions, fig_not_packaged, fig_beyond]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="output directory (default: the config's out_dir)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    inp = {k: ROOT / v for k, v in cfg["inputs"].items()}
    tracked(list(inp.values()))
    out = Path(args.out) if args.out else ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    plotted = {f.__name__: f(inp, cfg, out) for f in FIGURES}
    prov = {"git": git_info(ROOT), "config": str(args.config),
            "inputs": {k: {"path": cfg["inputs"][k],
                           "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                       for k, p in inp.items()},
            "plotted": plotted}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str) + "\n",
                                         encoding="utf-8")
    print(json.dumps(plotted, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
