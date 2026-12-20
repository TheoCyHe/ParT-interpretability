"""How much of the activations' variation lies along each dense probe direction (DECISIONS.md,
Nov 27, item 5); discovery only.

For each site and each part B observable, within top jets and within QCD jets: fit the dense
ridge probe of part B (jet-mean activation, standardized features, α = 1, normal-score target)
on all jets of the class, turn its coefficients into a unit direction u in raw activation
space (coef_i / sd_i, normalized), and report the share of variance along u:
  share = uᵀ C u / trace(C),
for C = the covariance of single-particle activations (what the SAE is trained to rebuild;
all discovery particles, both classes) and of jet-mean activations within the class. For scale:
the shares of the site's top principal components (single particles) and 1/d for a random
direction. If a property's direction carries very little variation, an SAE that minimizes
reconstruction error has little reason to give it its own latent.

Usage: python scripts/probe_variance.py --config configs/atlas/full_L2.yaml
           --sites L0,L1,L2,L3,L4 [--run-id ID] [--n-jets N]

Outputs in results/atlas/<part_run>/<run-id>/probe_var/: probe_variance.csv, pcs.csv,
probe_variance.png, summary.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_jets import dense_pooled  # noqa: E402

from jetsae.analysis_data import load_jet_observables, open_site_acts  # noqa: E402
from jetsae.plotting import GRID, INK_2, SERIES, style  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sparse_probe import normal_scores  # noqa: E402

POPS = {"top": 1, "qcd": 0}


ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def probe_direction(X: np.ndarray, y: np.ndarray, alpha: float | None = 1.0
                    ) -> tuple[np.ndarray, float]:
    """Unit direction in raw feature space of ridge on standardized X (as part B's dense
    probe): coef_std / sd, normalized; constant columns get weight 0. alpha=None picks the
    penalty by 3-fold cross-validation over ALPHAS. Returns (u [d], alpha used)."""
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 0
    Xs = (X[:, keep] - mu[keep]) / sd[keep]
    yc = y - y.mean()
    if alpha is None:
        err = np.zeros(len(ALPHAS))
        for f in np.array_split(np.random.default_rng(0).permutation(len(y)), 3):
            tr = np.setdiff1d(np.arange(len(y)), f)
            G, g = Xs[tr].T @ Xs[tr], Xs[tr].T @ yc[tr]
            for i, a in enumerate(ALPHAS):
                c = np.linalg.solve(G + a * np.eye(len(G)), g)
                err[i] += ((yc[f] - Xs[f] @ c) ** 2).sum()
        alpha = ALPHAS[int(np.argmin(err))]
    coef = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ yc)
    w = np.zeros(X.shape[1])
    w[keep] = coef / sd[keep]
    return w / np.linalg.norm(w), float(alpha)


def covariance_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit direction of Cov(x, y) in raw space: how the activation moves with the property."""
    w = (X - X.mean(0)).T @ (y - y.mean())
    return w / np.linalg.norm(w)


def share_along(C: np.ndarray, u: np.ndarray) -> float:
    return float(u @ C @ u / np.trace(C))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--sites", default="L0,L1,L2,L3,L4")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--n-particles", type=int, default=2_000_000,
                    help="particles sampled for the single-particle covariance")
    args = ap.parse_args()
    cfg = load_config(args.config)
    jc = cfg["jet"]
    observables = jc["probe"].get("observables", jc["observables"])
    alpha = jc["probe"]["alpha"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "probe_var"
    write_run_info(out, args.config, sites=args.sites, n_jets=args.n_jets)
    t0 = time.time()
    obs = load_jet_observables(cfg["split"])
    rows, pcs = [], []
    for site in args.sites.split(","):
        view = open_site_acts(site, cfg["split"], cfg["part_run"])
        n = view.n_jets if args.n_jets is None else min(args.n_jets, view.n_jets)
        off = np.asarray(view.offsets[:n + 1])
        o = obs.iloc[:n]
        keep = np.isfinite(o[observables].to_numpy()).all(axis=1)
        rng = np.random.default_rng(cfg["seed"] + 21)
        pick = np.sort(rng.choice(int(off[-1]), min(args.n_particles, int(off[-1])),
                                  replace=False))
        P = np.asarray(view.acts[pick], np.float64)
        Cp = np.cov(P, rowvar=False)
        del P
        lam = np.sort(np.linalg.eigvalsh(Cp))[::-1]
        d = len(lam)
        pcs += [{"site": site, "pc": i + 1, "share": float(lam[i] / lam.sum())}
                for i in range(10)]
        J = dense_pooled(view.acts, off)                     # [n_jets, d] jet means
        for pop, lab in POPS.items():
            sel = keep & (o["label"].to_numpy() == lab)
            Cj = np.cov(J[sel], rowvar=False)
            for ob in observables:
                y = normal_scores(o[ob].to_numpy()[sel])
                u, _ = probe_direction(J[sel], y, alpha)
                ucv, a_cv = probe_direction(J[sel], y, None)
                uc = covariance_direction(J[sel], y)
                rows.append({"site": site, "observable": ob, "population": pop,
                             "share_particles": share_along(Cp, u),
                             "share_jet_means": share_along(Cj, u),
                             "share_particles_cv_probe": share_along(Cp, ucv),
                             "cv_alpha": a_cv,
                             "share_particles_covariance": share_along(Cp, uc),
                             "share_jet_means_covariance": share_along(Cj, uc),
                             "pc1_share_particles": float(lam[0] / lam.sum()),
                             "pc10_share_particles": float(lam[9] / lam.sum()),
                             "random_direction_share": 1.0 / d})
        print(f"[{time.time() - t0:5.0f} s] {site}: done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "probe_variance.csv", index=False, float_format="%.6f")
    pd.DataFrame(pcs).to_csv(out / "pcs.csv", index=False, float_format="%.6f")

    import matplotlib.pyplot as plt

    style()
    sites = list(dict.fromkeys(R.site))
    fig, axes = plt.subplots(1, len(sites), figsize=(2.6 * len(sites), 3.2), sharey=True,
                             layout="constrained", squeeze=False)
    for ax, site in zip(axes[0], sites, strict=True):
        g = R[R.site == site]
        for k, (pop, col) in enumerate((("top", SERIES[2]), ("qcd", SERIES[0]))):
            gg = g[g.population == pop]
            ax.scatter(np.arange(len(gg)) + (k - 0.5) * 0.2, gg.share_particles, s=14,
                       color=col, label=f"{pop} probe")
        lp = pd.DataFrame(pcs)
        lp = lp[lp.site == site].share.to_numpy()
        ax.axhline(lp[0], color=INK_2, linestyle="--", linewidth=1, label="PC1")
        ax.axhline(lp[9], color=INK_2, linestyle=":", linewidth=1, label="PC10")
        ax.axhline(1 / 128, color=GRID, linewidth=1.5, label="random direction")
        ax.set_yscale("log")
        ax.set_xticks(range(len(observables)), observables, rotation=60, ha="right",
                      fontsize=7)
        ax.set_title(site)
    axes[0, 0].set_ylabel("share of particle-level variance along the direction")
    axes[0, 0].legend(fontsize=6)
    fig.savefig(out / "probe_variance.png")
    plt.close(fig)

    piv = R.pivot_table(index="observable", columns=["population", "site"],
                        values="share_particles")
    md = ["# Variation along each probe direction\n",
          "For each site and property, the dense probe (part B) defines one direction in the "
          "128-number activation space. The table gives the share of the single-particle "
          "activations' variation that lies along that direction (1 = all of it). For "
          "scale: a random direction gets 1/128 = 0.008; the largest principal component "
          "(PC1) and the tenth (PC10) are listed below. Small shares mean the SAE, which is "
          "trained to rebuild the activations, gains little by giving that property a "
          "latent of its own.\n",
          "Caution: a lightly penalized probe leans on directions of small variation (that "
          "is how least squares works), which lowers its share by construction. So two "
          "other directions are given too: the same probe with its penalty chosen by "
          "cross-validation, and the covariance direction (how the activation moves with "
          "the property). Medians over the properties:\n",
          "| site | class | part B probe | probe, penalty by CV | covariance direction |",
          "|---|---|---|---|---|",
          *[f"| {s_} | {p_} | {g.share_particles.median():.5f} | "
            f"{g.share_particles_cv_probe.median():.5f} | "
            f"{g.share_particles_covariance.median():.4f} |"
            for (s_, p_), g in R.groupby(["site", "population"])],
          "",
          "Per property, part B probe direction:\n",
          "| property | " + " | ".join(f"{p} {s}" for p, s in piv.columns) + " |",
          "|---|" + "---|" * len(piv.columns)]
    for ob, r in piv.iterrows():
        md.append(f"| {ob} | " + " | ".join(f"{v:.4f}" for v in r) + " |")
    lp = pd.DataFrame(pcs).pivot(index="pc", columns="site", values="share")
    md += ["", "Principal components (share of single-particle variation):", "",
           "| site | PC1 | PC2 | PC5 | PC10 |", "|---|---|---|---|---|"]
    for s in lp.columns:
        md.append(f"| {s} | {lp.loc[1, s]:.3f} | {lp.loc[2, s]:.3f} | {lp.loc[5, s]:.3f} | "
                  f"{lp.loc[10, s]:.4f} |")
    md.append("\nJet-mean shares (variation of the jets' average activation within the class) "
              "are in `probe_variance.csv`. Figure: `probe_variance.png`.\n")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
