"""Structure of the forward-selected 4-latent groups ("fs4") at one particle site (DECISIONS.md,
Nov 27 "after the follow-ups", item 1, with the classification rule written there before any
counts were seen); `discovery` only.

For each property and class, and each dictionary (the SAE; the three random dictionaries built
from it), the fs4 group is chosen on the training half (part B's forward selection; first 4
distinct latents, each with the summary it was first chosen with). Reported per group:
  - members' trends (rising/falling), decoder projections on the property's pattern direction,
    mean decoder cosine between rising and falling members;
  - the signed combination (Σ rising − Σ falling standardized summaries): rank correlation and
    R² with the property on the test half, next to the best single member and the 4-member
    least-squares fit;
  - tuning-curve peaks (tenths of the property), whether they are distinct, their span, and
    whether one peaks inside the range; median pairwise co-firing (NPMI);
  - the class: tiles / push–pull / co-firing split / other (rule in DECISIONS.md).
With a random-weight ParT config (configs/atlas/random_L<i>.yaml) the same runs on that model's
SAE and activations, as a baseline.

Usage: python scripts/latent_structure.py --config configs/atlas/full_L3.yaml
           --extras configs/atlas/extras.yaml [--run-id ID] [--n-jets N] [--no-random-dicts]

Outputs in results/atlas/<part_run>/<run-id>/structure/: fs4_groups.csv (one row per group),
fs4_members.csv (one row per member).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_jets import dense_pooled, population  # noqa: E402
from discovery_baselines import load_site_inputs  # noqa: E402

from jetsae.atlas import random_topk_sae, std_ranks, tuning_curve  # noqa: E402
from jetsae.groups import cooccurrence, npmi, r2  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sparse_probe import forward_select, normal_scores  # noqa: E402

SUMM = ("mean", "max", "ptw")


def fs4_select(S: dict, rows: np.ndarray, y: np.ndarray, L: int, n: int = 4, k_search: int = 16):
    """First n distinct latents of forward selection on jets ``rows`` (features: every latent's
    mean, max, ptw), each with the summary it was first chosen with: [(latent, summary)]."""
    X = np.concatenate([S[s][rows] for s in SUMM], axis=1).astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    keep = np.flatnonzero(sd > 0)
    ch = forward_select((X[:, keep] - mu[keep]) / sd[keep], y - y.mean(), k_search)
    out, seen = [], set()
    for c in ch:
        c = int(keep[c])
        lat, s = c % L, SUMM[c // L]
        if lat not in seen:
            seen.add(lat)
            out.append((lat, s))
        if len(out) == n:
            break
    return out


def ols_test_r2(Xtr, ytr, Xte, yte) -> float:
    Xtr, Xte = np.atleast_2d(Xtr.T).T, np.atleast_2d(Xte.T).T
    mu = Xtr.mean(0)
    coef, *_ = np.linalg.lstsq(Xtr - mu, ytr - ytr.mean(), rcond=None)
    return r2(yte, (Xte - mu) @ coef + ytr.mean())


def classify(peaks, trends, proj, med_npmi) -> str:
    """The rule fixed in DECISIONS.md (Nov 27, "after the follow-ups") before the counts."""
    peaks, trends, proj = np.asarray(peaks), np.asarray(trends), np.asarray(proj)
    if (len(set(peaks.tolist())) == len(peaks) and peaks.max() - peaks.min() >= 5
            and ((peaks >= 1) & (peaks <= 8)).any() and med_npmi < 0):
        return "tiles"
    if (trends > 0).any() and (trends < 0).any() and np.all(np.sign(proj) == trends):
        return "push-pull"
    if np.all(trends == trends[0]) and med_npmi > 0:
        return "co-firing split"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--extras", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--no-random-dicts", action="store_true",
                    help="SAE only (e.g. for the random-weight ParT baseline)")
    args = ap.parse_args()
    cfg, ec = load_config(args.config), load_config(args.extras)
    sc = ec["subspaces"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "structure"
    write_run_info(out, args.config, extras=args.extras, n_jets=args.n_jets)
    shutil.copy2(args.extras, out / Path(args.extras).name)
    rng = np.random.default_rng(ec["seed"])
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:6.0f} s] {msg}", flush=True)

    ctx = load_site_inputs(cfg, args.n_jets, log, random_codes=not args.no_random_dicts)
    off, L = ctx.codes.offsets, ctx.codes.n_latents
    M = dense_pooled(ctx.acts, off)
    tok = np.sort(rng.choice(ctx.codes.n_tokens, min(sc["token_sample"], ctx.codes.n_tokens),
                             replace=False))
    dicts = {"sae": (ctx.sae.W_dec.detach().numpy(), ctx.codes.idx, ctx.S)}
    if not args.no_random_dicts:
        for s in ctx.rcodes:
            dicts[f"random_s{s}"] = (random_topk_sae(ctx.sae, s).W_dec.detach().numpy(),
                                     ctx.rcodes[s][0], ctx.Srand[s])
    NP = {}
    for name, (_, idx, _) in dicts.items():
        cnt, co, n = cooccurrence(np.asarray(idx[tok]), L)
        NP[name] = npmi(cnt, co, n)
    log(f"{ctx.site} ({cfg['part_run']}): co-activation done for {list(dicts)}")

    grows, mrows = [], []
    nb = sc["tuning_bins"]
    for q in ec["quantities"]:
        for pop in ec["populations"]:
            sel = np.flatnonzero(population(ctx.label, pop))
            yall = ctx.obs[q].to_numpy()[sel]
            y = normal_scores(yall)
            perm = np.random.default_rng([ec["seed"], 4]).permutation(len(sel))
            h = len(sel) // 2
            tri, tei = perm[:h], perm[h:]
            tr = sel[tri]
            Mt = M[tr] - M[tr].mean(0)
            p = Mt.T @ (y[tri] - y[tri].mean())
            p /= np.linalg.norm(p)
            for name, (W, _, S) in dicts.items():
                Wn = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-12)
                grp = fs4_select(S, tr, y[tri], L)
                X = np.stack([S[s][sel, j] for j, s in grp], axis=1).astype(np.float64)
                trend = np.sign(std_ranks(X[tri]).T @ std_ranks(y[tri])[:, 0])
                proj = np.array([Wn[:, j] @ p for j, _ in grp])
                mu, sd = X[tri].mean(0), X[tri].std(0)
                Z = (X - mu) / np.where(sd > 0, sd, 1.0)
                comb = Z @ trend
                rho_comb = float(std_ranks(comb[tei])[:, 0] @ std_ranks(y[tei])[:, 0])
                r2_comb = ols_test_r2(comb[tri], y[tri], comb[tei], y[tei])
                r2_single = [ols_test_r2(X[tri, i], y[tri], X[tei, i], y[tei])
                             for i in range(len(grp))]
                r2_all = ols_test_r2(X[tri], y[tri], X[tei], y[tei])
                peaks = [int(np.argmax(tuning_curve(X[:, i], yall, nb))) for i in range(len(grp))]
                lat = [j for j, _ in grp]
                pairs = [(a, b) for i, a in enumerate(lat) for b in lat[i + 1:]]
                npm = [float(NP[name][a, b]) for a, b in pairs]
                med = float(np.median(npm))
                rise, fall = [j for j, t in zip(lat, trend, strict=True) if t > 0], [
                    j for j, t in zip(lat, trend, strict=True) if t < 0]
                pp_cos = (float(np.mean([Wn[:, a] @ Wn[:, b] for a in rise for b in fall]))
                          if rise and fall else np.nan)
                cls = classify(peaks, trend, proj, med)
                grows.append({"site": ctx.site, "part_run": cfg["part_run"], "dictionary": name,
                              "quantity": q, "population": pop,
                              "latents": " ".join(map(str, lat)),
                              "summaries": " ".join(s for _, s in grp),
                              "n_rising": len(rise), "n_falling": len(fall),
                              "proj_sign_matches_trend": int(np.sum(np.sign(proj) == trend)),
                              "decoder_cos_rising_falling": pp_cos,
                              "rho_signed_combination": rho_comb,
                              "r2_signed_combination": r2_comb,
                              "r2_best_single_member": float(max(r2_single)),
                              "r2_fs4_least_squares": r2_all,
                              "peaks": " ".join(map(str, peaks)),
                              "distinct_peaks": len(set(peaks)),
                              "peak_span": max(peaks) - min(peaks),
                              "median_pair_npmi": med, "class": cls})
                mrows += [{"site": ctx.site, "part_run": cfg["part_run"], "dictionary": name,
                           "quantity": q, "population": pop, "latent": j, "summary": s,
                           "trend": int(trend[i]), "decoder_projection": float(proj[i]),
                           "peak": peaks[i], "r2_alone": float(r2_single[i]),
                           "freq": float(ctx.freq[j]) if name == "sae" else
                           float(ctx.rfreq[int(name[-1])][j])}
                          for i, (j, s) in enumerate(grp)]
            log(f"{q} {pop}: " + ", ".join(f"{g['dictionary']} {g['class']}"
                                          for g in grows[-len(dicts):]))
    G = pd.DataFrame(grows)
    G.to_csv(out / "fs4_groups.csv", index=False, float_format="%.4f")
    pd.DataFrame(mrows).to_csv(out / "fs4_members.csv", index=False, float_format="%.4f")
    print(G.groupby(["dictionary", "class"]).size().unstack(fill_value=0).to_string())
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
