"""Coverage curves, the rotation check and saved pattern directions at one particle site
(DECISIONS.md, Nov 27 "after the follow-ups", items 2-4); `discovery` only.

Item 2, coverage (``coverage_curves.csv``, ``coverage_k90.csv``): held-out R² of part B's
k-sparse probe (k = 1..16; forward selection on the training half; three 50/50 splits shared by
every feature set) for SAE latents, the three random dictionaries, PCA components, raw
coordinates and randomly rotated raw coordinates, with the dense probe (ridge on the jet-mean
activation) as the ceiling, and the smallest k reaching 90% of the dense R². Summaries matched in
number: every basis gets mean, max, ptw (``*3``); PCA and raw also with the minimum (``*4``),
as in FOLLOWUP section 4.

Item 3, is the raw basis special? (``rotation.csv``, ``kurtosis.csv``): the raw-coordinate
selection is repeated after random orthogonal rotations of the 128-number space; the excess
kurtosis (heavy tails) of each raw and rotated coordinate over particles; and how much of the
property's pattern direction lies on the 4 coordinates the probe picks first (share of its
squared length; 4/128 = 0.031 for 4 random coordinates).

Item 4, pattern directions for the RQ3 pilot (``patterns/patterns_<site>.npz`` + manifest):
per population (top, qcd, pooled) the particle-level mean and covariance of the activation
(what LEACE needs), and per property the cross-covariance of the activation with the property
standardized within the population (raw values, ``z``, and normal scores, ``ns``), at particle
level (each particle carries its jet's property) and at jet level (jet-mean activation).

Usage: python scripts/coverage.py --config configs/atlas/full_L3.yaml
           --extras configs/atlas/extras.yaml [--run-id ID] [--n-jets N]

Outputs in results/atlas/<part_run>/<run-id>/coverage/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_jets import population, stack  # noqa: E402
from discovery_baselines import load_site_inputs, splits_for  # noqa: E402

from jetsae.baselines import basis_summaries, top_pcs  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sparse_probe import forward_select, ksparse_curve, normal_scores, ridge_r2  # noqa: E402

K_MAX = 16
N_ROT = 3


def rotation(d: int, seed: int) -> np.ndarray:
    """A uniformly random orthogonal matrix [d, d] (QR of a Gaussian, signs fixed)."""
    A = np.random.default_rng([20261127, seed]).normal(size=(d, d))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def first_distinct(X, y, n_cols, n=4):
    """First n distinct coordinates (column % n_cols) of forward selection on (X, y)."""
    mu, sd = X.mean(0), X.std(0)
    keep = np.flatnonzero(sd > 0)
    out = []
    for c in forward_select((X[:, keep] - mu[keep]) / sd[keep], y - y.mean(), 16):
        c = int(keep[c]) % n_cols
        if c not in out:
            out.append(c)
        if len(out) == n:
            break
    return out


def save_patterns(ctx, cfg, out, log):
    """Item 4: activation mean/covariance and property cross-covariances, per population."""
    off, acts = ctx.codes.offsets, ctx.acts
    d = acts.shape[1]
    tok_jet = np.repeat(np.arange(ctx.n_jets), np.diff(off))
    props = cfg["jet"]["observables"]
    arrays, rows = {}, []
    pops = {"top": ctx.label == 1, "qcd": ctx.label == 0, "pooled": ctx.label >= 0}
    for pop, jm in pops.items():
        Y = {}
        for o in props:
            v = ctx.obs[o].to_numpy().astype(np.float64)
            z = np.zeros(ctx.n_jets)
            ns = np.zeros(ctx.n_jets)
            z[jm] = (v[jm] - v[jm].mean()) / v[jm].std()
            ns[jm] = normal_scores(v[jm])
            Y[f"{o}__z"], Y[f"{o}__ns"] = z, ns
        names = list(Y)
        Yj = np.stack([Y[k] for k in names], axis=1)                      # [n_jets, m]
        s1, s2, sxy, n = np.zeros(d), np.zeros((d, d)), np.zeros((d, len(names))), 0
        jets = np.flatnonzero(jm)
        jmean = np.zeros((len(jets), d))
        for a in range(0, len(jets), 4000):
            jb = jets[a:a + 4000]
            rows_t = np.concatenate([np.arange(off[j], off[j + 1]) for j in jb])
            x = np.asarray(acts[rows_t], np.float64)
            yy = Yj[tok_jet[rows_t]]
            s1 += x.sum(0)
            s2 += x.T @ x
            sxy += x.T @ yy
            n += len(x)
            cnt = np.diff(off)[jb]
            jmean[a:a + len(jb)] = np.add.reduceat(x, np.r_[0, np.cumsum(cnt)[:-1]], axis=0) / \
                cnt[:, None]
        mu = s1 / n
        cov = s2 / n - np.outer(mu, mu)
        ymean_tok = (Yj[jets] * np.diff(off)[jets][:, None]).sum(0) / n
        cross = sxy / n - np.outer(mu, ymean_tok)
        jmu = jmean.mean(0)
        jcross = (jmean - jmu).T @ (Yj[jets] - Yj[jets].mean(0)) / len(jets)
        arrays[f"{pop}__mean"] = mu.astype(np.float32)
        arrays[f"{pop}__cov"] = cov.astype(np.float32)
        arrays[f"{pop}__jetmean_mean"] = jmu.astype(np.float32)
        arrays[f"{pop}__jetmean_cov"] = np.cov(jmean, rowvar=False).astype(np.float32)
        for i, k in enumerate(names):
            arrays[f"{pop}__{k}__particle_cross"] = cross[:, i].astype(np.float32)
            arrays[f"{pop}__{k}__jet_cross"] = jcross[:, i].astype(np.float32)
        log(f"patterns {pop}: {n:,} particles, {len(jets):,} jets")
    pdir = out / "patterns"
    pdir.mkdir(parents=True, exist_ok=True)
    f = pdir / f"patterns_{ctx.site}.npz"
    np.savez(f, **arrays)
    for k, v in arrays.items():
        rows.append({"site": ctx.site, "array": k, "shape": "x".join(map(str, v.shape)),
                     "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()})
    pd.DataFrame(rows).to_csv(pdir / f"manifest_{ctx.site}.csv", index=False)
    (pdir / f"patterns_{ctx.site}.sha256").write_text(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n")
    return arrays


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--extras", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None)
    args = ap.parse_args()
    cfg, ec = load_config(args.config), load_config(args.extras)
    bc = ec["baselines"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "coverage"
    write_run_info(out, args.config, extras=args.extras, n_jets=args.n_jets)
    shutil.copy2(args.extras, out / Path(args.extras).name)
    rng = np.random.default_rng(ec["seed"])
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:6.0f} s] {msg}", flush=True)

    ctx = load_site_inputs(cfg, args.n_jets, log)
    off, acts, L = ctx.codes.offsets, ctx.acts, ctx.codes.n_latents
    d = acts.shape[1]
    save_patterns(ctx, cfg, out, log)

    pick = np.sort(rng.choice(len(acts), min(bc["pca_rows"], len(acts)), replace=False))
    sample = np.asarray(acts[pick], np.float64)
    mu, V, _ = top_pcs(sample)
    rots = [rotation(d, r) for r in range(1, N_ROT + 1)]
    krows = [{"basis": "raw", "coordinate": i, "excess_kurtosis": float(k)}
             for i, k in enumerate(kurtosis(sample, axis=0, fisher=True))]
    for r, Q in enumerate(rots, 1):
        krows += [{"basis": f"rotated{r}", "coordinate": i, "excess_kurtosis": float(k)}
                  for i, k in enumerate(kurtosis(sample @ Q, axis=0, fisher=True))]
    krows += [{"basis": "pca", "coordinate": i, "excess_kurtosis": float(k)}
              for i, k in enumerate(kurtosis((sample - mu) @ V, axis=0, fisher=True))]
    Kt = pd.DataFrame(krows)
    Kt.insert(0, "site", ctx.site)
    Kt.to_csv(out / "kurtosis.csv", index=False, float_format="%.4f")
    del sample
    four = ("mean", "max", "min", "ptw")
    Spca = basis_summaries(acts, off, ctx.pt, V, mu, four)
    Sraw = basis_summaries(acts, off, ctx.pt, None, None, four)
    sets = {"sae3": stack(ctx.S, np.arange(L), ("mean", "max", "ptw"))[0]}
    for s in ctx.Srand:
        sets[f"random_s{s}_3"] = stack(ctx.Srand[s], np.arange(L), ("mean", "max", "ptw"))[0]
    for nm, S_ in (("pca", Spca), ("raw", Sraw)):
        sets[f"{nm}3"] = np.concatenate([S_[s] for s in ("mean", "max", "ptw")], axis=1)
        sets[f"{nm}4"] = np.concatenate([S_[s] for s in four], axis=1)
    del Spca
    for r, Q in enumerate(rots, 1):
        Sr = basis_summaries(acts, off, ctx.pt, Q, None, ("mean", "max", "ptw"))
        sets[f"rotated{r}_3"] = np.concatenate([Sr[s] for s in ("mean", "max", "ptw")], axis=1)
    dense = Sraw["mean"].astype(np.float64)
    log(f"feature sets ready: {list(sets)}")

    rows, arows = [], []
    for q in ec["quantities"]:
        y_all = ctx.obs[q].to_numpy()
        for pop in ec["populations"]:
            sel = np.flatnonzero(population(ctx.label, pop))
            y = normal_scores(y_all[sel])
            for draw, (tri, tei) in enumerate(splits_for(sel, bc["n_draws"], bc["train_frac"],
                                                         rng)):
                t1 = time.time()
                tr, te = sel[tri], sel[tei]
                base = {"site": ctx.site, "quantity": q, "population": pop, "draw": draw}
                rows.append({**base, "feature_set": "dense_ridge", "k": 128,
                             "r2": ridge_r2(dense[tr], y[tri], dense[te], y[tei], 1.0)})
                for fs, X in sets.items():
                    curve, _ = ksparse_curve(X[tr], y[tri], X[te], y[tei], K_MAX)
                    rows += [{**base, "feature_set": fs, "k": k + 1, "r2": v}
                             for k, v in enumerate(curve)]
                if draw == 0:                     # alignment of picked coordinates with p
                    Mt = dense[tr] - dense[tr].mean(0)
                    p = Mt.T @ (y[tri] - y[tri].mean())
                    p /= np.linalg.norm(p)
                    for fs, bn, B in [("raw3", "raw", np.eye(d))] + [
                            (f"rotated{r}_3", f"rotated{r}", Q) for r, Q in enumerate(rots, 1)]:
                        pc = B.T @ p                                   # p in that basis
                        picked = first_distinct(sets[fs][tr], y[tri], d)
                        arows.append({**base, "basis": bn,
                                      "picked": " ".join(map(str, picked)),
                                      "pattern_share_on_picked": float((pc[picked] ** 2).sum()),
                                      "pattern_share_top4_possible": float(
                                          np.sort(pc ** 2)[::-1][:4].sum()),
                                      "kurtosis_picked_median": float(np.median(
                                          Kt[Kt.basis == bn].excess_kurtosis.to_numpy()[picked]))})
                log(f"{q} {pop} draw {draw} ({time.time() - t1:.0f} s)")
    C = pd.DataFrame(rows)
    C.to_csv(out / "coverage_curves.csv", index=False, float_format="%.5f")
    pd.DataFrame(arows).to_csv(out / "rotation.csv", index=False, float_format="%.5f")
    m = C.groupby(["quantity", "population", "feature_set", "k"]).r2.mean().reset_index()
    k90 = []
    for (q, pop), g in m.groupby(["quantity", "population"]):
        ceil = float(g[g.feature_set == "dense_ridge"].r2.iloc[0])
        for fs, h in g[g.feature_set != "dense_ridge"].groupby("feature_set"):
            hit = h[h.r2 >= 0.9 * ceil].k
            k90.append({"site": ctx.site, "quantity": q, "population": pop, "feature_set": fs,
                        "dense_r2": ceil, "k90": int(hit.min()) if len(hit) else np.nan,
                        "r2_k16": float(h[h.k == K_MAX].r2.iloc[0])})
    pd.DataFrame(k90).to_csv(out / "coverage_k90.csv", index=False, float_format="%.4f")
    (out / "rotations.json").write_text(json.dumps(
        {"seeds": [[20261127, r] for r in range(1, N_ROT + 1)],
         "note": "rotation(d, r) in scripts/coverage.py"}) + "\n")
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
