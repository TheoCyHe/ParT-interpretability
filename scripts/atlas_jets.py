"""Atlas parts A and B at one particle site (docs/ATLAS.md): single-latent jet-level
associations with nulls and matched-nuisance re-tests, and k-sparse vs dense probes.

Usage: python scripts/atlas_jets.py --config configs/atlas/pilot_L2.yaml [--run-id ID]
           [--parts A,B]

Inputs (guarded loaders, jetsae.analysis_data): the export's codes, token/jet tables and
qualifying list; observables/<split>.parquet; the site's activation cache (dense probe and
random dictionaries). Outputs in results/atlas/<part_run>/<run-id>/jets/:
  A_assoc.csv        qualifying latents × summaries × observables × populations: ρ, bootstrap
                     CI, matched-nuisance ρ, firing rate
  A_nulls.csv        per observable × population: best-of-N permutation null quantiles, the
                     best qualifying |ρ| and the best firing-rate-matched random |ρ|
  A_all_latents.csv.gz  point ρ (best summary) of every SAE and random-dictionary latent
  B_probe.csv        held-out R² by feature set, k, observable, population, draw
  B_chosen.csv       latents chosen by the k-sparse probe on the SAE dictionary
  A_*.png, B_*.png   figures; summary.md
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

from jetsae.analysis_data import (
    codes_root_of,
    load_code_tables,
    load_jet_observables,
    load_qualifying,
    open_codes,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import (
    boot_corr,
    cell_unit_ranks,
    encode_codes,
    eta_scores,
    jet_summaries,
    perm_null_max,
    random_topk_sae,
    rate_pool,
    spearman,
    std_ranks,
    strata,
    stratified_spearman,
    token_freq,
    tuning_curve,
    within_cell_ranks,
)
from jetsae.d1 import candidate_table
from jetsae.provenance import load_config, write_run_info
from jetsae.repro import freq_bin
from jetsae.sae import load_sae
from jetsae.sparse_probe import ksparse_curve, normal_scores, ridge_cv_r2, ridge_r2

POP = {"pooled": None, "top": 1, "qcd": 0}


def population(label: np.ndarray, name: str) -> np.ndarray:
    """Jets of a population; label −1 marks jets dropped everywhere (undefined observable)."""
    return label >= 0 if POP[name] is None else label == POP[name]


def stack(S: dict, cols: np.ndarray, summaries) -> tuple[np.ndarray, list]:
    """Feature matrix [n_jets, len(cols)·len(summaries)] and (latent, summary) per column."""
    X = np.concatenate([S[s][:, cols] for s in summaries], axis=1)
    names = [(int(c), s) for s in summaries for c in cols]
    return X, names


class RandomCodes:
    """Minimal CodeSet stand-in for random-dictionary codes (same offsets as the SAE's)."""

    def __init__(self, idx, val, offsets, n_latents):
        self.idx, self.val, self.offsets = idx, val, offsets
        self.manifest = {"n_latents": n_latents}

    n_jets = property(lambda self: len(self.offsets) - 1)
    n_tokens = property(lambda self: int(self.offsets[-1]))
    n_latents = property(lambda self: self.manifest["n_latents"])


def part_a(cfg, S, Srand, freq_tok, rfreq, qual, obs, label, out, rng):
    jc = cfg["jet"]
    summ = jc["summaries"]
    qlat = np.flatnonzero(qual)
    # firing-rate-matched random latents: per seed, nearest discovery token frequency
    rmatch = {}
    for seed, rf in rfreq.items():
        lf = np.log10(np.maximum(rf, 1e-12))
        avail = np.ones(len(rf), bool) & (rf > 0)
        pick = []
        for j in qlat:
            d = np.where(avail, np.abs(lf - np.log10(freq_tok[j])), np.inf)
            c = int(np.argmin(d))
            pick.append(c)
            avail[c] = False
        rmatch[seed] = np.array(pick)
    pd.DataFrame([{"seed": s, "sae_latent": int(j), "random_latent": int(r),
                   "sae_freq": freq_tok[j], "random_freq": rfreq[s][r]}
                  for s, m in rmatch.items() for j, r in zip(qlat, m, strict=True)]
                 ).to_csv(out / "A_random_match.csv", index=False)

    Xq, names = stack(S, qlat, summ)
    assoc, nulls, all_rows = [], [], []
    obs_names = jc["observables"]
    for pop in jc["populations"]:
        sel = population(label, pop)
        Rx = std_ranks(Xq[sel])
        Y = obs[obs_names].to_numpy()[sel]
        RY = np.concatenate([std_ranks(Y[:, i]) for i in range(len(obs_names))], axis=1)
        Rr = {seed: std_ranks(stack(Srand[seed], rmatch[seed], summ)[0][sel]) for seed in rmatch}
        for oi, obs_name in enumerate(obs_names):
            t0 = time.time()
            y, ry = Y[:, oi], RY[:, oi]
            rho = spearman(Rx, ry)
            boot = boot_corr(Rx, ry, jc["n_boot"], rng)
            lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
            null = perm_null_max(Rx, ry, jc["n_perm"], rng)
            nuis = {k: obs[k].to_numpy()[sel] for k in jc["nuisances"] if k != obs_name}
            cells = strata(nuis, jc["nuisances"])
            rho_m, info = stratified_spearman(Xq[sel], y, cells, jc["min_cell"])
            for c, (lat, s) in enumerate(names):
                assoc.append({"observable": obs_name, "population": pop, "latent": lat,
                              "summary": s, "rho": rho[c], "ci_lo": lo[c], "ci_hi": hi[c],
                              "rho_matched": rho_m[c], "freq": freq_tok[lat],
                              "freq_bin": int(freq_bin(np.array([freq_tok[lat]]))[0])})
            best_random, best_random_m = [], []
            for seed in rmatch:
                best_random.append(np.abs(spearman(Rr[seed], ry)).max())
                Xr = stack(Srand[seed], rmatch[seed], summ)[0][sel]
                rm, _ = stratified_spearman(Xr, y, cells, jc["min_cell"])
                best_random_m.append(np.abs(rm).max())
            nulls.append({"observable": obs_name, "population": pop, "n_jets": int(sel.sum()),
                          "n_candidates": len(names), "null_q50": np.quantile(null, 0.5),
                          "null_q95": np.quantile(null, 0.95),
                          "null_q99": np.quantile(null, 0.99), "null_max": null.max(),
                          "best_sae_abs_rho": np.abs(rho).max(),
                          "best_random_abs_rho_mean": np.mean(best_random),
                          "best_random_abs_rho_max": np.max(best_random),
                          "best_sae_abs_rho_matched": np.abs(rho_m).max(),
                          "best_random_abs_rho_matched_mean": np.mean(best_random_m),
                          "matched_cells_used": info["n_cells_used"],
                          "matched_jets_used": info["n_jets_used"]})
            print(f"A {obs_name:6s} {pop:6s} n={sel.sum():6d} best|rho| {np.abs(rho).max():.3f} "
                  f"null q99 {np.quantile(null, 0.99):.4f} random {np.max(best_random):.3f} "
                  f"({time.time() - t0:.0f} s)")
        # every alive latent (point ρ, best summary), SAE and random dictionaries; ranks of
        # each summary are computed once per population and used for all observables
        t0 = time.time()
        for name, SS, fr in [("sae", S, freq_tok)] + [(f"random_s{s}", Srand[s], rfreq[s])
                                                     for s in Srand]:
            alive = np.flatnonzero(fr > 0)
            best = np.zeros((len(alive), len(obs_names)))
            for s in summ:
                best = np.maximum(best, np.abs(std_ranks(SS[s][sel][:, alive]).T @ RY))
            for oi, obs_name in enumerate(obs_names):
                all_rows += [{"observable": obs_name, "population": pop, "dictionary": name,
                              "latent": int(a), "freq": fr[a], "best_abs_rho": b,
                              "qualifies": bool(name == "sae" and qual[a])}
                             for a, b in zip(alive, best[:, oi], strict=True)]
        print(f"A all latents, {pop}: {time.time() - t0:.0f} s")
    A = pd.DataFrame(assoc)
    A.to_csv(out / "A_assoc.csv", index=False, float_format="%.5f")
    N = pd.DataFrame(nulls)
    N.to_csv(out / "A_nulls.csv", index=False, float_format="%.5f")
    L = pd.DataFrame(all_rows)
    L.to_csv(out / "A_all_latents.csv.gz", index=False, float_format="%.5f",
             compression={"method": "gzip", "mtime": 0})
    return A, N, L


def part_b(cfg, S, Srand, dense, qual, obs, label, out, rng):
    jc, pc = cfg["jet"], cfg["jet"]["probe"]
    summ = jc["summaries"]
    n_lat = S[summ[0]].shape[1]
    X_sae, names = stack(S, np.arange(n_lat), summ)
    X_q, names_q = stack(S, np.flatnonzero(qual), summ)
    sets = {"sae_all": (X_sae, names), "sae_qualifying": (X_q, names_q)}
    for seed in Srand:
        sets[f"random_s{seed}"] = stack(Srand[seed], np.arange(n_lat), summ)
    rows, chosen_rows = [], []
    targets = ([(o, "normal_scores") for o in pc.get("observables", jc["observables"])]
               + [("mass", "raw")])
    for obs_name, transform in targets:
        y_all = obs[obs_name].to_numpy()
        for pop in jc["populations"]:
            sel = np.flatnonzero(population(label, pop))
            y = normal_scores(y_all[sel]) if transform == "normal_scores" else y_all[sel]
            for draw in range(pc["n_draws"]):
                t0 = time.time()
                perm = rng.permutation(len(sel))
                n_tr = int(pc["train_frac"] * len(sel))
                tr, te = sel[perm[:n_tr]], sel[perm[n_tr:]]
                ytr, yte = y[perm[:n_tr]], y[perm[n_tr:]]
                base = {"observable": obs_name, "transform": transform, "population": pop,
                        "draw": draw}
                rows.append({**base, "feature_set": "dense_ridge", "k": 128,
                             "r2": ridge_r2(dense[tr], ytr, dense[te], yte, pc["alpha"])})
                if transform == "raw":
                    continue
                r2cv, a_cv = ridge_cv_r2(X_sae[tr], ytr, X_sae[te], yte)
                rows.append({**base, "feature_set": "sae_all_ridge", "k": X_sae.shape[1],
                             "r2": r2cv, "alpha": a_cv})
                for fs, (X, nm) in sets.items():
                    curve, ch = ksparse_curve(X[tr], ytr, X[te], yte, pc["k_max"])
                    rows += [{**base, "feature_set": fs, "k": k + 1, "r2": v}
                             for k, v in enumerate(curve)]
                    if fs == "sae_all":
                        chosen_rows += [{**base, "order": i + 1, "latent": nm[c][0],
                                         "summary": nm[c][1], "qualifies": bool(qual[nm[c][0]])}
                                        for i, c in enumerate(ch)]
                print(f"B {obs_name:6s} {transform[:3]} {pop:6s} draw {draw} "
                      f"({time.time() - t0:.0f} s)")
    B = pd.DataFrame(rows)
    B.to_csv(out / "B_probe.csv", index=False, float_format="%.5f")
    C = pd.DataFrame(chosen_rows)
    C.to_csv(out / "B_chosen.csv", index=False)
    return B, C


def dense_pooled(acts: np.ndarray, offsets: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Mean over each jet's real tokens of the dense activations: [n_jets, d] float64."""
    out = np.empty((len(offsets) - 1, acts.shape[1]))
    for a in range(0, len(out), chunk):
        b = min(a + chunk, len(out))
        block = np.asarray(acts[offsets[a]:offsets[b]], np.float64)
        out[a:b] = (np.add.reduceat(block, offsets[a:b] - offsets[a], axis=0)
                    / np.diff(offsets[a:b + 1])[:, None])
    return out


def part_a_d1(cfg, S, Srand, freq_tok, rfreq, qual, obs, label, out):
    """Rule D1 scores (DECISIONS.md Nov 26): for each qualifying latent, observable and class,
    the matched-nuisance |rho| and eta (best summary) against the 95th percentile of the same
    score over its pool of rate-matched random latents (pooled over random dictionaries),
    plus a margin; tuning curves for the figure. Uses no random numbers."""
    jc = cfg["jet"]
    summ, margin, n_pool, nb = jc["summaries"], jc["d1_margin"], jc["pool_size"], jc["tuning_bins"]
    ns = len(summ)
    qlat = np.flatnonzero(qual)
    pools = {int(j): rate_pool(freq_tok[j], rfreq, n_pool) for j in qlat}
    union = sorted({m for p in pools.values() for m in p})
    col = {m: i for i, m in enumerate(union)}
    Xq = np.concatenate([S[s][:, qlat] for s in summ], axis=1)
    Xr = np.concatenate([np.stack([Srand[sd][s][:, j] for sd, j in union], axis=1)
                         for s in summ], axis=1)
    nq, nr = len(qlat), len(union)
    rows, curves = [], []
    for pop in ("top", "qcd"):
        sel = population(label, pop)
        xq, xr = Xq[sel], Xr[sel]
        by_key = {}
        for o in jc["observables"]:
            by_key.setdefault(tuple(k for k in jc["nuisances"] if k != o), []).append(o)
        for key, obs_list in by_key.items():
            t0 = time.time()
            cells = strata({k: obs[k].to_numpy()[sel] for k in key},
                           {k: jc["nuisances"][k] for k in key})
            Zq = within_cell_ranks(xq, cells, jc["min_cell"])
            Zr = within_cell_ranks(xr, cells, jc["min_cell"])
            for o in obs_list:
                y = obs[o].to_numpy()[sel]
                ry = cell_unit_ranks(y, cells, jc["min_cell"])
                rho_q = (Zq.T @ ry).reshape(ns, nq)
                sc = {"rho": (np.abs(rho_q), np.abs(Zr.T @ ry).reshape(ns, nr)),
                      "eta": (eta_scores(xq, y, nb, cells, jc["min_cell"]).reshape(ns, nq),
                              eta_scores(xr, y, nb, cells, jc["min_cell"]).reshape(ns, nr))}
                eta_raw = eta_scores(xq, y, nb).reshape(ns, nq)
                for i, j in enumerate(qlat):
                    r = {"observable": o, "population": pop, "latent": int(j),
                         "freq": freq_tok[j]}
                    pc = [col[m] for m in pools[int(j)]]
                    for name, (vq, vr) in sc.items():
                        best = int(np.argmax(vq[:, i]))
                        q95 = float(np.quantile(vr[:, pc].max(axis=0), 0.95))
                        r[f"{name}_m"] = float(vq[best, i])
                        r[f"{name}_summary"] = summ[best]
                        r[f"{name}_pool_q95"] = q95
                        r[f"{name}_threshold"] = q95 + margin
                        r[f"{name}_pass"] = bool(vq[best, i] >= q95 + margin)
                    r["rho_m_signed"] = float(rho_q[summ.index(r["rho_summary"]), i])
                    r["eta_unmatched"] = float(eta_raw[summ.index(r["eta_summary"]), i])
                    fr = [rfreq[sd][jj] for sd, jj in pools[int(j)]]
                    r["pool_freq_min"], r["pool_freq_max"] = min(fr), max(fr)
                    rows.append(r)
                # tuning curves (z-scored bin means) of the 3 qualifying latents with the
                # highest matched eta, and of their random pools (same summary)
                for i in np.argsort(-sc["eta"][0].max(axis=0))[:3]:
                    j = int(qlat[i])
                    si = int(np.argmax(sc["eta"][0][:, i]))
                    who = [("sae", xq[:, si * nq + i])] + [
                        (f"random_s{sd}_{jj}", xr[:, si * nr + col[(sd, jj)]])
                        for sd, jj in pools[j]]
                    for name, x in who:
                        c = tuning_curve(x, y, nb)
                        c = (c - x.mean()) / (x.std() or 1.0)
                        curves += [{"observable": o, "population": pop, "latent": j,
                                    "summary": summ[si], "who": name, "bin": b, "z_mean": v}
                                   for b, v in enumerate(c)]
            print(f"D1 {pop} {'x'.join(key)}: {len(obs_list)} observables "
                  f"({time.time() - t0:.0f} s)")
    D = pd.DataFrame(rows)
    D.to_csv(out / "A_d1.csv", index=False, float_format="%.5f")
    pd.DataFrame(curves).to_csv(out / "A_tuning.csv.gz", index=False, float_format="%.5f",
                                compression={"method": "gzip", "mtime": 0})
    # candidates: most jet observables mean something in both classes, so both must pass;
    # third-prong observables (jet.d1_top_only) need top jets only, because QCD jets have no
    # real third prong (DECISIONS.md, Nov 26, "positive control reframed ...")
    # with the full specification of each pair: classes, summary and sign per class
    # (DECISIONS.md, Nov 27, item 3; jetsae.d1.candidate_table)
    cand = candidate_table(D, cfg["site"], tuple(jc.get("d1_top_only", [])))
    cand.to_csv(out / "candidates.csv", index=False, float_format="%.4f")
    print(f"D1 candidates: {len(cand)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None, help="default: job<SLURM_JOB_ID> or local time")
    ap.add_argument("--parts", default="A,B",
                    help="A (all of part A, incl. D1), D1 (rule D1 only), B")
    ap.add_argument("--n-jets", type=int, default=None, help="first N jets only (dev runs)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    parts = set(args.parts.split(","))
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "jets"
    write_run_info(out, args.config, parts=sorted(parts), n_jets=args.n_jets)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    split, site = cfg["split"], cfg["site"]

    t0 = time.time()
    root = codes_root_of(cfg)                      # Freeze 1a export unless codes_subdir is set
    codes = open_codes(site, split, root).head(args.n_jets)
    tokens, jets = load_code_tables(split, root)
    obs = load_jet_observables(split)
    n = codes.n_jets
    tokens, jets, obs = tokens.iloc[:codes.n_tokens], jets.iloc[:n], obs.iloc[:n]
    if not (np.array_equal(jets["jet_id"], obs["jet_id"])
            and np.array_equal(tokens["jet_id"].to_numpy()[codes.offsets[:-1]], obs["jet_id"])):
        raise RuntimeError("codes, export tables and observables are not in the same jet order")
    # jets with an undefined (NaN) configured observable are dropped from every analysis
    keep = np.isfinite(obs[cfg["jet"]["observables"]].to_numpy()).all(axis=1)
    label = np.where(keep, obs["label"].to_numpy(), -1)
    print(f"dropped {int((~keep).sum())} jets with an undefined observable")
    qtab = load_qualifying(site, root).set_index("latent").reindex(range(codes.n_latents))
    qual = qtab["qualifies"].fillna(False).to_numpy(bool)
    S = jet_summaries(codes, tokens["pt"].to_numpy())
    freq_tok = token_freq(codes)
    print(f"{site}/{split}: {codes.n_jets:,} jets, {codes.n_tokens:,} tokens, "
          f"{qual.sum()} qualifying latents; summaries in {time.time() - t0:.0f} s")

    sae, _ = load_sae(sae_run_dir(site, root) / "sae.pt")
    view = open_site_acts(site, split, cfg["part_run"])
    if not np.array_equal(view.offsets[:n + 1], codes.offsets):
        raise RuntimeError("activation cache and codes disagree on tokens per jet")
    acts = view.acts[:codes.n_tokens]
    Srand, rfreq = {}, {}
    for seed in cfg["jet"]["random_dict_seeds"]:
        t1 = time.time()
        idx, val = encode_codes(random_topk_sae(sae, seed), acts)
        rc = RandomCodes(idx, val, codes.offsets, codes.n_latents)
        Srand[seed] = jet_summaries(rc, tokens["pt"].to_numpy())
        rfreq[seed] = token_freq(rc)
        print(f"random dictionary seed {seed}: {(rfreq[seed] > 0).sum()} alive latents "
              f"({time.time() - t1:.0f} s)")
    pd.DataFrame([{"dictionary": "sae", "latent": j, "freq": f} for j, f in enumerate(freq_tok)]
                 + [{"dictionary": f"random_s{s}", "latent": j, "freq": f}
                    for s, rf in rfreq.items() for j, f in enumerate(rf)]
                 ).to_csv(out / "freq.csv", index=False)

    if "A" in parts:
        part_a(cfg, S, Srand, freq_tok, rfreq, qual, obs, label, out, rng)
    if "A" in parts or "D1" in parts:
        part_a_d1(cfg, S, Srand, freq_tok, rfreq, qual, obs, label, out)
    if "B" in parts:
        dense = dense_pooled(acts, codes.offsets)
        part_b(cfg, S, Srand, dense, qual, obs, label, out, rng)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
