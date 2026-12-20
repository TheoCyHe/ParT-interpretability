"""Atlas part C at one particle site (docs/ATLAS.md): per-particle AUROC of qualifying latents
for exclusive-k_T 3-subjet membership (one-vs-rest per subjet) and W-candidate-pair
membership (top jets only), within p_T-rank and ΔR-to-axis bins, with a Poisson bootstrap
over jets; firing-rate-matched random latents; the within-cell lift; and the dense
particle-level reference (DECISIONS.md, Nov 26).

Usage: python scripts/atlas_tokens.py --config configs/atlas/pilot_L2.yaml [--run-id ID]
           [--n-jets N]

Outputs in results/atlas/<part_run>/<run-id>/tokens/:
  C_auroc.csv    latent × label × population: AUROC four ways (bootstrap CI for the joint
                 rank × ΔR cells), precision, base rate, firing rate, within-cell lift;
                 dictionary = sae or random_s<seed> (one rate-matched random latent each)
  C_pool.csv     per qualifying latent × label × population: its score |2·AUC − 1| within
                 cells and lift, against the 95th percentile over its pool of rate-matched
                 random latents (3 random dictionaries); pass = score ≥ q95 + margin
  C_dense.csv    dense reference: logistic regression on the full activation vector, AUROC
                 within cells on held-out jets, with bootstrap CI
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from jetsae.analysis_data import (
    INACTIVE,
    load_code_tables,
    load_qualifying,
    load_token_observables,
    open_codes,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import encode_codes, random_topk_sae, rate_pool
from jetsae.provenance import load_config, write_run_info
from jetsae.sae import load_sae
from jetsae.token_auc import SparseScore, bin_edges_index, stratum_totals
from jetsae.tokens import dr_axis

STRATIFICATIONS = ("none", "rank", "dr", "rank_dr")


def firing(idx: np.ndarray, val: np.ndarray, latent: int) -> tuple[np.ndarray, np.ndarray]:
    """Token indices where the latent is active, and its activations there."""
    rows, slots = np.nonzero(idx == latent)
    v = val[rows, slots].astype(np.float64)
    keep = v > 0
    return rows[keep], v[keep]


def lift(ftok: np.ndarray, lab: np.ndarray, w: np.ndarray, strata: np.ndarray,
         W_pos: np.ndarray, W_neg: np.ndarray) -> float:
    """Within-cell lift: positives among the latent's firing tokens divided by the number
    expected from the base rate of each firing token's cell (1 = no preference)."""
    p_cell = W_pos / np.maximum(W_pos + W_neg, 1e-300)
    ww = w[ftok]
    exp = (ww * p_cell[strata[ftok]]).sum()
    return float((ww * lab[ftok]).sum() / exp) if exp > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None, help="first N jets only (dev runs)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc = cfg["tokens"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "tokens"
    write_run_info(out, args.config, n_jets=args.n_jets)
    rng = np.random.default_rng(cfg["seed"])
    split, site = cfg["split"], cfg["site"]
    t_start = time.time()

    codes = open_codes(site, split).head(args.n_jets)
    n_tok, n_jets = codes.n_tokens, codes.n_jets
    tokens, jets = load_code_tables(split)
    tobs = load_token_observables(split)
    tokens, tobs, jets = tokens.iloc[:n_tok], tobs.iloc[:n_tok], jets.iloc[:n_jets]
    if not (np.array_equal(tokens["jet_id"], tobs["jet_id"])
            and np.array_equal(tokens["rank"], tobs["rank"])):
        raise RuntimeError("token tables are not in the same order")
    tok_jet = codes.token_jet
    tok_label = jets["label"].to_numpy()[tok_jet]
    rank_bin = bin_edges_index(tokens["rank"].to_numpy(), tc["rank_edges"])
    dr_bin = bin_edges_index(dr_axis(tokens["deta"].to_numpy(), tokens["dphi"].to_numpy()),
                             tc["dr_edges"])
    n_dr = len(tc["dr_edges"])
    strat = {"none": np.zeros(n_tok, np.int64), "rank": rank_bin.astype(np.int64),
             "dr": dr_bin.astype(np.int64), "rank_dr": (rank_bin * n_dr + dr_bin).astype(np.int64)}
    n_strata = {k: int(v.max()) + 1 for k, v in strat.items()}

    sub = tobs["subjet3"].to_numpy()
    labels = {}       # (label name, population) -> 0/1 per token, population mask
    for pop, cls in (("top", 1), ("qcd", 0)):
        if pop not in tc["populations"]:
            continue
        for s in range(3):
            labels[(f"subjet{s}", pop)] = ((sub == s).astype(float), tok_label == cls)
    labels[("w_pair", "top")] = (tobs["w_pair"].to_numpy().astype(float), tok_label == 1)

    idx = np.asarray(codes.idx)
    val = np.asarray(codes.val)
    qtab = load_qualifying(site).set_index("latent").reindex(range(codes.n_latents))
    qlat = np.flatnonzero(qtab["qualifies"].fillna(False).to_numpy(bool))
    freq = np.bincount(idx[idx != INACTIVE].astype(np.int64), minlength=codes.n_latents) / n_tok

    # random dictionaries: one rate-matched latent of the first (as in the first pilot), and
    # a pool of rate-matched latents over all of them
    sae, _ = load_sae(sae_run_dir(site) / "sae.pt")
    view = open_site_acts(site, split, cfg["part_run"])
    if not np.array_equal(view.offsets[:n_jets + 1], codes.offsets):
        raise RuntimeError("activation cache and codes disagree on tokens per jet")
    acts = view.acts[:n_tok]
    rcodes, rfreqs = {}, {}
    for sd in cfg["jet"]["random_dict_seeds"]:
        ri, rv = encode_codes(random_topk_sae(sae, sd), acts)
        rcodes[sd] = (ri, rv)
        rfreqs[sd] = np.bincount(ri[ri != INACTIVE].astype(np.int64),
                                 minlength=codes.n_latents) / n_tok
    rseed = cfg["jet"]["random_dict_seeds"][0]
    ridx, rval = rcodes[rseed]
    rfreq = rfreqs[rseed]
    avail = rfreq > 0
    rmatch = []
    for j in qlat:
        d = np.where(avail, np.abs(np.log10(np.maximum(rfreq, 1e-12)) - np.log10(freq[j])), np.inf)
        c = int(np.argmin(d))
        rmatch.append(c)
        avail[c] = False
    print(f"{n_jets:,} jets, {n_tok:,} tokens, {len(qlat)} qualifying latents; "
          f"{len(rcodes)} random dictionaries encoded ({time.time() - t_start:.0f} s)")

    tot_joint = {key: stratum_totals(lab, strat["rank_dr"], pm.astype(float),
                                     n_strata["rank_dr"]) for key, (lab, pm) in labels.items()}
    latents = ([("sae", int(j), *firing(idx, val, j)) for j in qlat]
               + [(f"random_s{rseed}", int(r), *firing(ridx, rval, r)) for r in rmatch])
    rows = []
    for dictionary, lat, ftok, fval in latents:
        scores = {k: SparseScore.build(ftok, fval, strat[k]) for k in STRATIFICATIONS}
        for (lname, pop), (lab, pmask) in labels.items():
            w = pmask.astype(float)
            row = {"dictionary": dictionary, "latent": lat, "label": lname, "population": pop,
                   "token_freq": (freq if dictionary == "sae" else rfreq)[lat],
                   "fire_rate_pop": float(w[ftok].sum() / w.sum()),
                   "base_rate": float((w * lab).sum() / w.sum()),
                   "precision": scores["none"].precision(lab, w)}
            for k in STRATIFICATIONS:
                row[f"auc_{k}"] = scores[k].auc(lab, w, *stratum_totals(lab, strat[k], w,
                                                                       n_strata[k]))
            row["lift_rank_dr"] = lift(ftok, lab, w, strat["rank_dr"], *tot_joint[(lname, pop)])
            rows.append(row)
    df = pd.DataFrame(rows)
    print(f"point estimates done ({time.time() - t_start:.0f} s)")

    # Poisson bootstrap over jets for the joint stratification
    t0 = time.time()
    k = "rank_dr"
    boots = {key: [] for key in range(len(df))}
    built = [SparseScore.build(ftok, fval, strat[k]) for _, _, ftok, fval in latents]
    keys = list(labels)
    for _ in range(tc["n_boot"]):
        wj = rng.poisson(1.0, n_jets).astype(float)[tok_jet]
        tot = {key: stratum_totals(labels[key][0], strat[k], wj * labels[key][1], n_strata[k])
               for key in keys}
        r = 0
        for sp in built:
            for key in keys:
                lab, pmask = labels[key]
                boots[r].append(sp.auc(lab, wj * pmask, *tot[key]))
                r += 1
    ci = np.array([np.nanquantile(boots[r], [0.025, 0.975]) for r in range(len(df))])
    df["auc_rank_dr_lo"], df["auc_rank_dr_hi"] = ci[:, 0], ci[:, 1]
    print(f"bootstrap ({tc['n_boot']} replicates) done ({time.time() - t0:.0f} s)")
    df.to_csv(out / "C_auroc.csv", index=False, float_format="%.5f")

    # random pools (no random numbers): score = |2·AUC − 1| within rank × ΔR cells, and lift
    t0 = time.time()
    pools = {int(j): rate_pool(freq[j], rfreqs, cfg["jet"]["pool_size"]) for j in qlat}
    union = sorted({m for p in pools.values() for m in p})
    pool_vals = {}
    for sd, j in union:
        ftok, fval = firing(*rcodes[sd], j)
        sp = SparseScore.build(ftok, fval, strat[k])
        for key, (lab, pmask) in labels.items():
            w = pmask.astype(float)
            pool_vals[(sd, j, key)] = (abs(2 * sp.auc(lab, w, *tot_joint[key]) - 1),
                                       lift(ftok, lab, w, strat[k], *tot_joint[key]))
    margin = cfg["jet"]["d1_margin"]
    prow = []
    for _, r in df[df.dictionary == "sae"].iterrows():
        key = (r.label, r.population)
        pv = np.array([pool_vals[(sd, j, key)] for sd, j in pools[int(r.latent)]])
        q95 = np.nanquantile(pv, 0.95, axis=0)
        score = abs(2 * r.auc_rank_dr - 1)
        prow.append({"latent": int(r.latent), "label": r.label, "population": r.population,
                     "token_freq": r.token_freq, "score": score, "score_pool_q95": q95[0],
                     "score_pass": bool(score >= q95[0] + margin), "lift": r.lift_rank_dr,
                     "lift_pool_q95": q95[1]})
    pd.DataFrame(prow).to_csv(out / "C_pool.csv", index=False, float_format="%.5f")
    print(f"random pools: {len(union)} random latents ({time.time() - t0:.0f} s)")

    # dense reference: logistic regression on the full activation vector (own random stream)
    t0 = time.time()
    drng = np.random.default_rng(cfg["seed"] + 1)
    test_jet = np.zeros(n_jets, bool)
    test_jet[drng.permutation(n_jets)[: n_jets // 2]] = True
    is_test = test_jet[tok_jet]
    drows = []
    for (lname, pop), (lab, pmask) in labels.items():
        tr = np.flatnonzero(pmask & ~is_test)
        te = np.flatnonzero(pmask & is_test)
        if len(tr) > tc["dense_max_train"]:
            tr = np.sort(drng.choice(tr, tc["dense_max_train"], replace=False))
        Xtr = np.asarray(acts[tr], np.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(C=tc["dense_C"], max_iter=500)
        clf.fit((Xtr - mu) / sd, lab[tr])
        score = clf.decision_function((np.asarray(acts[te], np.float32) - mu) / sd)
        score = score - score.min() + 1.0               # all positive: every token "fires"
        sp = SparseScore.build(te, score, strat[k])
        w0 = np.zeros(n_tok)
        w0[te] = 1.0
        auc = sp.auc(lab, w0, *stratum_totals(lab, strat[k], w0, n_strata[k]))
        bs = []
        for _ in range(tc["n_boot"]):
            w = drng.poisson(1.0, n_jets).astype(float)[tok_jet] * w0
            bs.append(sp.auc(lab, w, *stratum_totals(lab, strat[k], w, n_strata[k])))
        drows.append({"label": lname, "population": pop, "auc_rank_dr": auc,
                      "auc_rank_dr_lo": np.quantile(bs, 0.025),
                      "auc_rank_dr_hi": np.quantile(bs, 0.975), "n_train": len(tr),
                      "n_test": len(te)})
        print(f"dense {lname} {pop}: AUROC within cells {auc:.3f} ({time.time() - t0:.0f} s)")
    pd.DataFrame(drows).to_csv(out / "C_dense.csv", index=False, float_format="%.5f")
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
