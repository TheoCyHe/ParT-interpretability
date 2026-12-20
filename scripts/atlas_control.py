"""Positive control and per-latent description at one particle site (DECISIONS.md, Nov 26,
"atlas decisions (Theo)"; docs/ATLAS.md).

Positive control: SAE vs rate-matched random latents on simple per-particle properties
(log p_T, log p_T/p_T,jet, ΔR to the jet axis, p_T rank, Δη, Δφ), by per-particle
|Spearman ρ| and correlation ratio η of the activation (zeros included).

Reframed Nov 26 (DECISIONS.md, "positive control reframed; planted-feature test (Theo)"):
a per-latent pass rate is the wrong question (most latents of a good SAE need not track
log p_T), and at early sites any sparse code tiles the smooth low-dimensional token manifold,
so single-latent tests cannot separate learned from random codes there. The control is now
dictionary-level:
- the best qualifying SAE latent vs the best of an equal number of rate-matched random
  latents (one drawn from each qualifying latent's pool, distinct within a draw), with the
  spread over draws;
- a particle-level k-sparse probe (k = 1..k_max; forward stepwise least squares over all
  latents of a dictionary, OLS refit, normal-score targets, 50/50 splits by jet) of each
  property, SAE vs each random dictionary, with a dense ridge on the activation as reference.

Usage: python scripts/atlas_control.py --config configs/atlas/pilot_L2.yaml [--run-id ID]
           [--n-jets N]

Outputs in results/atlas/<part_run>/<run-id>/control/:
  P_dict.csv      per property × score (|ρ|, η): the best qualifying SAE latent, and the
                  distribution over draws of the best of an equal number of rate-matched
                  random latents (median, 5th/95th percentile, max, share of draws ≥ SAE)
  P_ksparse.csv   particle-level probe: held-out R² by property, feature set, k, draw
  P_control.csv   qualifying latent × property: |ρ| (bootstrap CI over jets), η, the 95th
                  percentile of each over the latent's pool (data only; never summarized as
                  a pass rate)
  P_latents.csv   one row per qualifying latent: firing rate, share of activation energy,
                  strongest per-particle correlate (largest margin over its random q95)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.analysis_data import (
    INACTIVE,
    load_code_tables,
    load_jet_observables,
    load_qualifying,
    open_codes,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import (
    best_of_random,
    dense_codes,
    encode_codes,
    eta_scores,
    random_topk_sae,
    rate_pool,
    std_ranks,
    token_freq,
)
from jetsae.provenance import load_config, write_run_info
from jetsae.sae import load_sae
from jetsae.sparse_probe import ksparse_curve, normal_scores, ridge_r2
from jetsae.tokens import dr_axis


def dense_cols(idx: np.ndarray, val: np.ndarray, latents) -> np.ndarray:
    """Activations [n_rows, len(latents)] (0 where off) from codes idx/val [n_rows, k]."""
    out = np.zeros((len(idx), len(latents)), np.float32)
    for c, j in enumerate(latents):
        r, s = np.nonzero(idx == j)
        out[r, c] = val[r, s]
    return out


def scores(A: np.ndarray, RP: np.ndarray, P: np.ndarray, block: int = 64
           ) -> tuple[np.ndarray, np.ndarray]:
    """|ρ| and η of each column of A with each property: two [n_cols, n_props] arrays."""
    rho = np.empty((A.shape[1], P.shape[1]))
    eta = np.empty_like(rho)
    for a in range(0, A.shape[1], block):
        B = A[:, a:a + block]
        rho[a:a + block] = np.abs(std_ranks(B).T @ RP)
        for p in range(P.shape[1]):
            eta[a:a + block, p] = eta_scores(B, P[:, p])
    return rho, eta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None, help="override control.n_jets (dev)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cc = cfg["control"]
    if args.n_jets:
        cc["n_jets"] = args.n_jets
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "control"
    write_run_info(out, args.config, n_jets=cc["n_jets"])
    rng = np.random.default_rng(cfg["seed"] + 2)
    split, site = cfg["split"], cfg["site"]
    t_start = time.time()

    codes = open_codes(site, split)
    tokens, _ = load_code_tables(split)
    obs = load_jet_observables(split, columns=["jet_id", "jet_pt"])
    jets_sub = np.sort(rng.choice(codes.n_jets, min(cc["n_jets"], codes.n_jets), replace=False))
    off = codes.offsets
    rows = np.concatenate([np.arange(off[j], off[j + 1]) for j in jets_sub])
    tok_jet_sub = np.repeat(np.arange(len(jets_sub)), np.diff(off)[jets_sub])
    t = tokens.iloc[rows]
    pt = t["pt"].to_numpy().astype(np.float64)
    jet_pt = obs["jet_pt"].to_numpy()[jets_sub][tok_jet_sub]
    props = {"log_pt": np.log(pt), "log_pt_frac": np.log(pt / jet_pt),
             "dr_axis": dr_axis(t["deta"].to_numpy(), t["dphi"].to_numpy()).astype(np.float64),
             "pt_rank": t["rank"].to_numpy().astype(np.float64),
             "deta": t["deta"].to_numpy().astype(np.float64),
             "dphi": t["dphi"].to_numpy().astype(np.float64)}
    names = list(props)
    P = np.stack([props[n] for n in names], axis=1)
    RP = np.concatenate([std_ranks(P[:, i]) for i in range(P.shape[1])], axis=1)

    qtab = load_qualifying(site).set_index("latent").reindex(range(codes.n_latents))
    qlat = np.flatnonzero(qtab["qualifies"].fillna(False).to_numpy(bool))
    freq = token_freq(codes)
    idx_all = np.asarray(codes.idx)
    val_all = np.asarray(codes.val).astype(np.float32)
    live = idx_all != INACTIVE
    energy = np.bincount(idx_all[live].astype(np.int64), weights=val_all[live] ** 2,
                         minlength=codes.n_latents)
    idx_s, val_s = idx_all[rows], val_all[rows]
    A_sae = dense_cols(idx_s, val_s, qlat)

    sae, _ = load_sae(sae_run_dir(site) / "sae.pt")
    view = open_site_acts(site, split, cfg["part_run"])
    if not np.array_equal(view.offsets, codes.offsets):
        raise RuntimeError("activation cache and codes disagree on tokens per jet")
    rcodes, rfreqs = {}, {}
    for sd in cfg["jet"]["random_dict_seeds"]:
        ri, rv = encode_codes(random_topk_sae(sae, sd), view.acts)   # rates on the full split
        rcodes[sd] = (ri[rows], rv[rows].astype(np.float32))
        rfreqs[sd] = np.bincount(ri[ri != INACTIVE].astype(np.int64),
                                 minlength=codes.n_latents) / codes.n_tokens
    pools = {int(j): rate_pool(freq[j], rfreqs, cfg["jet"]["pool_size"]) for j in qlat}
    union = sorted({m for p in pools.values() for m in p})
    A_rnd = np.concatenate([dense_cols(*rcodes[sd], [j for s2, j in union if s2 == sd])
                            for sd in sorted(rcodes)], axis=1)
    order = [(sd, j) for sd in sorted(rcodes) for s2, j in union if s2 == sd]
    col = {m: i for i, m in enumerate(order)}
    print(f"{len(jets_sub):,} jets, {len(rows):,} particles; {len(qlat)} qualifying, "
          f"{len(union)} random pool latents ({time.time() - t_start:.0f} s)")

    rho_q, eta_q = scores(A_sae, RP, P)
    rho_r, eta_r = scores(A_rnd, RP, P)
    Rq = std_ranks(A_sae)
    brng = np.random.default_rng(cfg["seed"] + 3)
    # bootstrap over jets: tokens of one jet share its Poisson weight
    lo, hi = np.empty_like(rho_q), np.empty_like(rho_q)
    for p in range(P.shape[1]):
        b = np.empty((cc["n_boot"], len(qlat)))
        for i in range(cc["n_boot"]):
            w = brng.poisson(1.0, len(jets_sub)).astype(np.float64)[tok_jet_sub]
            sw = w.sum()
            sx, sy = Rq.T @ w, RP[:, p] @ w
            cov = sw * ((Rq * RP[:, [p]]).T @ w) - sx * sy
            var = (sw * ((Rq * Rq).T @ w) - sx**2) * (sw * ((RP[:, p] ** 2) @ w) - sy**2)
            b[i] = np.abs(cov / np.sqrt(np.where(var > 0, var, np.nan)))
        lo[:, p], hi[:, p] = np.nanquantile(b, [0.025, 0.975], axis=0)
    print(f"scores and bootstrap done ({time.time() - t_start:.0f} s)")

    margin = cfg["jet"]["d1_margin"]
    crow, lrow = [], []
    for i, j in enumerate(qlat):
        pc = [col[m] for m in pools[int(j)]]
        best = None
        for p, nm in enumerate(names):
            q_rho = float(np.quantile(rho_r[pc, p], 0.95))
            q_eta = float(np.quantile(eta_r[pc, p], 0.95))
            r = {"latent": int(j), "property": nm, "abs_rho": rho_q[i, p],
                 "abs_rho_lo": lo[i, p], "abs_rho_hi": hi[i, p], "rho_pool_q95": q_rho,
                 "rho_pass": bool(rho_q[i, p] >= q_rho + margin), "eta": eta_q[i, p],
                 "eta_pool_q95": q_eta, "eta_pass": bool(eta_q[i, p] >= q_eta + margin)}
            crow.append(r)
            for sc, q in (("abs_rho", q_rho), ("eta", q_eta)):
                if best is None or r[sc] - q > best[3]:
                    best = (nm, sc, r[sc], r[sc] - q, q)
        lrow.append({"latent": int(j), "freq": freq[j], "energy_share": energy[j] / energy.sum(),
                     "token_property": best[0], "token_score": best[1],
                     "token_value": best[2], "token_random_q95": best[4],
                     "token_margin": best[3]})
    C = pd.DataFrame(crow)
    C.to_csv(out / "P_control.csv", index=False, float_format="%.5f")
    pd.DataFrame(lrow).to_csv(out / "P_latents.csv", index=False, float_format="%.5f")

    # dictionary level: best qualifying latent vs best of as many rate-matched random latents
    drng = np.random.default_rng(cfg["seed"] + 4)
    pool_rows = [[col[m] for m in pools[int(j)]] for j in qlat]
    drow = []
    for sc, vq, vr in (("abs_rho", rho_q, rho_r), ("eta", eta_q, eta_r)):
        draws = best_of_random(vr, pool_rows, cc.get("n_dict_draws", 1000), drng)
        for p, nm in enumerate(names):
            b = int(np.argmax(vq[:, p]))
            q95 = float(np.quantile(draws[:, p], 0.95))
            drow.append({"site": site, "property": nm, "score": sc, "n_qualifying": len(qlat),
                         "sae_best": float(vq[b, p]), "sae_best_latent": int(qlat[b]),
                         "random_best_median": float(np.median(draws[:, p])),
                         "random_best_q05": float(np.quantile(draws[:, p], 0.05)),
                         "random_best_q95": q95, "random_best_max": float(draws[:, p].max()),
                         "share_draws_random_ge_sae": float((draws[:, p] >= vq[b, p]).mean()),
                         "margin_over_q95": float(vq[b, p]) - q95,
                         "beats_random": bool(vq[b, p] >= q95 + margin)})
    Dd = pd.DataFrame(drow)
    Dd.to_csv(out / "P_dict.csv", index=False, float_format="%.5f")
    print("dictionary level (best qualifying SAE latent vs best of as many random latents):")
    print(Dd[["property", "score", "sae_best", "random_best_median", "random_best_q95",
              "beats_random"]].round(3).to_string(index=False))

    # particle-level k-sparse probe on a subsample of the control jets
    prng = np.random.default_rng(cfg["seed"] + 5)
    n_pj = min(cc.get("probe_jets", 2000), len(jets_sub))
    pj = np.sort(prng.choice(len(jets_sub), n_pj, replace=False))
    psel = np.flatnonzero(np.isin(tok_jet_sub, pj))
    pjet = tok_jet_sub[psel]
    feats = {"sae_all": dense_codes(idx_s[psel], val_s[psel], codes.n_latents)}
    for sd in sorted(rcodes):
        feats[f"random_s{sd}"] = dense_codes(rcodes[sd][0][psel], rcodes[sd][1][psel],
                                           codes.n_latents)
    acts_p = np.asarray(view.acts[rows[psel]], np.float64)
    k_max = cc.get("k_max", 8)
    krow = []
    for draw in range(cc.get("probe_draws", 3)):
        tr = np.isin(pjet, prng.permutation(pj)[: n_pj // 2])
        te = ~tr
        for p, nm in enumerate(names):
            y = normal_scores(P[psel, p])
            base = {"site": site, "property": nm, "draw": draw}
            krow.append({**base, "feature_set": "dense_ridge", "k": acts_p.shape[1],
                         "r2": ridge_r2(acts_p[tr], y[tr], acts_p[te], y[te], 1.0),
                         "latent": -1})
            for fs, X in feats.items():
                curve, ch = ksparse_curve(X[tr], y[tr], X[te], y[te], k_max)
                krow += [{**base, "feature_set": fs, "k": k + 1, "r2": v,
                          "latent": ch[k] if k < len(ch) else -1}
                         for k, v in enumerate(curve)]
        print(f"particle k-sparse probe, draw {draw}: {int(tr.sum()):,} train / "
              f"{int(te.sum()):,} test particles ({time.time() - t_start:.0f} s)")
    K = pd.DataFrame(krow)
    K.to_csv(out / "P_ksparse.csv", index=False, float_format="%.5f")
    km = K[K.k.isin([1, 4, 8, acts_p.shape[1]])].groupby(
        ["property", "k", "feature_set"]).r2.mean().unstack("feature_set")
    print("particle k-sparse probe, mean held-out R2:")
    print(km.round(3).to_string())
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
