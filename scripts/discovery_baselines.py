"""Discovery baselines, floors and mass control at one particle site (DECISIONS.md, Nov 26
"framing and Freeze 2/3 direction", items C2, C4, C5); `discovery` only.

C2, accuracy vs number of directions (``C2_kcurves.csv``). For each quantity and class, the
held-out R² of a k-sparse probe (k = 1..8; forward stepwise selection on the training half,
least-squares refit, R² on the other half; targets as normal scores; three random 50/50
splits shared by every feature set) built from:
  - ``sae``: the SAE's latent summaries (mean, max, ptw; 3 per latent), as part B / rule D2;
  - ``random_s1..3``: the same for the three random dictionaries;
  - ``pca``: per-particle coordinates along the site's principal components (fit on discovery
    particles), summarized per jet by mean, max, min and ptw (signed coordinates get min);
  - ``raw``: the same for the raw activation coordinates;
  - ``dense_ridge``: part B's dense reference (ridge, α = 1, on the jet-mean activation).

C5, floors (``C5_floors.csv``, same splits): the dense probe on the jet mean of the SAE's
error x − x̂ (what the SAE does not rebuild) and of its reconstruction x̂; a shuffled-target
row (dense probe and SAE k-sparse probe with the target permuted across jets); and quantities
the tagger should not use: jet φ (azimuth; the model sees only angles relative to the jet axis
and rotation-invariant pair features, so it cannot see φ at all) and jet |η| (visible through
the particles' energies, but irrelevant to top vs QCD).

C4, mass control (``C4_mass_control.csv``), for the discovery candidates listed in the extras
config that sit at this site: the latent's association with its property within its class,
(a) plain, (b) within 20 equal-count mass bins, (c) as a partial rank correlation given mass,
(d) within the D1 cells (mass × multiplicity × p_T), each against pools of the 50 and 200 random
latents nearest in firing rate (pooled over the three random dictionaries), every latent at its
best summary (as rule D1), plus the candidate's own summary.

Usage: python scripts/discovery_baselines.py --config configs/atlas/full_L2.yaml
           --extras configs/atlas/extras.yaml [--run-id ID] [--n-jets N] [--parts C2,C4,C5]

Outputs in results/atlas/<part_run>/<run-id>/extras/.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_jets import RandomCodes, population, stack  # noqa: E402

from jetsae.analysis_data import (  # noqa: E402
    codes_root_of,
    load_code_tables,
    load_jet_observables,
    load_qualifying,
    open_codes,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import (  # noqa: E402
    encode_codes,
    jet_summaries,
    random_topk_sae,
    rate_pool,
    std_ranks,
    strata,
    stratified_spearman,
    token_freq,
)
from jetsae.baselines import (  # noqa: E402
    basis_summaries,
    binned_spearman,
    jet_axis,
    partial_spearman,
    top_pcs,
)
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sae import decode_codes, load_sae  # noqa: E402
from jetsae.sparse_probe import ksparse_curve, normal_scores, ridge_r2  # noqa: E402

POP = {"top": 1, "qcd": 0}


def load_site_inputs(cfg: dict, n_jets: int | None, log=print, random_codes: bool = False):
    """Everything the discovery extras need at one site, loaded through the guarded loaders:
    codes, token/jet tables, observables (jets with an undefined configured observable get
    label −1, as in the atlas), SAE summaries and firing rates, the SAE, the activation cache,
    and the three random dictionaries' summaries and rates (and codes if random_codes)."""
    site, split = cfg["site"], cfg["split"]
    root = codes_root_of(cfg)
    codes = open_codes(site, split, root).head(n_jets)
    tokens, jets = load_code_tables(split, root)
    obs = load_jet_observables(split)
    n = codes.n_jets
    tokens, jets, obs = tokens.iloc[:codes.n_tokens], jets.iloc[:n], obs.iloc[:n]
    if not (np.array_equal(jets["jet_id"], obs["jet_id"])
            and np.array_equal(tokens["jet_id"].to_numpy()[codes.offsets[:-1]], obs["jet_id"])):
        raise RuntimeError("codes, export tables and observables are not in the same jet order")
    keep = np.isfinite(obs[cfg["jet"]["observables"]].to_numpy()).all(axis=1)
    label = np.where(keep, obs["label"].to_numpy(), -1)
    qtab = load_qualifying(site, root).set_index("latent").reindex(range(codes.n_latents))
    qual = qtab["qualifies"].fillna(False).to_numpy(bool)
    pt = tokens["pt"].to_numpy()
    S = jet_summaries(codes, pt)
    freq = token_freq(codes)
    sae, _ = load_sae(sae_run_dir(site, root) / "sae.pt")
    view = open_site_acts(site, split, cfg["part_run"])
    if not np.array_equal(view.offsets[:n + 1], codes.offsets):
        raise RuntimeError("activation cache and codes disagree on tokens per jet")
    acts = view.acts[:codes.n_tokens]
    Srand, rfreq, rcodes = {}, {}, {}
    for seed in cfg["jet"]["random_dict_seeds"]:
        t1 = time.time()
        idx, val = encode_codes(random_topk_sae(sae, seed), acts)
        rc = RandomCodes(idx, val, codes.offsets, codes.n_latents)
        Srand[seed], rfreq[seed] = jet_summaries(rc, pt), token_freq(rc)
        if random_codes:
            rcodes[seed] = (idx, val)
        log(f"random dictionary seed {seed} ({time.time() - t1:.0f} s)")
    return SimpleNamespace(site=site, root=root, codes=codes, tokens=tokens, obs=obs,
                           label=label, qual=qual, pt=pt, S=S, freq=freq, sae=sae, acts=acts,
                           Srand=Srand, rfreq=rfreq, rcodes=rcodes, n_jets=n)


def splits_for(sel: np.ndarray, n_draws: int, train_frac: float, rng):
    """n_draws random (train, test) splits of the jets ``sel`` (indices), as part B."""
    out = []
    for _ in range(n_draws):
        perm = rng.permutation(len(sel))
        n_tr = int(train_frac * len(sel))
        out.append((perm[:n_tr], perm[n_tr:]))
    return out


def c2_c5(ctx, cfg, ec, rng, out, parts, log):
    bc, fc = ec["baselines"], ec["floors"]
    summ = cfg["jet"]["summaries"]
    signed = bc["signed_summaries"]
    off, acts = ctx.codes.offsets, ctx.acts
    n_lat = ctx.codes.n_latents
    t0 = time.time()
    pick = np.sort(rng.choice(len(acts), min(bc["pca_rows"], len(acts)), replace=False))
    mu, V, share = top_pcs(np.asarray(acts[pick], np.float64))
    Spca = basis_summaries(acts, off, ctx.pt, V, mu, signed)
    Sraw = basis_summaries(acts, off, ctx.pt, None, None, signed)
    dense = Sraw["mean"].astype(np.float64)                 # jet-mean activation (part B)
    log(f"PCA and raw summaries ({time.time() - t0:.0f} s); PC1 share {share[0]:.3f}")
    sets = {"sae": stack(ctx.S, np.arange(n_lat), summ)[0]}
    for s in ctx.Srand:
        sets[f"random_s{s}"] = stack(ctx.Srand[s], np.arange(n_lat), summ)[0]
    sets["pca"] = np.concatenate([Spca[s] for s in signed], axis=1)
    sets["raw"] = np.concatenate([Sraw[s] for s in signed], axis=1)
    if "C5" in parts:                                        # SAE error and reconstruction
        t0 = time.time()
        err = np.empty_like(dense)
        rec = np.empty_like(dense)
        for a in range(0, ctx.n_jets, 2000):
            b = min(a + 2000, ctx.n_jets)
            t_a, t_b = int(off[a]), int(off[b])
            xh = decode_codes(ctx.sae, np.asarray(ctx.codes.idx[t_a:t_b]),
                              np.asarray(ctx.codes.val[t_a:t_b])).astype(np.float64)
            x = np.asarray(acts[t_a:t_b], np.float64)
            st, cnt = off[a:b] - off[a], np.diff(off[a:b + 1])[:, None]
            rec[a:b] = np.add.reduceat(xh, st, axis=0) / cnt
            err[a:b] = np.add.reduceat(x - xh, st, axis=0) / cnt
        fvu = float(((dense - rec) ** 2).sum() / ((dense - dense.mean(0)) ** 2).sum())
        log(f"SAE error and reconstruction jet means ({time.time() - t0:.0f} s); "
            f"jet-mean FVU {fvu:.4f}")
        eta, phi = jet_axis(ctx.tokens, off)
        extra_q = {"jet_phi": phi, "jet_abs_eta": np.abs(eta)}

    rows, frows = [], []
    for q in ec["quantities"]:
        y_all = ctx.obs[q].to_numpy()
        for pop in ec["populations"]:
            sel = np.flatnonzero(population(ctx.label, pop))
            y = normal_scores(y_all[sel])
            for draw, (tr_l, te_l) in enumerate(splits_for(sel, bc["n_draws"],
                                                           bc["train_frac"], rng)):
                t1 = time.time()
                tr, te = sel[tr_l], sel[te_l]
                ytr, yte = y[tr_l], y[te_l]
                base = {"site": ctx.site, "quantity": q, "population": pop, "draw": draw}
                r2_dense = ridge_r2(dense[tr], ytr, dense[te], yte, 1.0)
                rows.append({**base, "feature_set": "dense_ridge", "k": 128, "r2": r2_dense})
                if "C2" in parts:
                    for fs, X in sets.items():
                        curve, _ = ksparse_curve(X[tr], ytr, X[te], yte, bc["k_max"])
                        rows += [{**base, "feature_set": fs, "k": k + 1, "r2": v}
                                 for k, v in enumerate(curve)]
                if "C5" in parts and q in fc["quantities"]:
                    frows += [{**base, "row": "dense_x", "r2": r2_dense},
                              {**base, "row": "dense_sae_error",
                               "r2": ridge_r2(err[tr], ytr, err[te], yte, 1.0)},
                              {**base, "row": "dense_sae_reconstruction",
                               "r2": ridge_r2(rec[tr], ytr, rec[te], yte, 1.0)}]
                    if fc.get("shuffled"):
                        ys = rng.permutation(y)
                        frows.append({**base, "row": "dense_shuffled_target",
                                      "r2": ridge_r2(dense[tr], ys[tr_l], dense[te], ys[te_l],
                                                     1.0)})
                        curve, _ = ksparse_curve(sets["sae"][tr], ys[tr_l], sets["sae"][te],
                                                 ys[te_l], bc["k_max"])
                        frows += [{**base, "row": f"sae_k{k + 1}_shuffled_target", "r2": v}
                                  for k, v in enumerate(curve) if k + 1 in (1, 4, 8)]
                log(f"{q} {pop} draw {draw} ({time.time() - t1:.0f} s)")
    if "C5" in parts:                                        # quantities the tagger should ignore
        for q, y_all in extra_q.items():
            for pop in ec["populations"]:
                sel = np.flatnonzero(population(ctx.label, pop))
                y = normal_scores(y_all[sel])
                for draw, (tr_l, te_l) in enumerate(splits_for(sel, bc["n_draws"],
                                                               bc["train_frac"], rng)):
                    tr, te = sel[tr_l], sel[te_l]
                    base = {"site": ctx.site, "quantity": q, "population": pop, "draw": draw}
                    frows.append({**base, "row": "dense_x",
                                  "r2": ridge_r2(dense[tr], y[tr_l], dense[te], y[te_l], 1.0)})
                    for fs in ("sae", "random_s1"):
                        curve, _ = ksparse_curve(sets[fs][tr], y[tr_l], sets[fs][te], y[te_l],
                                                 bc["k_max"])
                        frows += [{**base, "row": f"{fs}_k{k + 1}", "r2": v}
                                  for k, v in enumerate(curve) if k + 1 in (1, 4, 8)]
            log(f"null quantity {q} done")
        F = pd.DataFrame(frows)
        F.to_csv(out / "C5_floors.csv", index=False, float_format="%.5f")
    if rows:
        K = pd.DataFrame(rows)
        K.to_csv(out / "C2_kcurves.csv", index=False, float_format="%.5f")
    pd.DataFrame({"pc": np.arange(1, len(share) + 1), "variance_share": share}).to_csv(
        out / "C2_pca_share.csv", index=False, float_format="%.6f")


def controlled_rho(method: str, X, y, m, cells, mass_bins: int, min_cell: int) -> np.ndarray:
    """Signed rank correlation of each column of X with y: plain, within mass bins, partial
    given mass, or within the D1 cells (mass × multiplicity × p_T)."""
    if method == "plain":
        return std_ranks(X).T @ std_ranks(y)[:, 0]
    if method == "mass_bins":
        return binned_spearman(X, y, m, mass_bins)
    if method == "partial_mass":
        return partial_spearman(X, y, m)
    return stratified_spearman(X, y, cells, min_cell)[0]


def c4_mass_control(ctx, cfg, ec, out, log):
    mc = ec["mass_control"]
    summ = cfg["jet"]["summaries"]
    targets = [t for t in mc["targets"] if t["site"] == ctx.site]
    if not targets:
        return
    rows = []
    pmax = max(mc["pool_sizes"])
    for t in targets:
        j = int(t["latent"])
        pool = rate_pool(ctx.freq[j], ctx.rfreq, pmax)
        for cls in t["classes"]:
            sel = ctx.label == POP[cls]
            y = ctx.obs[t["observable"]].to_numpy()[sel]
            m = ctx.obs["mass"].to_numpy()[sel]
            XL = np.stack([ctx.S[s][sel, j] for s in summ], axis=1)              # [n, 3]
            XP = np.stack([ctx.Srand[sd][s][sel, jj] for sd, jj in pool for s in summ],
                          axis=1)                                                 # [n, 3P]
            nuis = cfg["jet"]["nuisances"]
            cells = strata({k: ctx.obs[k].to_numpy()[sel] for k in nuis if k != t["observable"]},
                           nuis)
            for name in ("plain", "mass_bins", "partial_mass", "d1_cells"):
                rl = controlled_rho(name, XL, y, m, cells, mc["mass_bins"], cfg["jet"]["min_cell"])
                rp = np.abs(controlled_rho(name, XP, y, m, cells, mc["mass_bins"],
                                           cfg["jet"]["min_cell"])).reshape(len(pool),
                                                                            len(summ)).max(axis=1)
                best = int(np.argmax(np.abs(rl)))
                r = {"site": ctx.site, "latent": j, "observable": t["observable"],
                     "population": cls, "method": name, "best_summary": summ[best],
                     "abs_rho_best": float(abs(rl[best])), "rho_best_signed": float(rl[best]),
                     "own_summary": t["summary"],
                     "rho_own_signed": float(rl[summ.index(t["summary"])]),
                     "rho_property_mass": float(std_ranks(y)[:, 0] @ std_ranks(m)[:, 0])}
                for P in mc["pool_sizes"]:
                    q95 = float(np.quantile(rp[:P], 0.95))
                    r[f"pool{P}_q95"] = q95
                    r[f"pool{P}_margin"] = r["abs_rho_best"] - q95
                    r[f"pool{P}_share_below"] = float((rp[:P] < r["abs_rho_best"]).mean())
                    r[f"pool{P}_beyond_bar"] = bool(r["abs_rho_best"] >= q95 + mc["margin"])
                rows.append(r)
            log(f"C4 latent {j} {t['observable']} {cls} done")
    pd.DataFrame(rows).to_csv(out / "C4_mass_control.csv", index=False, float_format="%.5f")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="site atlas config (full_L<i>.yaml)")
    ap.add_argument("--extras", required=True, help="configs/atlas/extras.yaml")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None, help="first N jets only (dev runs)")
    ap.add_argument("--parts", default="C2,C4,C5")
    args = ap.parse_args()
    cfg, ec = load_config(args.config), load_config(args.extras)
    parts = set(args.parts.split(","))
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "extras"
    write_run_info(out, args.config, extras=args.extras, parts=sorted(parts),
                   n_jets=args.n_jets)
    import shutil
    shutil.copy2(args.extras, out / Path(args.extras).name)
    torch.manual_seed(ec["seed"])
    rng = np.random.default_rng(ec["seed"])
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:6.0f} s] {msg}", flush=True)

    ctx = load_site_inputs(cfg, args.n_jets, log)
    log(f"{ctx.site}: {ctx.n_jets:,} jets loaded")
    if "C4" in parts:
        c4_mass_control(ctx, cfg, ec, out, log)
    if parts & {"C2", "C5"}:
        c2_c5(ctx, cfg, ec, rng, out, parts, log)
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
