"""Planted-feature test at one particle site (DECISIONS.md, Nov 26, "positive control
reframed; planted-feature test (Theo)"): if the model stored an on/off feature, would the
pipeline find it?

Known directions are planted on the fly into the site's real activations (jetsae.planted_site:
F1 particle level, F2 jet level, F3 continuous strength c), one SAE is trained on planted
sae_train with the Freeze 1a recipe, planted discovery is encoded, and the success criteria
fixed in DECISIONS.md are evaluated against three random dictionaries built from the planted
SAE. Activations only; nothing is spliced into the model. No planted activations are saved.

Usage: python scripts/planted_control.py --config configs/planted/L2_seed0.yaml [--run-id ID]
       dev (CPU, small): add --dev --n-jets 3000 --n-steps 2000 (trains on the first jets of
       discovery, which is label-free and allowed; never a result)

Outputs in results/planted/<part_run>/<run-id>/:
  plan.json            seeds, magnitude, realized planted shares, direction cosines, SAE metrics
  latents.csv.gz       every latent of the SAE and the 3 random dictionaries: firing rate,
                       decoder cosine with u1..u3, F1 score |2·AUROC − 1|, F3 ρ and η with c,
                       F2 matched |ρ| and η (best summary) in top and QCD jets, and each
                       score's D1 bar (95th percentile of the rate-matched pool + margin)
  recovery.csv         per feature: the criterion, the latents with cosine ≥ 0.9 and whether
                       they clear the bar, recovered yes/no
  random_check.csv     per feature: random-dictionary latents clearing the same bar
  F3_ksparse.csv       particle-level k-sparse probe of c: R² by feature set, k, draw
  summary.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from jetsae import paths
from jetsae.acts import open_cache, scale_factor
from jetsae.analysis_data import (
    INACTIVE,
    CodeSet,
    load_code_tables,
    load_jet_observables,
    load_qualifying,
    open_codes,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import (
    cell_unit_ranks,
    dense_codes,
    eta_scores,
    jet_summaries,
    random_topk_sae,
    rate_pool,
    std_ranks,
    strata,
    within_cell_ranks,
)
from jetsae.planted_site import (
    by_latent,
    decile_groups,
    decoder_cosines,
    directions,
    encode_device,
    jet_mass,
    make_plan,
    plant_,
    token_scores,
    top_pcs,
)
from jetsae.provenance import git_info, load_config, write_run_info
from jetsae.sae import eval_sae, geometric_median, load_sae, save_sae, train_sae
from jetsae.sae_runs import SiteData, holdout_rows, sae_config
from jetsae.sparse_probe import ksparse_curve, normal_scores, ridge_r2


def head(view, n_jets: int | None):
    """(acts, offsets) of the first n_jets jets of a cache view (all if None)."""
    if n_jets is None or n_jets >= view.n_jets:
        return view.acts, np.asarray(view.offsets)
    off = np.asarray(view.offsets[:n_jets + 1])
    return view.acts[:off[-1]], off


def magnitude_from_codes(site: str, sae_scale: float) -> tuple[float, float]:
    """Median activation of the qualifying latents where they fire (discovery codes of the
    Freeze 1a SAE; label-free), and the same in raw activation units (÷ the SAE's scale)."""
    codes = open_codes(site, "discovery")
    q = load_qualifying(site)
    qlat = q.loc[q["qualifies"].fillna(False).astype(bool), "latent"].to_numpy()
    idx, val = np.asarray(codes.idx), np.asarray(codes.val).astype(np.float64)
    sel = np.isin(idx, qlat) & (idx != INACTIVE) & (val > 0)
    med = float(np.median(val[sel]))
    return med, med / sae_scale


def uses_f4(cfg) -> bool:
    return cfg["plant"].get("f4_frac") is not None


def split_plan(cfg, view, off, d, mag, split, U):
    """The plan for one split; F4 (if configured) uses jet masses from the cache's per-token
    momenta (meta), so planting reads no analysis files."""
    mass = jet_mass(view.meta.iloc[:int(off[-1])], off) if uses_f4(cfg) else None
    return make_plan(off, d, mag, cfg["plant_seed"], split, U=U, mass=mass, **cfg["plant"])


def planted_directions(cfg, acts, ho, d, log):
    """The planted directions: random in the full space (first test), or random inside the
    span of the top principal components of the training rows (DECISIONS.md, Nov 27).
    Returns (U [n_features, d], info)."""
    n_feat = 4 if uses_f4(cfg) else 3
    dc = cfg.get("directions") or {}
    if not dc.get("span_pcs"):
        return directions(d, cfg["plant_seed"], n_feat), {"kind": "random, full space"}
    rows = np.flatnonzero(~ho)
    pick = np.sort(np.random.default_rng([cfg["plant_seed"], 7]).choice(
        rows, min(dc.get("pca_rows", 500000), len(rows)), replace=False))
    basis, share = top_pcs(np.asarray(acts[pick], np.float64), dc["span_pcs"])
    U = directions(d, cfg["plant_seed"], n_feat, basis=basis)
    log(f"directions inside the top {dc['span_pcs']} principal components "
        f"({share.sum():.1%} of the variance)")
    return U, {"kind": f"random inside the top {dc['span_pcs']} principal components",
               "pca_rows": len(pick), "pc_variance_share": share.tolist(),
               "span_variance_share": float(share.sum())}


def train_planted(cfg, base, mag, device, dev, n_jets, n_steps, log, sae_seed=None):
    """Plant sae_train (or, with dev, the first jets of discovery), train the SAE with the
    Freeze 1a recipe, return (sae, scfg, metrics, U, direction info). sae_seed (default: the
    config's seed) changes only the SAE's initialization and batch order; the hold-out, the
    b_dec init sample and the planted data stay those of the config's seed, as for the
    Freeze 1a check seeds."""
    site, seed = cfg["site"], cfg["seed"]
    sae_seed = seed if sae_seed is None else sae_seed
    split = "discovery" if dev else base["split"]
    view = (open_site_acts(site, split, cfg["part_run"]) if dev else
            open_cache(paths.scratch_root() / "acts" / cfg["part_run"], site, split,
                       read_meta=uses_f4(cfg)))
    acts, off = head(view, n_jets if dev else None)
    jets = np.random.default_rng(seed).random(len(off) - 1) < base["holdout_frac"]
    ho = np.repeat(jets, np.diff(off))
    U, dinfo = planted_directions(cfg, acts, ho, acts.shape[1], log)
    plan = split_plan(cfg, view, off, acts.shape[1], mag, split, U)
    dinfo["f4_" + split] = plan.f4_info
    t0 = time.time()
    A = plant_(torch.from_numpy(np.array(acts)).to(device), plan)   # a copy: caches are read-only
    scale = scale_factor(view.manifest)            # the unplanted site's scale (recipe)
    if not dev:                                    # identical to the Freeze 1a hold-out
        tr0, ho0 = holdout_rows(view, base["holdout_frac"], seed)
        assert np.array_equal(ho0, ho)
    tr_t, ho_t = torch.from_numpy(~ho).to(device), torch.from_numpy(ho).to(device)
    X, X_ho = A[tr_t], A[ho_t]
    del A
    rng = np.random.default_rng(seed)
    sample = X[torch.from_numpy(rng.choice(len(X), min(base["gm_sample"], len(X)),
                                           replace=False)).to(device)]
    b0, gm_iters = geometric_median(sample.float().cpu().numpy() * scale)
    b0_sha = hashlib.sha256(b0.astype(np.float32).tobytes()).hexdigest()[:16]
    log(f"planted {split}: {len(X):,} train / {len(X_ho):,} held-out rows, scale {scale:.5f}, "
        f"F1 {plan.f1.mean():.4f}, F2 jets {plan.f2_jet.mean():.4f}, F3 {(plan.c > 0).mean():.4f}"
        f" ({time.time() - t0:.0f} s)")
    sd = SiteData(site, cfg["part_run"], X, X_ho, scale, b0, b0_sha, gm_iters, X.shape[1],
                  "particle")
    scfg = sae_config(sd, base["train"], cfg["k"], cfg["expansion"], base["train"]["lr"],
                      seed=sae_seed, n_steps=n_steps)
    t0 = time.time()
    sae, summary = train_sae(scfg, X, scale, b0, log=log, log_every=15000)
    ev = eval_sae(sae, X_ho)
    log(f"trained {scfg.n_steps} steps in {time.time() - t0:.0f} s: held-out FVU "
        f"{ev['fvu']:.4f}, dead {ev['dead_frac']:.3f}, L0 {ev['l0']:.2f}")
    metrics = {"split": split, "n_train": len(X), "n_heldout": len(X_ho), "scale": scale,
               "b_dec_init_sha256_16": b0_sha, "gm_iters": gm_iters,
               "train_share_f1": float(plan.f1[~ho].mean()),
               "train_share_f2_jets": float(plan.f2_jet[~jets].mean()),
               "train_share_f3": float((plan.c[~ho] > 0).mean()),
               **({"train_share_f4_jets": float(plan.f4_jet[~jets].mean())}
                  if plan.f4_jet is not None else {}),
               **{f"heldout_{k}": v for k, v in ev.items()},
               **{k: v for k, v in summary.items() if k != "snapshots"},
               "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    return sae.cpu().eval(), scfg, metrics, U, dinfo


def pools_of(freq: dict, n_pool: int) -> dict:
    """Rate-matched pool of every latent of every dictionary: {name: {latent: [(dict, j)]}}.
    SAE latents draw from all random dictionaries; a random latent from the other two."""
    rnd = [k for k in freq if k != "sae"]
    return {name: {j: rate_pool(f, {s: freq[s] for s in rnd if s != name}, n_pool)
                   for j, f in enumerate(freq[name]) if f > 0} for name in freq}


def bars(score: dict, pools: dict, margin: float) -> dict:
    """D1 bar of every latent: 95th percentile of the score over its pool + margin
    (NaN for latents that never fire). score: {dict_name: [L]}."""
    out = {}
    for name, sc in score.items():
        b = np.full(len(sc), np.nan)
        for j, pool in pools[name].items():
            b[j] = np.quantile([score[s][i] for s, i in pool], 0.95) + margin
        out[name] = b
    return out


def write_summary(out: Path, info: dict, R: pd.DataFrame, C: pd.DataFrame, thr: float,
                  dev: bool) -> None:
    """Plain-language summary.md (CLAUDE.md, "Writing for people")."""
    t = info["train"]
    what = {"F1": "a fixed direction added to 2% of particles (an on/off particle feature)",
            "F2": "a fixed direction added to every particle of 5% of jets (an on/off jet "
                  "feature)",
            "F3": "a fixed direction added to 5% of particles with a strength c between 0.5× "
                  "and 2× (a continuous feature)",
            "F4": "a fixed direction added to every particle of 5% of jets, heavier jets more "
                  "often (an on/off jet feature tied to mass)"}
    score = {"F1": "how well the latent tells planted from unplanted particles, |2·AUROC − 1|",
             "F2": "matched |ρ| or η of the latent's per-jet summary with the planted-jet "
                   "indicator, in top jets and in QCD jets (part A)",
             "F3": "|ρ| or η of the latent's activation with c over all particles",
             "F4": "as F2, with mass among the matching variables"}
    feats = list(R.feature)
    span = "principal" in info["directions"]["kind"]
    md = ["# Planted-feature test" + (" (harder: directions inside the top principal "
                                      "components)" if span else "") + "\n",
          "**Question.** If the model stored a feature, would our pipeline find it? We add "
          "known directions to the real L2 activations, train an SAE the usual way (Freeze 1a "
          "recipe), and check whether one of its latents lines up with each planted direction "
          "and passes the same D1 bar as the atlas (score ≥ 95th percentile of 50 random "
          "latents that fire about as often, + 0.05). Criteria fixed beforehand in "
          f"`docs/DECISIONS.md` ({'Nov 27' if span else 'Nov 26'}).\n"]
    if span:
        d = info["directions"]
        md.append(f"**Directions:** {d['kind']}, which hold {d['span_variance_share']:.0%} of "
                  "the activations' spread, so each planted direction shares its space with "
                  "the strongest real structure. The planted directions are perpendicular to "
                  "each other.\n")
    if "F4" in feats:
        f4 = info["directions"].get("f4_discovery") or {}
        md.append("**F4 and mass:** rank correlation of the planted-jet indicator with mass "
                  f"{f4.get('rho_realized', float('nan')):.2f} on discovery (the most a 5% "
                  "on/off marker can reach is 0.38); "
                  f"{f4.get('share', float('nan')):.1%} of jets planted.\n")
    if dev:
        md.append("**DEV RUN: trained on the first discovery jets for a few steps and scored on "
                  "the same jets. Not a result.**\n")
    md.append(f"**Setup.** Planted size: {info['magnitude_sae_units']:.3f} in SAE units "
              f"({info['magnitude_raw']:.2f} in raw units), the median activation of the "
              "reliable L2 latents when they fire. SAE: held-out FVU "
              f"{t['heldout_fvu']:.4f} (share of the activation it fails to rebuild; the Freeze "
              f"1a L2 SAE: 0.0142), dead share {t['heldout_dead_frac']:.3f}, on "
              f"{t['device']}.\n")
    rows = []
    for _, r in R.iterrows():
        rows.append(f"| {r.feature} | {what[r.feature]} | {r.best_cos:.3f} (#{r.best_cos_latent})"
                    f" | {'yes' if r.single_latent_recovered else 'no'} | "
                    f"{'**yes**' if r.recovered else '**no**'} |")
    md += ["| feature | what was planted | best decoder cosine (latent) | one latent clears "
           f"cosine ≥ {thr} and the D1 bar | recovered |", "|---|---|---|---|---|", *rows, ""]
    md.append(f"**Recovered: {int(R.recovered.sum())} of {len(R)}.**\n")
    md.append("Scores: " + "; ".join(f"{f}: {score[f]}" for f in feats) + ".\n")
    f3 = R.set_index("feature").loc["F3"]
    md.append(f"**F3, one latent or several?** {f3['how'].capitalize()}. Small-group test: a "
              "particle-level probe of c from k latents (k ≤ 4) beats the best random "
              f"dictionary by {f3.group_best_margin_k_le_4:.3f} in R² (bar 0.05; SAE "
              f"{f3.sae_r2_k1:.3f} at k = 1 vs random {f3.random_r2_k1:.3f}). Among the "
              "planted particles, the best-aligned latent fires on "
              f"{f3.fire_share_among_planted_best_cos_latent:.1%} of them and its strength has "
              f"rank correlation {f3.rho_with_c_among_planted_best_cos_latent:.3f} with c "
              "(1 = its strength follows c exactly).\n")
    md.append("**Random dictionaries, same bar.** Best decoder cosine any random latent "
              f"reaches: {C.max_cos.max():.3f}. Random latents clearing the score bar alone "
              f"(no cosine condition), per dictionary: "
              + ", ".join(f"{r.feature} {r.n_clearing_bar}" for r in C.itertuples())
              + f"; clearing both: {int(C.n_clearing_bar_and_cos.sum())}.\n")
    md.append("Files: `recovery.csv`, `random_check.csv`, `latents.csv.gz` (every latent's "
              "scores and bars), `F3_ksparse.csv`, `plan.json`.\n")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dev", action="store_true", help="CPU smoke test: train on discovery")
    ap.add_argument("--n-jets", type=int, default=None, help="discovery jets (dev runs)")
    ap.add_argument("--n-steps", type=int, default=None, help="override n_steps (dev runs)")
    ap.add_argument("--sae-seed", type=int, default=None,
                    help="SAE init/batch-order seed (default: the config's seed); same planted "
                         "data and hold-out (cross-seed check, DECISIONS.md Nov 26 item C1c)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = load_config(cfg["sae_base"])
    ac = cfg["analysis"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/planted") / cfg["part_run"] / run_id
    write_run_info(out, args.config, dev=args.dev, n_jets=args.n_jets, n_steps=args.n_steps,
                   sae_seed=args.sae_seed)
    sae_seed = cfg["seed"] if args.sae_seed is None else args.sae_seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    site = cfg["site"]
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:6.0f} s] {msg}", flush=True)

    # magnitude: a typical reliable latent's activation, in raw units
    sae0, _ = load_sae(sae_run_dir(site) / "sae.pt")
    med_z, mag = magnitude_from_codes(site, float(sae0.scale))
    log(f"magnitude: median qualifying activation {med_z:.4f} (SAE units) = {mag:.4f} raw")

    # ── train on planted sae_train ──
    n_steps = args.n_steps or cfg["n_steps"]
    sae, scfg, tmetrics, U, dinfo = train_planted(cfg, base, mag, device, args.dev,
                                                  args.n_jets, n_steps, log, sae_seed)
    name = f"topk_k{cfg['k']}_x{cfg['expansion']}_s{sae_seed}_step{n_steps}" + (
        "_dev" if args.dev else "")
    run_dir = paths.sae_run_dir(cfg["part_run"], f"{site}_planted", name)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_sae(sae, scfg, run_dir / "weights.pt", {"site": site, "planted": cfg["plant"],
                                                  "plant_seed": cfg["plant_seed"]})
    (run_dir / "metrics.json").write_text(json.dumps(
        {**tmetrics, "git": git_info(), "slurm_job_id": job}, indent=2) + "\n")

    # ── encode planted discovery: the SAE and 3 random dictionaries from it ──
    view = open_site_acts(site, "discovery", cfg["part_run"])
    acts, off = head(view, args.n_jets)
    n, n_jets = int(off[-1]), len(off) - 1
    plan = split_plan(cfg, view, off, acts.shape[1], mag, "discovery", U)
    dinfo["f4_discovery"] = plan.f4_info
    features = ["F1", "F2", "F3"] + (["F4"] if plan.f4 is not None else [])
    A = plant_(torch.from_numpy(np.array(acts)).to(device), plan)   # a copy, never the cache
    dicts = {"sae": sae} | {f"random_s{s}": random_topk_sae(sae, s)
                            for s in ac["random_dict_seeds"]}
    codes = {k: encode_device(m, A, device) for k, m in dicts.items()}
    A_cpu = A.cpu().numpy()
    del A
    L = sae.n_latents
    log(f"encoded planted discovery: {n_jets:,} jets, {n:,} particles; F1 "
        f"{plan.f1.mean():.4f}, F2 jets {plan.f2_jet.mean():.4f}, F3 {(plan.c > 0).mean():.4f}")

    # ── per-latent scores ──
    cos = {k: decoder_cosines(m.W_dec.detach().cpu().numpy(), plan.U) for k, m in dicts.items()}
    y3 = std_ranks(plan.c.astype(np.float64))[:, 0]
    g3 = decile_groups(plan.c, ac["tuning_bins"])
    freq, sc = {}, {k: {} for k in ("F1", "F3_rho", "F3_eta")}
    for k, (idx, val) in codes.items():
        grouped = by_latent(idx, val, L)
        freq[k] = np.diff(grouped[2]) / n
        s = token_scores(grouped, n, y_ranks=y3, label=plan.f1, groups=g3)
        sc["F1"][k] = np.abs(2 * s["auc"] - 1)
        sc["F3_rho"][k] = np.abs(s["rho"])
        sc["F3_eta"][k] = s["eta"]
    log("particle-level scores done")

    obs = load_jet_observables("discovery", columns=["jet_id", "label", "mass", "multiplicity",
                                                     "jet_pt"]).iloc[:n_jets]
    tokens, jets = load_code_tables("discovery")
    if not (np.array_equal(jets["jet_id"].to_numpy()[:n_jets], obs["jet_id"].to_numpy())
            and np.array_equal(np.asarray(view.offsets[:n_jets + 1]), off)):
        raise RuntimeError("activation cache, export tables and observables disagree")
    pt = tokens["pt"].to_numpy()[:n]
    nuis = ac["nuisances"]
    jet_feats = [("F2", plan.f2_jet)] + ([("F4", plan.f4_jet)] if plan.f4 is not None else [])
    for f, _ in jet_feats:
        for k in [f"{f}_{s}_{p}" for s in ("rho", "eta") for p in ("top", "qcd")]:
            sc[k] = {}
    for k, (idx, val) in codes.items():
        S = jet_summaries(CodeSet(site, "discovery", k, Path("."), idx, val, off,
                                  {"n_latents": L}), pt)
        X = np.concatenate([S[s] for s in ("mean", "max", "ptw")], axis=1)
        del S
        for pop, lab in (("top", 1), ("qcd", 0)):
            sel = obs["label"].to_numpy() == lab
            cells = strata({v: obs[v].to_numpy()[sel] for v in nuis}, nuis)
            Z = within_cell_ranks(X[sel], cells, ac["min_cell"])
            for f, flag in jet_feats:
                ind = flag[sel].astype(np.float64)
                ry = cell_unit_ranks(ind, cells, ac["min_cell"])
                sc[f"{f}_rho_{pop}"][k] = np.abs(Z.T @ ry).reshape(3, L).max(axis=0)
                sc[f"{f}_eta_{pop}"][k] = eta_scores(
                    X[sel], ind, ac["tuning_bins"], cells, ac["min_cell"],
                    groups=flag[sel].astype(np.int64)).reshape(3, L).max(axis=0)
            del Z
        log(f"jet-level scores ({', '.join(f for f, _ in jet_feats)}), {k}")
        del X

    pools = pools_of(freq, ac["pool_size"])
    bar = {key: bars(v, pools, ac["d1_margin"]) for key, v in sc.items()}
    log("D1 bars done")

    # per-latent table
    rows = []
    for k in dicts:
        df = pd.DataFrame({"dictionary": k, "latent": np.arange(L), "freq": freq[k]}
                          | {f"cos_u{i + 1}": cos[k][i] for i in range(len(features))})
        for key in sc:
            df[key] = sc[key][k]
            df[f"{key}_bar"] = bar[key][k]
        rows.append(df)
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(out / "latents.csv.gz", index=False, float_format="%.5f",
             compression={"method": "gzip", "mtime": 0})

    # ── success criteria (DECISIONS.md, fixed before results) ──
    thr = ac["cos_threshold"]
    def jet_pass(f):          # part A rule: |ρ| or η, passing in top and in QCD jets
        def ok(d):
            return ((d[f"{f}_rho_top"] >= d[f"{f}_rho_top_bar"])
                    & (d[f"{f}_rho_qcd"] >= d[f"{f}_rho_qcd_bar"])) | (
                (d[f"{f}_eta_top"] >= d[f"{f}_eta_top_bar"])
                & (d[f"{f}_eta_qcd"] >= d[f"{f}_eta_qcd_bar"]))
        return ok

    passes = {"F1": lambda d: d.F1 >= d.F1_bar, "F2": jet_pass("F2"), "F4": jet_pass("F4"),
              "F3": lambda d: (d.F3_rho >= d.F3_rho_bar) | (d.F3_eta >= d.F3_eta_bar)}
    shown = {"F1": ["F1"], "F3": ["F3_rho", "F3_eta"]} | {
        f: [f"{f}_{s}_{p}" for s in ("rho", "eta") for p in ("top", "qcd")]
        for f in ("F2", "F4")}
    rec, rchk = [], []
    S_ = T[T.dictionary == "sae"]
    for i, f in enumerate(features):
        c = f"cos_u{i + 1}"
        ok = passes[f](S_)
        aligned = S_[S_[c] >= thr]
        best = S_.loc[S_[c].idxmax()]
        r = {"feature": f, "best_cos": float(best[c]), "best_cos_latent": int(best.latent),
             "n_latents_cos_ge_thr": len(aligned),
             "aligned_latents": " ".join(str(int(j)) for j in aligned.latent),
             "aligned_pass": " ".join(str(bool(v)) for v in ok[aligned.index]),
             "n_sae_latents_clearing_bar_any_cos": int(ok.sum()),
             "single_latent_recovered": bool(ok[aligned.index].any())}
        for key in shown[f]:
            r[f"best_cos_latent_{key}"] = float(best[key])
            r[f"best_cos_latent_{key}_bar"] = float(best[f"{key}_bar"])
        rec.append(r)
        for k in dicts:
            if k == "sae":
                continue
            R = T[T.dictionary == k]
            okr = passes[f](R)
            rchk.append({"feature": f, "dictionary": k, "max_cos": float(R[c].max()),
                         "n_clearing_bar": int(okr.sum()),
                         "n_clearing_bar_and_cos": int((okr & (R[c] >= thr)).sum())})
    log("criteria evaluated")

    # ── F3 small group: particle-level k-sparse probe of c ──
    prng = np.random.default_rng(cfg["plant_seed"] + 1)
    pj = np.sort(prng.choice(n_jets, min(ac["probe_jets"], n_jets), replace=False))
    tok_jet = np.repeat(np.arange(n_jets), np.diff(off))
    prow = np.flatnonzero(np.isin(tok_jet, pj))
    pjet = tok_jet[prow]
    y = normal_scores(plan.c[prow].astype(np.float64))
    feats = {k: dense_codes(idx[prow], val[prow], L) for k, (idx, val) in codes.items()}
    Xd = A_cpu[prow].astype(np.float64)
    krow = []
    for draw in range(ac["probe_draws"]):
        tr = np.isin(pjet, prng.permutation(pj)[: len(pj) // 2])
        te = ~tr
        krow.append({"draw": draw, "feature_set": "dense_ridge", "k": Xd.shape[1],
                     "r2": ridge_r2(Xd[tr], y[tr], Xd[te], y[te], 1.0), "latent": -1})
        for k, X in feats.items():
            curve, ch = ksparse_curve(X[tr], y[tr], X[te], y[te], ac["k_max"])
            krow += [{"draw": draw, "feature_set": k, "k": kk + 1, "r2": v,
                      "latent": ch[kk] if kk < len(ch) else -1} for kk, v in enumerate(curve)]
    K = pd.DataFrame(krow)
    K.to_csv(out / "F3_ksparse.csv", index=False, float_format="%.5f")
    km = K[K.k <= ac["k_max"]].groupby(["feature_set", "k"]).r2.mean().unstack("feature_set")
    rnd_best = km[[c for c in km if c.startswith("random")]].max(axis=1)
    marg = (km["sae"] - rnd_best).loc[1:4]
    group_ok = bool(marg.max() >= ac["d2_margin"])
    # description only: does the aligned latent's strength track c among planted particles?
    planted = plan.c > 0
    j3 = int(T[T.dictionary == "sae"].cos_u3.idxmax())
    z3 = dense_codes(codes["sae"][0][planted], codes["sae"][1][planted], L)[:, j3]
    rho_planted = float(spearmanr(z3, plan.c[planted])[0]) if z3.std() > 0 else 0.0
    f3 = rec[2]
    f3.update({"group_best_margin_k_le_4": float(marg.max()),
               "group_best_k": int(marg.idxmax()), "group_recovered": group_ok,
               "sae_r2_k1": float(km["sae"].loc[1]), "sae_r2_k4": float(km["sae"].loc[4]),
               "random_r2_k1": float(rnd_best.loc[1]), "random_r2_k4": float(rnd_best.loc[4]),
               "dense_r2": float(K[K.feature_set == "dense_ridge"].r2.mean()),
               "rho_with_c_among_planted_best_cos_latent": rho_planted,
               "fire_share_among_planted_best_cos_latent": float((z3 > 0).mean())})
    for r in rec:
        r["recovered"] = r["single_latent_recovered"] or r.get("group_recovered", False)
    f3["how"] = ("one latent and a small group" if f3["single_latent_recovered"] and group_ok
                 else "one latent" if f3["single_latent_recovered"]
                 else "a small group" if group_ok else "neither")
    R = pd.DataFrame(rec)
    R.to_csv(out / "recovery.csv", index=False, float_format="%.5f")
    pd.DataFrame(rchk).to_csv(out / "random_check.csv", index=False, float_format="%.5f")

    info = {"site": site, "plant_seed": cfg["plant_seed"], "sae_seed": sae_seed,
            "magnitude_sae_units": med_z, "magnitude_raw": mag, "plant": cfg["plant"],
            "directions": dinfo,
            "direction_cosines": {f"u{a + 1}_u{b + 1}": float(U[a] @ U[b])
                                  for a in range(len(U)) for b in range(a + 1, len(U))},
            "discovery_share_f1": float(plan.f1.mean()),
            "discovery_share_f2_jets": float(plan.f2_jet.mean()),
            "discovery_share_f3": float(planted.mean()),
            "sae_run_dir": str(run_dir), "train": tmetrics}
    (out / "plan.json").write_text(json.dumps(info, indent=2) + "\n")
    write_summary(out, info, R, pd.DataFrame(rchk), thr, args.dev)
    print(R.T.to_string())
    print(pd.DataFrame(rchk).to_string(index=False))
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
