"""False-candidate rate of rule D1 at one particle site (DECISIONS.md, Nov 27, "false-candidate
rate, harder planted test, validation prep (Theo)"); discovery only, no new rules.

For each random dictionary s, stand-in "reliable" latents are drawn from s with the same count
and firing rates as the real qualifying latents (each real latent, in random order, gets one
of the ``match_choices`` unused latents of s nearest in log firing rate). Rule D1 is applied
to them exactly as to the SAE: same matched scores (|ρ| and η, best summary), classes,
top-only rule, margin, and a pool of 50 rate-matched random latents from the other two
dictionaries. A latent's D1 result depends only on itself and its pool, so every latent's
scores and bars are computed once (jetsae.d1) and each draw is evaluated by indexing.

Check: the same code recomputes the real SAE's D1 table, which must match the site run's
A_d1.csv (``--site-run``).

Usage: python scripts/atlas_d1_null.py --config configs/atlas/full_L2.yaml
           --site-run results/atlas/part_seed0/job34790846 [--run-id ID] [--n-jets N]

Outputs in results/atlas/<part_run>/<run-id>/d1null/:
  draws.csv         one row per (random dictionary, draw): number of chance candidate pairs
                    and latents, pairs with margin ≥ 0.05 and ≥ 0.076, largest margin
  null_pairs.csv.gz the chance candidate pairs of every draw (latent, observable, score, margin)
  real_pairs.csv    the real candidates, each with how often chance produces a margin as large
  margins.csv.gz    deciding margin of every (latent, observable, score), SAE and random
  check.csv         recomputed SAE scores and bars vs the site run's A_d1.csv
  summary.md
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
from atlas_jets import RandomCodes  # noqa: E402

from jetsae.analysis_data import (  # noqa: E402
    codes_root_of,
    load_code_tables,
    load_jet_observables,
    load_qualifying,
    open_codes,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import encode_codes, jet_summaries, random_topk_sae, token_freq  # noqa: E402
from jetsae.d1 import bars, deciding_margins, matched_scores, pools_for  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402

THRESHOLDS = (0.05, 0.076)        # 0.076 = the largest real margin (L3 latent 60, tau32)


def draw_standins(real_freq: np.ndarray, freq: np.ndarray, alive: np.ndarray, n_choices: int,
                  rng: np.random.Generator) -> np.ndarray:
    """One stand-in set: for each real latent (random order), one of the n_choices unused
    alive latents with the nearest log firing rate. Returns latent ids [n_real]."""
    lf = np.log10(freq[alive])
    used = np.zeros(len(alive), bool)
    out = np.empty(len(real_freq), np.int64)
    for i in rng.permutation(len(real_freq)):
        d = np.abs(lf - np.log10(real_freq[i]))
        d[used] = np.inf
        near = np.argsort(d)[:n_choices]
        c = near[rng.integers(len(near))]
        used[c] = True
        out[i] = alive[c]
    return out


def stats(m: dict, pos: np.ndarray) -> tuple[dict, list]:
    """Candidate counts for the columns pos, from deciding margins m {(obs, score): [m]}."""
    pairs = []
    for (o, s), v in m.items():
        for p in pos[v[pos] >= 0]:
            pairs.append((int(p), o, s, float(v[p])))
    mg = np.array([p[3] for p in pairs])
    r = {"n_pairs": len(pairs), "n_latents": len({p[0] for p in pairs}),
         "max_margin": float(mg.max()) if len(mg) else np.nan}
    for t in THRESHOLDS:
        r[f"n_margin_ge_{t}"] = int((mg >= t).sum())
    return r, pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--site-run", default=None, help="site run folder with jets/A_d1.csv")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None, help="first N jets only (dev runs)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    jc, nc = cfg["jet"], cfg.get("d1_null", {})
    n_draws, n_choices = nc.get("n_draws", 1000), nc.get("match_choices", 5)
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "d1null"
    write_run_info(out, args.config, n_jets=args.n_jets, site_run=args.site_run)
    site = cfg["site"]
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)

    # inputs exactly as scripts/atlas_jets.py
    root = codes_root_of(cfg)
    codes = open_codes(site, cfg["split"], root).head(args.n_jets)
    tokens, jets = load_code_tables(cfg["split"], root)
    obs = load_jet_observables(cfg["split"])
    n = codes.n_jets
    tokens, jets, obs = tokens.iloc[:codes.n_tokens], jets.iloc[:n], obs.iloc[:n]
    if not np.array_equal(jets["jet_id"], obs["jet_id"]):
        raise RuntimeError("codes, export tables and observables are not in the same jet order")
    keep = np.isfinite(obs[jc["observables"]].to_numpy()).all(axis=1)
    label = np.where(keep, obs["label"].to_numpy(), -1)
    qtab = load_qualifying(site, root).set_index("latent").reindex(range(codes.n_latents))
    qlat = np.flatnonzero(qtab["qualifies"].fillna(False).to_numpy(bool))
    pt = tokens["pt"].to_numpy()
    S = {"sae": jet_summaries(codes, pt)}
    freq = {"sae": token_freq(codes)}
    sae, _ = load_sae(sae_run_dir(site, root) / "sae.pt")
    view = open_site_acts(site, cfg["split"], cfg["part_run"])
    acts = view.acts[:codes.n_tokens]
    rnames = [f"random_s{s}" for s in jc["random_dict_seeds"]]
    for s, name in zip(jc["random_dict_seeds"], rnames, strict=True):
        idx, val = encode_codes(random_topk_sae(sae, s), acts)
        rc = RandomCodes(idx, val, codes.offsets, codes.n_latents)
        S[name], freq[name] = jet_summaries(rc, pt), token_freq(rc)
    log(f"{site}: {n:,} jets, {len(qlat)} qualifying latents; summaries and random "
        "dictionaries ready")

    cols = {"sae": qlat} | {r: np.flatnonzero(freq[r] > 0) for r in rnames}
    scores = {}
    for name, c in cols.items():
        log(f"matched scores, {name} ({len(c)} latents)")
        scores[name] = matched_scores(S[name], c, jc["summaries"], obs, label,
                                      jc["observables"], jc["nuisances"], jc["min_cell"],
                                      jc["tuning_bins"], log)
    del S
    from_dicts = {"sae": rnames} | {r: [x for x in rnames if x != r] for r in rnames}
    pools = pools_for(freq, cols, from_dicts, jc["pool_size"])
    index = {k: {int(j): i for i, j in enumerate(c)} for k, c in cols.items()}
    bar = bars(scores, pools, index, jc["d1_margin"])
    top_only = jc.get("d1_top_only", [])
    marg = {k: deciding_margins(scores[k], bar[k], jc["observables"], top_only) for k in cols}
    log("scores, pools, bars and margins done")

    # margins of every pair, SAE and random
    rows = []
    for k, c in cols.items():
        for (o, s), v in marg[k].items():
            rows.append(pd.DataFrame({"dictionary": k, "latent": c, "freq": freq[k][c],
                                      "observable": o, "score": s, "margin": v}))
    pd.concat(rows).to_csv(out / "margins.csv.gz", index=False, float_format="%.5f",
                           compression={"method": "gzip", "mtime": 0})

    # check: the recomputed SAE table against the site run's A_d1.csv
    chk = None
    if args.site_run and not args.n_jets:
        A = pd.read_csv(Path(args.site_run) / "jets" / "A_d1.csv")
        diffs = {}
        for s in ("rho", "eta"):
            mine = np.array([scores["sae"][(r.population, r.observable)][s][index["sae"][r.latent]]
                             for r in A.itertuples()])
            mb = np.array([bar["sae"][(r.population, r.observable, s)][index["sae"][r.latent]]
                           for r in A.itertuples()])
            diffs[f"{s}_score_max_abs_diff"] = float(np.abs(mine - A[f"{s}_m"]).max())
            diffs[f"{s}_bar_max_abs_diff"] = float(np.abs(mb - A[f"{s}_threshold"]).max())
        C = pd.read_csv(Path(args.site_run) / "jets" / "candidates.csv")
        real_stats, _ = stats(marg["sae"], np.arange(len(qlat)))
        diffs |= {"n_candidates_site_run": len(C), "n_candidates_recomputed":
                  real_stats["n_pairs"]}
        chk = diffs
        pd.DataFrame([diffs]).to_csv(out / "check.csv", index=False)
        log(f"check against {args.site_run}: {diffs}")

    # stand-in draws
    rng = np.random.default_rng(cfg["seed"] + 11)
    real_freq = freq["sae"][qlat]
    drows, prows = [], []
    for r in rnames:
        alive = cols[r]
        for dr in range(n_draws):
            lat = draw_standins(real_freq, freq[r], alive, n_choices, rng)
            pos = np.array([index[r][int(j)] for j in lat])
            st, pairs = stats(marg[r], pos)
            ratio = np.abs(np.log10(freq[r][lat]) - np.log10(real_freq))
            drows.append({"dictionary": r, "draw": dr, **st,
                          "rate_match_median_abs_log10": float(np.median(ratio))})
            prows += [{"dictionary": r, "draw": dr, "latent": int(cols[r][p]), "observable": o,
                       "score": s, "margin": m} for p, o, s, m in pairs]
    D = pd.DataFrame(drows)
    D.to_csv(out / "draws.csv", index=False, float_format="%.5f")
    P = pd.DataFrame(prows, columns=["dictionary", "draw", "latent", "observable", "score",
                                     "margin"])
    P.to_csv(out / "null_pairs.csv.gz", index=False, float_format="%.5f",
             compression={"method": "gzip", "mtime": 0})
    log(f"{len(D)} stand-in draws done")

    # the real candidates against the chance distribution
    real, rpairs = stats(marg["sae"], np.arange(len(qlat)))
    n_tot = len(D)
    rp = []
    for p, o, s, m in rpairs:
        rp.append({"site": site, "latent": int(qlat[p]), "observable": o, "score": s,
                   "margin": m, "share_draws_max_margin_ge": float((D.max_margin >= m).mean()),
                   "expected_chance_pairs_margin_ge": float((P.margin >= m).sum() / n_tot),
                   "expected_chance_pairs_same_observable_score_ge": float(
                       ((P.observable == o) & (P.score == s) & (P.margin >= m)).sum() / n_tot)})
    RP = pd.DataFrame(rp, columns=[
        "site", "latent", "observable", "score", "margin", "share_draws_max_margin_ge",
        "expected_chance_pairs_margin_ge", "expected_chance_pairs_same_observable_score_ge"]
    ).sort_values("margin", ascending=False)
    RP.to_csv(out / "real_pairs.csv", index=False, float_format="%.4f")
    summ = {"site": site, "n_qualifying": len(qlat), "n_draws_total": n_tot,
            "real_pairs": real["n_pairs"], "real_latents": real["n_latents"],
            "chance_pairs_mean": float(D.n_pairs.mean()),
            "chance_pairs_q025": float(D.n_pairs.quantile(0.025)),
            "chance_pairs_q975": float(D.n_pairs.quantile(0.975)),
            "share_draws_ge_real": float((D.n_pairs >= real["n_pairs"]).mean()),
            "chance_latents_mean": float(D.n_latents.mean())}
    for t in THRESHOLDS:
        summ[f"chance_pairs_margin_ge_{t}_mean"] = float(D[f"n_margin_ge_{t}"].mean())
        summ[f"share_draws_any_margin_ge_{t}"] = float((D.max_margin >= t).mean())
        summ[f"real_pairs_margin_ge_{t}"] = real[f"n_margin_ge_{t}"]
    summ["real_max_margin"] = real["max_margin"]
    summ["chance_max_margin_median"] = float(D.max_margin.median())
    pd.DataFrame([summ]).to_csv(out / "site_summary.csv", index=False, float_format="%.4f")

    md = [f"# Rule D1 by chance at {site}\n",
          "Stand-in \"reliable\" latents taken from random dictionaries (same number and firing "
          "rates as the real ones) are put through rule D1 exactly like the SAE's. Every "
          "candidate they produce is a false candidate. "
          f"{n_draws} draws per random dictionary, 3 dictionaries.\n",
          f"- Real candidate pairs: **{real['n_pairs']}** (from {real['n_latents']} latents).",
          f"- Chance candidate pairs: mean **{summ['chance_pairs_mean']:.1f}**, 95% range "
          f"{summ['chance_pairs_q025']:.0f}–{summ['chance_pairs_q975']:.0f}; "
          f"{summ['share_draws_ge_real']:.0%} of draws have at least as many as the real SAE.",
          *[f"- Margin ≥ {t}: real {real[f'n_margin_ge_{t}']}, chance mean "
            f"{summ[f'chance_pairs_margin_ge_{t}_mean']:.2f}; share of draws with at least one: "
            f"{summ[f'share_draws_any_margin_ge_{t}']:.0%}." for t in THRESHOLDS],
          ""]
    if chk:
        md.append("Check: recomputed SAE scores and bars match the site run's `A_d1.csv` to "
                  f"{max(v for k, v in chk.items() if 'diff' in k):.1e}; candidates "
                  f"{chk['n_candidates_recomputed']} (site run: "
                  f"{chk['n_candidates_site_run']}).\n")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print("\n".join(md))
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
