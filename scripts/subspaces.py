"""Subspace analyses at one particle site (DECISIONS.md, Nov 26 "framing and Freeze 2/3
direction", item C1: a, b, d); `discovery` only. Selection always on one half of the jets,
scores on the other half.

1b, co-activation groups (``S1b_groups.csv``, ``S1b_tokens.csv``). Latents are grouped by how
often they fire on the same particle (NPMI of on/off codes; jetsae.groups), giving candidate
groups of 2..16 latents. For each quantity and class, and each group-size bucket, the group
whose decoder span best predicts the quantity on the training half (least squares on the
projections of the jet-mean activation onto the span; targets as normal scores) is scored on
the test half against: the single best latent (its decoder direction, chosen the same way);
random groups of the same size and firing rates, unselected (200 draws; 50 at particle level)
and selected the same way (one rate-matched random group per candidate, best on the training
half; 20 repeats, 10 at particle level); the
top principal components of the same rank; and the full 128-dimensional activation. The same
at particle level for subjet membership in top jets (stratified AUROC within p_T-rank ×
ΔR cells, as part C).

1a, cross-seed reproducibility (``S1a_crossseed.csv``; Gerasimov et al., arXiv 2606.12138).
The same selection is run with the SAE seeds 1 and 2 (same recipe, Freeze 1a check seeds):
the single best latent, the first 4 distinct latents of part B's forward selection (``fs4``),
and the best co-activation group per size bucket. Seed 0's span is compared with seed 1's and
seed 2's (mean squared cosine of principal angles; share of seed 0's in-span variance kept by
the other span) against (i) rate-matched random groups of the same size in both seeds,
unselected, and (ii) the same selection in two different random dictionaries (how much any
selected span is forced by the quantity itself). Single latents: |cosine| between the two
seeds' best latents and the nearest-neighbour cosine of seed 0's best latent in the other seed,
against rate-matched random latents.

1d, inside the groups (``S1d_members.csv``, ``S1d_pairs.csv``, ``S1d_groups.csv``): for the
best co-activation groups (buckets 3-4 and 5-8) and the fs4 group, each member's tuning curve
(mean activation summary per tenth of the quantity, within class) and every pair's
co-activation (NPMI on particles; share of jets where both fire). Mutually exclusive members
with ordered peaks suggest tiling; co-firing members suggest splitting.

Usage: python scripts/subspaces.py --config configs/atlas/full_L2.yaml
           --extras configs/atlas/extras.yaml [--run-id ID] [--n-jets N] [--parts 1a,1b,1d]

Outputs in results/atlas/<part_run>/<run-id>/subspaces/.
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_jets import RandomCodes, dense_pooled, population  # noqa: E402
from discovery_baselines import load_site_inputs  # noqa: E402

from jetsae.analysis_data import load_token_observables  # noqa: E402
from jetsae.atlas import (  # noqa: E402
    encode_codes,
    jet_summaries,
    random_topk_sae,
    token_freq,
    tuning_curve,
)
from jetsae.baselines import top_pcs  # noqa: E402
from jetsae.groups import (  # noqa: E402
    cooccurrence,
    dendrogram_groups,
    npmi,
    orth_basis,
    overlap,
    rate_matched,
    rate_neighbours,
    span_fit,
    span_train_r2,
    stratified_auc,
    variance_kept,
)
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402
from jetsae.sparse_probe import fs_latents, normal_scores  # noqa: E402,F401

SUMM = ("mean", "max", "ptw")


def unit_cols(W: np.ndarray) -> np.ndarray:
    return W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-12)


class Dictionary:
    """One dictionary at the site: decoder directions, discovery codes, jet summaries, rates,
    co-activation candidates."""

    def __init__(self, name, W, idx, val, offsets, pt, n_latents, S=None, freq=None):
        self.name, self.W = name, unit_cols(np.asarray(W, np.float64))
        self.idx, self.val = idx, val
        if S is None:
            rc = RandomCodes(idx, val, offsets, n_latents)
            S, freq = jet_summaries(rc, pt), token_freq(rc)
        self.S, self.freq = S, freq
        self.L = n_latents
        self.groups, self.npmi = None, None

    def coactivation(self, rows: np.ndarray, max_size: int):
        cnt, co, n = cooccurrence(np.asarray(self.idx[rows]), self.L)
        self.npmi = npmi(cnt, co, n)
        self.groups = dendrogram_groups(self.npmi, cnt > 0, 2, max_size)
        self.neigh = rate_neighbours(self.freq)


def best_single(M_tr, y_tr, M_te, y_te, D: Dictionary):
    """Best decoder direction by train R² (squared correlation of the 1-d projection)."""
    alive = np.flatnonzero(D.freq > 0)
    Mc, yc = M_tr - M_tr.mean(0), y_tr - y_tr.mean()
    P = Mc @ D.W[:, alive]
    r = (P.T @ yc) / np.maximum(np.linalg.norm(P, axis=0) * np.linalg.norm(yc), 1e-300)
    j = int(alive[np.argmax(r**2)])
    tr, te = span_fit(M_tr, y_tr, M_te, y_te, D.W[:, [j]])
    return j, tr, te


def best_group(Mc_tr, yc_tr, groups, W, lo, hi):
    """Best candidate (lo ≤ size ≤ hi) by train R² of its decoder span: (index, train R²)."""
    cand = [i for i, g in enumerate(groups) if lo <= len(g) <= hi]
    if not cand:
        return None, np.nan, 0
    sc = [span_train_r2(Mc_tr, yc_tr, orth_basis(W, groups[i])) for i in cand]
    b = int(np.argmax(sc))
    return cand[b], float(sc[b]), len(cand)


def part_1b_jets(dicts, M, ctx, ec, C, Vpca, rng, log):
    sc = ec["subspaces"]
    D0 = dicts["s0"]
    rows, best = [], {}
    for q in ec["quantities"]:
        for pop in ec["populations"]:
            sel = np.flatnonzero(population(ctx.label, pop))
            y = normal_scores(ctx.obs[q].to_numpy()[sel])
            perm = rng.permutation(len(sel))
            h = len(sel) // 2
            tr, te = sel[perm[:h]], sel[perm[h:]]
            ytr, yte = y[perm[:h]], y[perm[h:]]
            Mc, yc = M[tr] - M[tr].mean(0), ytr - ytr.mean()
            j1, s_tr, s_te = best_single(M[tr], ytr, M[te], yte, D0)
            dense_te = span_fit(M[tr], ytr, M[te], yte, np.eye(M.shape[1]))[1]
            base = {"site": ctx.site, "quantity": q, "population": pop}
            for lo, hi in sc["size_buckets"]:
                t0 = time.time()
                gi, g_tr, n_cand = best_group(Mc, yc, D0.groups, D0.W, lo, hi)
                if gi is None:
                    continue
                g = D0.groups[gi]
                B = orth_basis(D0.W, g)
                _, g_te = span_fit(M[tr], ytr, M[te], yte, B)
                r = B.shape[1]
                unsel = [span_fit(M[tr], ytr, M[te], yte,
                                  orth_basis(D0.W, rate_matched(g, D0.neigh, rng)))[1]
                         for _ in range(sc["n_random_groups"])]
                cand = [c for c in D0.groups if lo <= len(c) <= hi]
                selr = []
                for _ in range(20):
                    rg = [rate_matched(c, D0.neigh, rng) for c in cand]
                    s_ = [span_train_r2(Mc, yc, orth_basis(D0.W, x)) for x in rg]
                    selr.append(span_fit(M[tr], ytr, M[te], yte,
                                         orth_basis(D0.W, rg[int(np.argmax(s_))]))[1])
                pca_te = span_fit(M[tr], ytr, M[te], yte, Vpca[:, :r])[1]
                rows.append({**base, "bucket": f"{lo}-{hi}", "n_candidates": n_cand,
                             "group": " ".join(map(str, g)), "group_size": len(g), "rank": r,
                             "group_train_r2": g_tr, "group_test_r2": g_te,
                             "single_latent": j1, "single_test_r2": s_te,
                             "random_unselected_median": float(np.median(unsel)),
                             "random_unselected_q95": float(np.quantile(unsel, 0.95)),
                             "random_selected_median": float(np.median(selr)),
                             "random_selected_q95": float(np.quantile(selr, 0.95)),
                             "pca_same_rank_test_r2": pca_te, "dense_test_r2": dense_te,
                             "group_var_share": float(np.trace(B.T @ C @ B) / np.trace(C))})
                best[(q, pop, f"{lo}-{hi}")] = g
                log(f"1b {q} {pop} {lo}-{hi}: group {g_te:.3f} single {s_te:.3f} random "
                    f"sel {np.median(selr):.3f} pca {pca_te:.3f} ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows), best


def part_1b_tokens(dicts, ctx, cfg, ec, Vpca, rng, log):
    """Subjet membership per particle (top jets), from projections onto group spans."""
    sc, tc = ec["subspaces"], cfg["tokens"]
    D0 = dicts["s0"]
    off = ctx.codes.offsets
    top = np.flatnonzero(ctx.label == 1)
    jets = np.sort(rng.choice(top, min(sc["token_jets"], len(top)), replace=False))
    rows_t = np.concatenate([np.arange(off[j], off[j + 1]) for j in jets])
    jet_of = np.repeat(jets, np.diff(off)[jets])
    X = np.asarray(ctx.acts[rows_t], np.float64)
    tobs = load_token_observables(cfg["split"]).iloc[rows_t]
    tok = ctx.tokens.iloc[rows_t]
    if not np.array_equal(tobs["jet_id"].to_numpy(), tok["jet_id"].to_numpy()):
        raise RuntimeError("token observables and export tokens are not aligned")
    rank_b = np.searchsorted(tc["rank_edges"], tok["rank"].to_numpy(), side="right") - 1
    dr = np.hypot(tok["deta"].to_numpy(), tok["dphi"].to_numpy())
    dr_b = np.searchsorted(tc["dr_edges"], dr, side="right") - 1
    cells = rank_b * 10 + dr_b
    half = np.isin(jet_of, rng.permutation(jets)[: len(jets) // 2])
    tr, te = half, ~half
    rows = []
    for lab_name in sc["token_labels"]:
        k = int(lab_name[-1])
        lab = (tobs["subjet3"].to_numpy() == k).astype(np.float64)
        Xc, yc = X[tr] - X[tr].mean(0), lab[tr] - lab[tr].mean()

        def auc_of(B, Xc=Xc, yc=yc, lab=lab):
            coef, *_ = np.linalg.lstsq(Xc @ B, yc, rcond=None)
            return stratified_auc(X[te] @ B @ coef, lab[te], cells[te])

        alive = np.flatnonzero(D0.freq > 0)
        P = Xc @ D0.W[:, alive]
        rr = (P.T @ yc) / np.maximum(np.linalg.norm(P, axis=0) * np.linalg.norm(yc), 1e-300)
        j1 = int(alive[np.argmax(rr**2)])
        single = auc_of(D0.W[:, [j1]])
        dense = auc_of(np.eye(X.shape[1]))
        for lo, hi in sc["size_buckets"]:
            gi, g_tr, n_cand = best_group(Xc, yc, D0.groups, D0.W, lo, hi)
            if gi is None:
                continue
            g = D0.groups[gi]
            B = orth_basis(D0.W, g)
            unsel = [auc_of(orth_basis(D0.W, rate_matched(g, D0.neigh, rng)))
                     for _ in range(50)]
            cand = [c for c in D0.groups if lo <= len(c) <= hi]
            selr = []                              # selected the same way, 10 repeats
            for _ in range(10):
                rg = [rate_matched(c, D0.neigh, rng) for c in cand]
                s_ = [span_train_r2(Xc, yc, orth_basis(D0.W, x)) for x in rg]
                selr.append(auc_of(orth_basis(D0.W, rg[int(np.argmax(s_))])))
            rows.append({"site": ctx.site, "label": lab_name, "population": "top",
                         "bucket": f"{lo}-{hi}", "n_candidates": n_cand,
                         "group": " ".join(map(str, g)), "rank": B.shape[1],
                         "group_test_auc": auc_of(B), "single_latent": j1,
                         "single_test_auc": single,
                         "random_unselected_median": float(np.median(unsel)),
                         "random_unselected_q95": float(np.quantile(unsel, 0.95)),
                         "random_selected_median": float(np.median(selr)),
                         "random_selected_max": float(np.max(selr)),
                         "pca_same_rank_test_auc": auc_of(Vpca[:, :B.shape[1]]),
                         "dense_test_auc": dense, "n_particles_test": int(te.sum())})
        log(f"1b tokens {lab_name} done")
    return pd.DataFrame(rows)


def part_1a(dicts, rdicts, M, ctx, ec, C, rng, log):
    sc = ec["subspaces"]
    seeds = [k for k in dicts if k != "s0"]
    rows = []
    for q in ec["quantities"]:
        for pop in ec["populations"]:
            sel = np.flatnonzero(population(ctx.label, pop))
            y = normal_scores(ctx.obs[q].to_numpy()[sel])
            perm = rng.permutation(len(sel))
            h = len(sel) // 2
            tr, te = sel[perm[:h]], sel[perm[h:]]
            ytr, yte = y[perm[:h]], y[perm[h:]]
            Mc, yc = M[tr] - M[tr].mean(0), ytr - ytr.mean()
            t0 = time.time()
            sel_groups = {}                       # (dict, method) -> latent ids
            for name, D in {**dicts, **rdicts}.items():
                j, _, _ = best_single(M[tr], ytr, M[te], yte, D)
                sel_groups[(name, "single")] = np.array([j])
                sel_groups[(name, "fs4")] = fs_latents(D.S, tr, ytr, D.L, sc["fs_latents"])
                if D.groups is not None:
                    for lo, hi in sc["size_buckets"]:
                        gi, _, _ = best_group(Mc, yc, D.groups, D.W, lo, hi)
                        if gi is not None:
                            sel_groups[(name, f"coact{lo}-{hi}")] = D.groups[gi]
            methods = sorted({m for _, m in sel_groups})
            base = {"site": ctx.site, "quantity": q, "population": pop}
            for m in methods:
                if ("s0", m) not in sel_groups:
                    continue
                g0 = sel_groups[("s0", m)]
                U0 = orth_basis(dicts["s0"].W, g0)
                te0 = span_fit(M[tr], ytr, M[te], yte, U0)[1]
                for s in seeds:
                    if (s, m) not in sel_groups:
                        continue
                    gs = sel_groups[(s, m)]
                    Us = orth_basis(dicts[s].W, gs)
                    rnd = []
                    for _ in range(sc["n_random_groups"]):
                        a = orth_basis(dicts["s0"].W, rate_matched(g0, dicts["s0"].neigh, rng))
                        b = orth_basis(dicts[s].W, rate_matched(gs, dicts[s].neigh, rng))
                        rnd.append(overlap(a, b))
                    r = {**base, "method": m, "seed_pair": f"s0-{s}", "size_s0": len(g0),
                         "size_other": len(gs), "latents_s0": " ".join(map(str, g0)),
                         "latents_other": " ".join(map(str, gs)),
                         "overlap": overlap(U0, Us), "var_kept_s0_in_other":
                             variance_kept(U0, Us, C), "var_kept_other_in_s0":
                             variance_kept(Us, U0, C),
                         "random_unselected_overlap_median": float(np.median(rnd)),
                         "random_unselected_overlap_q95": float(np.quantile(rnd, 0.95)),
                         "test_r2_s0": te0,
                         "test_r2_other": span_fit(M[tr], ytr, M[te], yte, Us)[1]}
                    if m == "single":
                        d0 = dicts["s0"].W[:, g0[0]]
                        alive_s = dicts[s].freq > 0
                        nn = np.abs(d0 @ dicts[s].W[:, alive_s]).max()
                        rl = rng.choice(np.flatnonzero(dicts["s0"].freq > 0), 200)
                        nn_r = np.abs(dicts["s0"].W[:, rl].T @ dicts[s].W[:, alive_s]).max(1)
                        r.update({"abs_cos_best": float(abs(d0 @ dicts[s].W[:, gs[0]])),
                                  "nn_cos_s0_best_in_other": float(nn),
                                  "nn_cos_random_latent_median": float(np.median(nn_r)),
                                  "nn_cos_random_latent_q95": float(np.quantile(nn_r, 0.95))})
                    rows.append(r)
                # selected spans in random dictionaries (any selected span is pulled towards
                # the quantity's own direction)
                rk = [k for k in rdicts if (k, m) in sel_groups]
                ov = [overlap(orth_basis(rdicts[a].W, sel_groups[(a, m)]),
                              orth_basis(rdicts[b].W, sel_groups[(b, m)]))
                      for i, a in enumerate(rk) for b in rk[i + 1:]]
                if ov:
                    rows.append({**base, "method": m, "seed_pair": "random dictionaries",
                                 "overlap": float(np.mean(ov)), "overlap_max": float(np.max(ov)),
                                 "test_r2_other": float(np.mean(
                                     [span_fit(M[tr], ytr, M[te], yte,
                                               orth_basis(rdicts[k].W, sel_groups[(k, m)]))[1]
                                      for k in rk]))})
            log(f"1a {q} {pop} ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows)


def part_1d(D0: Dictionary, groups: dict, ctx, ec):
    """Tuning curves and co-activation inside each given group."""
    nb = ec["subspaces"]["tuning_bins"]
    off = ctx.codes.offsets
    idx = np.asarray(D0.idx)
    mrows, prows, grows = [], [], []
    for (q, pop, kind), g in groups.items():
        sel = population(ctx.label, pop)
        y = ctx.obs[q].to_numpy()[sel]
        peaks, signs = [], []
        for j in g:
            for s in ("mean", "max"):
                x = D0.S[s][sel, j]
                c = tuning_curve(x, y, nb)
                z = (c - x.mean()) / (x.std() or 1.0)
                mrows += [{"site": ctx.site, "quantity": q, "population": pop, "group": kind,
                           "latent": int(j), "summary": s, "bin": b, "z_mean": v}
                          for b, v in enumerate(z)]
                if s == "mean":
                    peaks.append(int(np.argmax(c)))
                    signs.append(float(np.sign(np.corrcoef(x, y)[0, 1])) if x.std() else 0.0)
        # jet-level co-firing: share of jets (in the class) where both fire
        fires = {}
        for j in g:
            hit = np.zeros(len(off) - 1, bool)
            t = np.nonzero((idx == j).any(axis=1))[0]
            hit[np.searchsorted(off, t, side="right") - 1] = True
            fires[j] = hit[sel]
        nps = []
        for a_i, a in enumerate(g):
            for b in g[a_i + 1:]:
                v = float(D0.npmi[a, b])
                nps.append(v)
                both = (fires[a] & fires[b]).mean()
                either = (fires[a] | fires[b]).mean()
                prows.append({"site": ctx.site, "quantity": q, "population": pop, "group": kind,
                              "latent_a": int(a), "latent_b": int(b), "npmi_particles": v,
                              "jets_both_over_either": float(both / either) if either else np.nan})
        med = float(np.median(nps)) if nps else np.nan
        distinct = len(set(peaks))
        grows.append({"site": ctx.site, "quantity": q, "population": pop, "group": kind,
                      "latents": " ".join(map(str, g)), "size": len(g),
                      "median_pair_npmi": med, "share_pairs_exclusive": float(
                          np.mean(np.array(nps) < 0)) if nps else np.nan,
                      "peak_bins": " ".join(map(str, peaks)), "distinct_peaks": distinct,
                      "signs": " ".join(f"{s:+.0f}" for s in signs),
                      "pattern": ("exclusive, ordered peaks (tiling-like)"
                                  if med < 0 and distinct >= max(2, len(g) - 1)
                                  else "exclusive" if med < 0
                                  else "co-firing, same trend (splitting-like)"
                                  if len(set(signs)) == 1 else "co-firing, mixed trends")})
    return pd.DataFrame(mrows), pd.DataFrame(prows), pd.DataFrame(grows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="site atlas config (full_L<i>.yaml)")
    ap.add_argument("--extras", required=True, help="configs/atlas/extras.yaml")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None, help="first N jets only (dev runs)")
    ap.add_argument("--parts", default="1a,1b,1d")
    args = ap.parse_args()
    cfg, ec = load_config(args.config), load_config(args.extras)
    parts = set(args.parts.split(","))
    sc = ec["subspaces"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "subspaces"
    write_run_info(out, args.config, extras=args.extras, parts=sorted(parts),
                   n_jets=args.n_jets)
    shutil.copy2(args.extras, out / Path(args.extras).name)
    torch.manual_seed(ec["seed"])
    rng = np.random.default_rng(ec["seed"])
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:6.0f} s] {msg}", flush=True)

    ctx = load_site_inputs(cfg, args.n_jets, log, random_codes=True)
    off, L = ctx.codes.offsets, ctx.codes.n_latents
    M = dense_pooled(ctx.acts, off)
    pick = np.sort(rng.choice(len(ctx.acts), min(500000, len(ctx.acts)), replace=False))
    sample = np.asarray(ctx.acts[pick], np.float64)
    C = np.cov(sample, rowvar=False)
    _, Vpca, _ = top_pcs(sample)
    del sample
    tok_rows = np.sort(rng.choice(ctx.codes.n_tokens, min(sc["token_sample"],
                                                          ctx.codes.n_tokens), replace=False))
    dicts = {"s0": Dictionary("s0", ctx.sae.W_dec.detach().numpy(), ctx.codes.idx,
                              ctx.codes.val, off, ctx.pt, L, ctx.S, ctx.freq)}
    if "1a" in parts:
        for s in (1, 2):
            sae_s, _ = load_sae(ctx.root / ctx.site / ctx.codes.sae_run / "check_seeds"
                                / f"s{s}.pt")
            idx, val = encode_codes(sae_s, ctx.acts)
            dicts[f"s{s}"] = Dictionary(f"s{s}", sae_s.W_dec.detach().numpy(), idx, val, off,
                                        ctx.pt, L)
            log(f"SAE seed {s} encoded")
    rdicts = {f"r{s}": Dictionary(f"r{s}", random_topk_sae(ctx.sae, s).W_dec.detach().numpy(),
                                  *ctx.rcodes[s], off, ctx.pt, L, ctx.Srand[s], ctx.rfreq[s])
              for s in ctx.rcodes}
    for name, D in dicts.items():
        D.coactivation(tok_rows, sc["max_group"])
        log(f"{name}: {len(D.groups)} co-activation candidate groups")

    if "1b" in parts or "1d" in parts:
        G, best = part_1b_jets(dicts, M, ctx, ec, C, Vpca, rng, log)
        G.to_csv(out / "S1b_groups.csv", index=False, float_format="%.5f")
        T = part_1b_tokens(dicts, ctx, cfg, ec, Vpca, rng, log)
        T.to_csv(out / "S1b_tokens.csv", index=False, float_format="%.5f")
    if "1a" in parts:
        X = part_1a(dicts, rdicts, M, ctx, ec, C, rng, log)
        X.to_csv(out / "S1a_crossseed.csv", index=False, float_format="%.5f")
    if "1d" in parts:
        groups = {(q, p, f"coact{b}"): g for (q, p, b), g in best.items()
                  if b in ("3-4", "5-8")}
        for q in ec["quantities"]:
            for p in ec["populations"]:
                sel = np.flatnonzero(population(ctx.label, p))
                y = normal_scores(ctx.obs[q].to_numpy()[sel])
                h = np.random.default_rng([ec["seed"], 4]).permutation(len(sel))[: len(sel) // 2]
                groups[(q, p, "fs4")] = fs_latents(dicts["s0"].S, sel[h], y[h], L,
                                                   sc["fs_latents"])
        Mm, Pp, Gg = part_1d(dicts["s0"], groups, ctx, ec)
        Mm.to_csv(out / "S1d_members.csv.gz", index=False, float_format="%.4f",
                  compression={"method": "gzip", "mtime": 0})
        Pp.to_csv(out / "S1d_pairs.csv", index=False, float_format="%.4f")
        Gg.to_csv(out / "S1d_groups.csv", index=False, float_format="%.4f")
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
