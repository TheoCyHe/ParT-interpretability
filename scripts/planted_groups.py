"""Known-answer check for the subspace methods (DECISIONS.md, Nov 26 "framing and Freeze 2/3
direction", item C1c), on the harder planted test (PR #28: directions inside the top 10
principal components of L2, F1-F4). There, each planted direction is matched by 4-5 SAE
latents with decoder cosine ≥ 0.9 ("split" latents). Do the group methods put them together?

Inputs: the planted SAEs with seeds 0, 1, 2 (same planted data and hold-out; seed 0 from job
34824821, seeds 1 and 2 from ``planted_control.py --sae-seed``), planted discovery rebuilt on the
fly exactly as in the planted test (no planted activations are stored), and three random
dictionaries from the seed-0 planted SAE.

For each planted feature (F2, F4: per-jet on/off, scored on the jet-mean activation within top
and within QCD jets; F1: per-particle on/off, F3: per-particle strength c, scored on particles
of 4,000 jets), with selection on one half and scores on the other:
  - ``aligned``: the latents of each seed with decoder cosine ≥ 0.9 with the planted direction,
    their pairwise co-activation (NPMI on particles) and whether one co-activation candidate
    group holds them;
  - ``best groups``: the co-activation group whose span predicts the feature best (per size
    bucket), the single best decoder direction, and part B's forward selection (first 4
    distinct latents, ``fs4``): how many aligned latents each contains, how much of the
    planted direction its span holds (‖Bᵀu‖², 1 = all), and its test R²;
  - ``cross-seed``: overlap of seed 0's selected span with seeds 1 and 2 (as in subspaces.py);
  - ``D2``: the k-sparse probe (k = 1..8, SAE vs the three random dictionaries; jet summaries
    for F2/F4, particle activations for F1/F3): does a small group beat random by 0.05?

Usage: python scripts/planted_groups.py --config configs/planted/L2_seed0_pcspan.yaml
           --extras configs/atlas/extras.yaml [--run-id ID]
       dev (CPU): add --dev --n-jets 3000 --n-steps 2000 (SAEs from planted_control.py --dev)

Outputs in results/planted/<part_run>/<run-id>/groups/.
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
from atlas_jets import dense_pooled  # noqa: E402
from planted_control import (  # noqa: E402
    head,
    magnitude_from_codes,
    planted_directions,
    split_plan,
)
from subspaces import Dictionary, best_group, best_single, fs_latents  # noqa: E402

from jetsae import paths  # noqa: E402
from jetsae.acts import open_cache  # noqa: E402
from jetsae.analysis_data import (  # noqa: E402
    load_code_tables,
    load_jet_observables,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import dense_codes, encode_codes, random_topk_sae  # noqa: E402
from jetsae.groups import orth_basis, overlap, span_fit  # noqa: E402
from jetsae.planted_site import plant_  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402
from jetsae.sparse_probe import forward_select, ksparse_curve, normal_scores  # noqa: E402

FEATS = {"F1": ("particle", 0), "F2": ("jet", 1), "F3": ("particle", 2), "F4": ("jet", 3)}


def capture(B: np.ndarray, u: np.ndarray) -> float:
    """Share of the unit direction u inside span B: ‖Bᵀu‖²."""
    return float(((B.T @ u) ** 2).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--extras", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--n-steps", type=int, default=None)
    args = ap.parse_args()
    cfg, ec = load_config(args.config), load_config(args.extras)
    base = load_config(cfg["sae_base"])
    sc = ec["subspaces"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/planted") / cfg["part_run"] / run_id / "groups"
    write_run_info(out, args.config, extras=args.extras, dev=args.dev, n_jets=args.n_jets)
    shutil.copy2(args.extras, out / Path(args.extras).name)
    rng = np.random.default_rng(ec["seed"])
    site = cfg["site"]
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:6.0f} s] {msg}", flush=True)

    # planted directions, rebuilt exactly as in the planted test
    sae0, _ = load_sae(sae_run_dir(site) / "sae.pt")
    _, mag = magnitude_from_codes(site, float(sae0.scale))
    split = "discovery" if args.dev else base["split"]
    tview = (open_site_acts(site, split, cfg["part_run"]) if args.dev else
             open_cache(paths.scratch_root() / "acts" / cfg["part_run"], site, split,
                        read_meta=False))
    tacts, toff = head(tview, args.n_jets if args.dev else None)
    jets_ho = np.random.default_rng(cfg["seed"]).random(len(toff) - 1) < base["holdout_frac"]
    U, _ = planted_directions(cfg, tacts, np.repeat(jets_ho, np.diff(toff)), tacts.shape[1], log)
    del tacts, tview
    n_steps = args.n_steps or cfg["n_steps"]
    saes = {}
    for s in (0, 1, 2):
        name = f"topk_k{cfg['k']}_x{cfg['expansion']}_s{s}_step{n_steps}" + (
            "_dev" if args.dev else "")
        saes[f"s{s}"] = load_sae(paths.sae_run_dir(cfg["part_run"], f"{site}_planted", name)
                                 / "weights.pt")[0]

    # planted discovery
    view = open_site_acts(site, "discovery", cfg["part_run"])     # with meta (F4 uses mass)
    acts, off = head(view, args.n_jets)
    plan = split_plan(cfg, view, off, acts.shape[1], mag, "discovery", U)
    A = plant_(torch.from_numpy(np.array(acts)), plan).numpy()
    n_jets, n_tok = len(off) - 1, int(off[-1])
    obs = load_jet_observables("discovery", columns=["jet_id", "label"]).iloc[:n_jets]
    tokens, _ = load_code_tables("discovery")
    pt = tokens["pt"].to_numpy()[:n_tok]
    L = saes["s0"].n_latents
    dicts = {}
    for k, m in saes.items():
        idx, val = encode_codes(m, A)
        dicts[k] = Dictionary(k, m.W_dec.detach().numpy(), idx, val, off, pt, L)
    rdicts = {}
    for s in cfg["analysis"]["random_dict_seeds"]:
        m = random_topk_sae(saes["s0"], s)
        idx, val = encode_codes(m, A)
        rdicts[f"r{s}"] = Dictionary(f"r{s}", m.W_dec.detach().numpy(), idx, val, off, pt, L)
    tok_rows = np.sort(rng.choice(n_tok, min(sc["token_sample"], n_tok), replace=False))
    for D in dicts.values():
        D.coactivation(tok_rows, sc["max_group"])
    log(f"planted discovery encoded: {n_jets:,} jets; co-activation groups "
        f"{[len(D.groups) for D in dicts.values()]}")
    best_cos = {k: np.abs(D.W.T @ U.T) for k, D in dicts.items()}          # [L, n_feat]
    s0_best = {f: int(np.argmax(best_cos["s0"][:, i])) for f, (_, i) in FEATS.items()
               if i < len(U)}
    log(f"seed-0 best-aligned latents {s0_best} (planted test, job 34824821: F1 382, F2 315, "
        f"F3 723, F4 734)")

    M = dense_pooled(A, off)
    label = obs["label"].to_numpy()
    pj = np.sort(rng.choice(n_jets, min(sc["token_jets"], n_jets), replace=False))
    prow = np.concatenate([np.arange(off[j], off[j + 1]) for j in pj])
    pjet = np.repeat(pj, np.diff(off)[pj])
    half = np.isin(pjet, rng.permutation(pj)[: len(pj) // 2])
    Xp = A[prow].astype(np.float64)
    targets = {"F1": plan.f1.astype(np.float64), "F3": plan.c.astype(np.float64),
               "F2": plan.f2_jet.astype(np.float64)}
    if plan.f4 is not None:
        targets["F4"] = plan.f4_jet.astype(np.float64)

    arows, grows, xrows, krows = [], [], [], []
    for f, y_full in targets.items():
        kind, fi = FEATS[f]
        u = U[fi] / np.linalg.norm(U[fi])
        # aligned (split) latents of each seed and their co-activation
        for k, D in dicts.items():
            al = np.flatnonzero(best_cos[k][:, fi] >= cfg["analysis"]["cos_threshold"])
            npm = [float(D.npmi[a, b]) for i, a in enumerate(al) for b in al[i + 1:]]
            holders = [g for g in D.groups if set(al) <= set(g)]
            two = [g for g in D.groups if len(set(al) & set(g)) >= 2]
            arows.append({"feature": f, "seed": k, "aligned": " ".join(map(str, al)),
                          "n_aligned": len(al),
                          "aligned_freq": " ".join(f"{D.freq[j]:.4f}" for j in al),
                          "median_pair_npmi": float(np.median(npm)) if npm else np.nan,
                          "max_pair_npmi": float(np.max(npm)) if npm else np.nan,
                          "smallest_group_holding_all": min(map(len, holders)) if holders
                          else None,
                          "smallest_group_holding_two": min(map(len, two)) if two else None,
                          "span_capture_of_u": capture(orth_basis(D.W, al), u) if len(al)
                          else np.nan})
        pops = [("top", label == 1), ("qcd", label == 0)] if kind == "jet" else [("particles",
                                                                                 None)]
        for pop, mask in pops:
            if kind == "jet":
                sel = np.flatnonzero(mask)
                y = normal_scores(y_full[sel])
                perm = rng.permutation(len(sel))
                h = len(sel) // 2
                tr, te = sel[perm[:h]], sel[perm[h:]]
                Ftr, Fte, ytr, yte = M[tr], M[te], y[perm[:h]], y[perm[h:]]
            else:
                y = y_full[prow]
                Ftr, Fte, ytr, yte = Xp[half], Xp[~half], y[half], y[~half]
            Fc, yc = Ftr - Ftr.mean(0), ytr - ytr.mean()
            sel_g = {}
            for k, D in dicts.items():
                j, _, _ = best_single(Ftr, ytr, Fte, yte, D)
                sel_g[(k, "single")] = np.array([j])
                for lo, hi in sc["size_buckets"]:
                    gi, _, _ = best_group(Fc, yc, D.groups, D.W, lo, hi)
                    if gi is not None:
                        sel_g[(k, f"coact{lo}-{hi}")] = D.groups[gi]
                if kind == "jet":
                    sel_g[(k, "fs4")] = fs_latents(D.S, tr, ytr, L, sc["fs_latents"])
                else:
                    Z = dense_codes(D.idx[prow][half], D.val[prow][half], L).astype(np.float64)
                    mu, sd = Z.mean(0), Z.std(0)
                    keep = np.flatnonzero(sd > 0)
                    ch = forward_select((Z[:, keep] - mu[keep]) / sd[keep], yc, sc["fs_latents"])
                    sel_g[(k, "fs4")] = keep[ch]
            for (k, m), g in sel_g.items():
                D = dicts[k]
                B = orth_basis(D.W, g)
                al = set(np.flatnonzero(best_cos[k][:, fi] >= cfg["analysis"]["cos_threshold"]))
                grows.append({"feature": f, "population": pop, "seed": k, "method": m,
                              "latents": " ".join(map(str, g)), "size": len(g),
                              "n_aligned_in_group": len(al & set(map(int, g))),
                              "n_aligned": len(al), "span_capture_of_u": capture(B, u),
                              "test_r2": span_fit(Ftr, ytr, Fte, yte, B)[1]})
                if k != "s0" and ("s0", m) in sel_g:
                    xrows.append({"feature": f, "population": pop, "method": m,
                                  "seed_pair": f"s0-{k}",
                                  "overlap": overlap(orth_basis(dicts["s0"].W, sel_g[("s0", m)]),
                                                     B)})
            # D2: k-sparse probe, SAE seed 0 vs the random dictionaries
            for name, D in {"sae": dicts["s0"], **rdicts}.items():
                if kind == "jet":
                    Xall = np.concatenate([D.S[s][:] for s in ("mean", "max", "ptw")], axis=1)
                    Xtr, Xte = Xall[tr], Xall[te]
                else:
                    Z = dense_codes(D.idx[prow], D.val[prow], L)
                    Xtr, Xte = Z[half], Z[~half]
                curve, ch = ksparse_curve(Xtr, ytr, Xte, yte, 8)
                krows += [{"feature": f, "population": pop, "dictionary": name, "k": kk + 1,
                           "r2": v} for kk, v in enumerate(curve)]
            log(f"{f} {pop} done")

    pd.DataFrame(arows).to_csv(out / "P_aligned.csv", index=False, float_format="%.4f")
    G = pd.DataFrame(grows)
    G.to_csv(out / "P_groups.csv", index=False, float_format="%.4f")
    pd.DataFrame(xrows).to_csv(out / "P_crossseed.csv", index=False, float_format="%.4f")
    K = pd.DataFrame(krows)
    K.to_csv(out / "P_ksparse.csv", index=False, float_format="%.4f")
    km = K.groupby(["feature", "population", "dictionary", "k"]).r2.mean().unstack("dictionary")
    km["best_random"] = km[[c for c in km if c.startswith("r")]].max(axis=1)
    km["margin"] = km["sae"] - km["best_random"]
    v = km.reset_index()
    v = v[v.k <= 4].groupby(["feature", "population"]).margin.max().reset_index()
    v["d2_pass"] = v.margin >= 0.05
    v.to_csv(out / "P_d2.csv", index=False, float_format="%.4f")
    print(v.to_string(index=False))
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
