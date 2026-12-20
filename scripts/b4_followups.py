"""B4 follow-ups F2 and F3 (Theo, Dec 2, 2026; discovery half B only).

F2  QCD jets, L4: the #377/#982 pair and the top-5 and top-20 sets (half-A attribution ranking),
    against controls matched on firing rate AND edit size: 20,000 random sets matched member by
    member on QCD-jet firing rate; the 100 whose Freeze 3 edit size (QCD jets) is closest to the
    target's (log scale) are switched off. Edit sizes of all 20,000 come from a Gram matrix of
    latent activations over QCD-jet particles (no forward pass needed). All half-B jets.
F3  Decoder families (signed cosine ≥ t) around random seed latents: for each real seed and
    t in {0.3, 0.5}, the 50 latents nearest in firing rate (class of the seed) that are not in
    the real seed's family become seeds of random families built the same way. Every family is
    switched off; reported: size, share of activation spread in its decoder span, edit size, the
    share of the property's pattern-direction variance its contributions carry, link shrinks.
    The 20,000 half-B jets of the sweep (job 35474448).

Usage: python scripts/b4_followups.py --config configs/bottomup/b4.yaml --attr <b4_attr run>
           [--steps f2 f3] [--run-id ID] [--n-jets N --max-controls N]   (smoke)
Outputs: results/bottomup/<part_run>/discovery/b4_followups/<run-id>/.
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B4")

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from jetsae.ablation import edit_intervention  # noqa: E402
from jetsae.analysis_data import sae_run_dir  # noqa: E402
from jetsae.bottomup import (  # noqa: E402
    decoder_family,
    load_half,
    matched_groups_sequential,
    switch_off_size_sq,
)
from jetsae.forward import load_part, set_fp32_precision  # noqa: E402
from jetsae.groups import orth_basis  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.rq3 import sae_delta  # noqa: E402
from jetsae.rq3_freeze3 import CLS, Harness, span_share, two_sided_pool  # noqa: E402
from jetsae.rq3_inputs import load_patterns, pattern_direction  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402
from jetsae.train import Tensors  # noqa: E402

F2_SETS = {"pair": 2, "top5": 5, "top20": 20}
F3_SEEDS = [("L3", 159, "top"), ("L3", 136, "top"), ("L3", 285, "top"), ("L4", 982, "qcd"),
            ("L4", 565, "top")]          # #565: secondary, for the L4-vs-L3 comment
F3_T = (0.3, 0.5)
PROP = {"top": "tau32", "qcd": "mass"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--attr", required=True)
    ap.add_argument("--steps", nargs="*", default=["f2", "f3"], choices=["f2", "f3"])
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--max-controls", type=int, default=None)
    ap.add_argument("--n-draws", type=int, default=20000)
    ap.add_argument("--n-random-seeds", type=int, default=50)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ec = cfg["effects"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "b4_followups" / run_id
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32 = set_fp32_precision()
    cap = (lambda n: min(n, args.max_controls)) if args.max_controls else (lambda n: n)
    t0 = time.time()
    tops = pd.read_csv(Path(args.attr) / "top_latents.csv").query(
        "model == 'part_seed0' and ranking == 'mean_abs_attr'")
    model, part_info = load_part(cfg["part_run"], device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    saes = {s: load_sae(sae_run_dir(s) / "sae.pt", device=device)[0].eval() for s in ("L3", "L4")}
    pats = {s: load_patterns(s, config=cfg["inputs"]) for s in ("L3", "L4")}
    mu = {s: pats[s]["pooled__mean"] for s in ("L3", "L4")}
    write_run_info(out, args.config, label="B4 follow-ups F2/F3 (discovery half B)",
                   split="discovery", part=part_info, device=str(device), steps=args.steps,
                   attr_run=args.attr, n_draws=args.n_draws, smoke_n_jets=args.n_jets,
                   gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                   forward=fp32)
    runs: list[dict] = []

    def flush():
        pd.DataFrame(runs).to_csv(out / "runs.csv.gz", index=False, float_format="%.6g")

    if "f2" in args.steps:
        B = load_half("B", cfg["props"], n_jets=args.n_jets)
        data = Tensors.from_arrays(B.jets, device)
        h = Harness(cfg, model, data, B.obs, {}, {"L4": mu["L4"]}, {"L4": saes["L4"]}, device,
                    np.random.default_rng([seed, 0]))
        log(f"F2: half B {h.n:,} jets")
        sae = saes["L4"]
        L = sae.W_dec.shape[1]
        G = torch.zeros(L, L, dtype=torch.float64, device=device)
        with torch.no_grad():
            for b in h.batches:
                X = b["act"][b["mask"]]
                z = sae.encode(X[b["cls"] == 0]).double()
                G += z.T @ z
            W = sae.W_dec.double()
            M = (G * (W.T @ W) / float(sae.scale) ** 2).cpu().numpy()
        ref = h.ref["L4"][0]
        rate = h.rate["L4"]["qcd"]
        rng = np.random.default_rng([seed, 401])
        top = tops[(tops.key == "L4") & (tops["class"] == "qcd")].sort_values("rank").latent
        top = [int(x) for x in top]
        pools = []
        for name, n in F2_SETS.items():
            tgt = top[:n]
            s_t = float(np.sqrt(switch_off_size_sq(M, [tgt])[0] / ref))
            draws = matched_groups_sequential(rate, tgt, args.n_draws, ec["k_nearest"], rng)
            sz = np.sqrt(switch_off_size_sq(M, draws) / ref)
            pick = np.argsort(np.abs(np.log(sz / s_t)), kind="stable")[:cap(100)]
            pools.append({"set": name, "target": " ".join(map(str, tgt)), "size_target_gram": s_t,
                          "draws": len(draws), "draw_size_median": float(np.median(sz)),
                          "draw_size_max": float(sz.max()),
                          "kept_size_min": float(sz[pick].min()),
                          "kept_size_max": float(sz[pick].max())})
            lg, size, _ = h.run_l4(sae_delta(sae, tgt))
            runs.append({"step": "f2", "id": name, "role": "target", "latents": " ".join(map(
                str, tgt)), "size_gram": s_t, **h.outcomes(lg, size)})
            for g in draws[pick]:
                lg, size, _ = h.run_l4(sae_delta(sae, list(g)))
                runs.append({"step": "f2", "id": name, "role": "control_size_matched",
                             "latents": " ".join(map(str, g)),
                             "size_gram": float(np.sqrt(switch_off_size_sq(M, [list(g)])[0] / ref)),
                             **h.outcomes(lg, size)})
            log(f"  {name}: target size {s_t:.3f}; draws median {np.median(sz):.3f}, max "
                f"{sz.max():.3f}; kept {sz[pick].min():.3f}-{sz[pick].max():.3f}")
            flush()
        pd.DataFrame(pools).to_csv(out / "f2_pools.csv", index=False, float_format="%.5g")
        del h, data

    if "f3" in args.steps:
        B = load_half("B", cfg["props"], n_per_class=ec["sweep"].get("n_per_class", 10000)
                      if not args.n_jets else None, n_jets=args.n_jets)
        data = Tensors.from_arrays(B.jets, device)
        h = Harness(cfg, model, data, B.obs, {}, mu, saes, device,
                    np.random.default_rng([seed, 0]), cache_l3=True)
        log(f"F3: {h.n:,} half-B jets (jet hash {B.info['jet_ids_sha256'][:12]})")
        rng = np.random.default_rng([seed, 402])
        fam_rows = []
        for site, j, cname in F3_SEEDS:
            sae = saes[site]
            W = sae.W_dec.detach().cpu().numpy().astype(np.float64)
            alive = (h.rate[site]["top"] > 0) | (h.rate[site]["qcd"] > 0)
            rate = h.rate[site][cname]
            S = pats[site][f"{cname}__cov"].astype(np.float64)
            for t in F3_T:
                real = decoder_family(W, j, t, alive)
                pool, _ = two_sided_pool(rate, j, 4 * args.n_random_seeds, exclude=real)
                d = np.abs(np.log10(rate[pool]) - np.log10(rate[j]))
                rseeds = [int(x) for x in pool[np.argsort(d, kind="stable")]
                          [:cap(args.n_random_seeds)]]
                for role, sd in [("real", j)] + [("random", r) for r in rseeds]:
                    fam = real if role == "real" else decoder_family(W, sd, t, alive)
                    fam_rows.append({"site": site, "seed": j, "cls": cname, "t": t, "role": role,
                                     "family_seed": sd, "n_latents": len(fam),
                                     "span_share": span_share(orth_basis(W, fam), S),
                                     "latents": " ".join(map(str, fam))})
                log(f"  {site} #{j} t={t}: real family {len(real)}; {len(rseeds)} random seeds")
        fams = pd.DataFrame(fam_rows)
        # share of the property's pattern-direction variance carried by each family's
        # contributions, over the seed class's particles (one pass, all families at once)
        for site in ("L3", "L4"):
            sae = saes[site]
            sub = fams[fams.site == site]
            if sub.empty:
                continue
            ind = torch.zeros(sae.W_dec.shape[1], len(sub), device=device)
            for k, lat in enumerate(sub.latents):
                ind[[int(x) for x in lat.split()], k] = 1.0
            acc = {c: {"s": torch.zeros(len(sub), dtype=torch.float64, device=device),
                       "ss": torch.zeros(len(sub), dtype=torch.float64, device=device),
                       "xs": 0.0, "xss": 0.0, "n": 0} for c in CLS}
            u = {c: torch.as_tensor(pattern_direction(pats[site], c, PROP[c]),
                                    dtype=torch.float32, device=device) for c in CLS}
            with torch.no_grad():
                for b in h.batches:
                    X = b["act"][b["mask"]] if site == "L4" else b["act3"]
                    z = sae.encode(X)
                    for c, ci in CLS.items():
                        m = b["cls"] == ci
                        a = z[m] * ((u[c] @ sae.W_dec) / sae.scale)[None]     # [T, L]
                        f = (a @ ind).double()                                # [T, F]
                        xp = (X[m] @ u[c]).double()
                        acc[c]["s"] += f.sum(0)
                        acc[c]["ss"] += (f ** 2).sum(0)
                        acc[c]["xs"] += float(xp.sum())
                        acc[c]["xss"] += float((xp ** 2).sum())
                        acc[c]["n"] += int(m.sum())
            for k, (idx, row) in enumerate(sub.iterrows()):
                a = acc[row.cls]
                n = a["n"]
                vf = float(a["ss"][k] / n - (a["s"][k] / n) ** 2)
                vx = a["xss"] / n - (a["xs"] / n) ** 2
                fams.loc[idx, "pattern_var_share"] = vf / vx
        for k, row in fams.iterrows():
            lat = [int(x) for x in row.latents.split()]
            sae = saes[row.site]
            if row.site == "L4":
                lg, size, _ = h.run_l4(sae_delta(sae, lat))
            else:
                lg = h.run_full("L3", edit_intervention(sae, lat, "zero"))
                size = h.size_l3(sae_delta(sae, lat))
            runs.append({"step": "f3", "site": row.site, "seed": row.seed, "cls": row.cls,
                         "t": row.t, "role": row.role, "family_seed": row.family_seed,
                         "n_latents": int(row["n_latents"]), "span_share": row.span_share,
                         "pattern_var_share": row.pattern_var_share, **h.outcomes(lg, size)})
            if (k + 1) % 50 == 0:
                log(f"  {k + 1}/{len(fams)} families")
                flush()
        fams.to_csv(out / "f3_families.csv.gz", index=False, float_format="%.5g")
    flush()
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
