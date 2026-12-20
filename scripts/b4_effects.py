"""B4 steps 2-8 on half B: real switch-offs of SAE latents, chosen on half A by attribution
(``scripts/b4_attribution.py``). Plan approved Dec 2, 2026. Discovery only.

Steps (configs/bottomup/b4.yaml, section ``effects``):
  scan      every alive latent at L3 and L4 switched off in turn (SAE error kept): the real
            Δscore for the spot check, the firing-rate pools and the "7 of 10" test (tables in
            scripts/b4_report.py); per-class firing rates on these jets
  curves    per site and class, the top 1, 2, 5, 10, 20 latents by half-A attribution switched
            off together, against 100 random sets matched member by member on firing rate
  faithful  mean ablation (Marks et al.): every latent at the site set to its half-A mean
            ("none"), only the top n kept, or the top n mean-ablated
  group     the #565 group: (a) each jet's Δscore from switching the group off (and its first-
            order prediction from attribution), regressed on the score and on the 18
            observables; (b) the span removal split into parts (group uncentered = the switch-
            off, group centered, other latents, SAE error, all non-group parts)
  regress   top latents (and the group) per-jet activation (jet mean, jet max) regressed on the
            18 observables; leftover correlations
  sweep     decoder-similarity groups (signed cosine ≥ t) around the top latents and the group
            members, against random groups of the same size matched on firing rate
--model random: the random-weight ParT with its own SAEs (scan only, used with the random
model's attribution ranking).

Usage: python scripts/b4_effects.py --config configs/bottomup/b4.yaml --attr <b4_attr run dir>
           [--model trained|random] [--steps ...] [--n-per-class N] [--run-id ID]
           [--n-jets N --max-controls N --scan-limit N]   (smoke)
Outputs: results/bottomup/<part_run>/discovery/b4_effects/<run-id>/.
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
from scipy.stats import spearmanr  # noqa: E402

from jetsae import paths  # noqa: E402
from jetsae.ablation import edit_intervention  # noqa: E402
from jetsae.active_subspace import head_gradients  # noqa: E402
from jetsae.analysis_data import sae_run_dir  # noqa: E402
from jetsae.attribution import sae_mean_delta, span_part_delta  # noqa: E402
from jetsae.bottomup import (  # noqa: E402
    explain_by_observables,
    flexible_r2,
    load_half,
    matched_groups_sequential,
    split_rows,
)
from jetsae.forward import load_part, set_fp32_precision  # noqa: E402
from jetsae.groups import orth_basis  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.rq3 import affine_delta, sae_delta  # noqa: E402
from jetsae.rq3_freeze3 import CLS, Harness  # noqa: E402
from jetsae.rq3_inputs import load_patterns  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402
from jetsae.train import Tensors  # noqa: E402

STEPS = ["scan", "curves", "faithful", "group", "regress", "sweep"]
STEP_SEED = {s: 300 + i for i, s in enumerate(STEPS)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--attr", required=True, help="b4_attribution run directory")
    ap.add_argument("--model", default="trained", choices=["trained", "random"])
    ap.add_argument("--steps", nargs="*", default=None, choices=STEPS)
    ap.add_argument("--n-per-class", type=int, default=None, help="random half-B subsample")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None, help="CPU smoke: first N discovery jets")
    ap.add_argument("--max-controls", type=int, default=None)
    ap.add_argument("--scan-limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ec = cfg["effects"]
    steps = args.steps or (["scan"] if args.model == "random" else
                           ["scan", "curves", "faithful", "group", "regress"])
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "b4_effects" / run_id
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32 = set_fp32_precision()
    cap = (lambda n: min(n, args.max_controls)) if args.max_controls else (lambda n: n)
    t0, timing = time.time(), []

    attr_dir = Path(args.attr)
    tag = "part_seed0" if args.model == "trained" else "part_random_s0"
    tops = pd.read_csv(attr_dir / "top_latents.csv").query("model == @tag")
    lat_attr = pd.read_csv(attr_dir / "attr_latents.csv.gz").query("model == @tag and half == 'A'")
    mean_z = dict(np.load(attr_dir / "mean_z_halfA.npz"))

    def top_list(site, cname, n, ranking="mean_abs_attr"):
        t = tops[(tops.key == site) & (tops["class"] == cname) & (tops.ranking == ranking)]
        return t.sort_values("rank").latent.astype(int).tolist()[:n]

    B = load_half("B", cfg["props"], n_per_class=args.n_per_class, n_jets=args.n_jets)
    if args.model == "trained":
        model, part_info = load_part(cfg["part_run"], device=device)
        root = None
    else:
        model, part_info = load_part(cfg["random_part_run"], which=cfg["random_part_which"],
                                      device=device)
        root = paths.data_root() / cfg["random_codes_subdir"]
    for p in model.parameters():
        p.requires_grad_(False)
    saes = {s: load_sae(sae_run_dir(s, root) / "sae.pt", device=device)[0].eval()
            for s in ec["sites"]}
    if args.model == "trained":
        mu_pooled = {s: load_patterns(s, config=cfg["inputs"])["pooled__mean"] for s in ec["sites"]}
    else:   # the random model's own pooled half-A particle means (from the attribution run)
        mu_pooled = {s: np.zeros(128) for s in ec["sites"]}
    data = Tensors.from_arrays(B.jets, device)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    write_run_info(out, args.config, label=f"B4 effects ({args.model}, discovery half B)",
                   split="discovery", part=part_info, device=str(device), gpu=gpu, forward=fp32,
                   half_b=B.info, steps=steps, attr_run=str(attr_dir),
                   max_controls=args.max_controls, scan_limit=args.scan_limit,
                   smoke_n_jets=args.n_jets)
    h = Harness(cfg, model, data, B.obs, {}, mu_pooled, saes, device,
                np.random.default_rng([seed, 0]), cache_l3="L3" in ec["sites"])
    log(f"B4 effects ({args.model}) on {gpu}: half B {h.n:,} jets; head vs forward "
        f"{h.max_head_diff:.1e}; baseline " + ", ".join(
            f"{k} {v:.3f}" for k, v in h.base_out.items() if k.startswith("rho")))
    pd.DataFrame([{"site": s, "class": c, "latent": j, "rate": float(r[j])}
                  for s, rr in h.rate.items() for c, r in rr.items()
                  for j in range(len(r))]).to_csv(out / "rates.csv", index=False,
                                                   float_format="%.6g")
    runs: list[dict] = []

    def add(step, rid, role, lg, size, **extra):
        runs.append({"step": step, "id": rid, "role": role, **extra, **h.outcomes(lg, size)})

    def flush():
        pd.DataFrame(runs).to_csv(out / "runs.csv.gz", index=False, float_format="%.6g")

    def switch_off(site, latents):
        sae = saes[site]
        if site == "L4":
            lg, size, _ = h.run_l4(sae_delta(sae, latents))
            return lg, size
        lg = h.run_full(site, edit_intervention(sae, list(latents), "zero"))
        return lg, h.size_l3(sae_delta(sae, latents))

    def mean_ablate(site, latents):
        sae = saes[site]
        mz = mean_z[f"{tag}__{site}"]
        if site == "L4":
            lg, size, _ = h.run_l4(sae_mean_delta(sae, latents, mz))
            return lg, size
        lg = h.run_full(site, edit_intervention(sae, list(latents), "mean", means=mz))
        return lg, h.size_l3(sae_mean_delta(sae, latents, mz))

    for step in [s for s in STEPS if s in steps]:
        ta = time.time()
        rng = np.random.default_rng([seed, STEP_SEED[step]])
        log(f"step {step}")
        if step == "scan":
            for site in ec["sites"]:
                alive = np.flatnonzero((h.rate[site]["top"] > 0) | (h.rate[site]["qcd"] > 0))
                if args.scan_limit:
                    keep = set(alive[:args.scan_limit].tolist())
                    keep |= {j for c in CLS for j in top_list(site, c, 20)}
                    alive = np.array(sorted(keep & set(alive.tolist())))
                scan = []
                for i, j in enumerate(alive):
                    lg, size = switch_off(site, [int(j)])
                    scan.append({"site": site, "latent": int(j),
                                 "rate_top": float(h.rate[site]["top"][j]),
                                 "rate_qcd": float(h.rate[site]["qcd"][j]),
                                 **h.outcomes(lg, size)})
                    if (i + 1) % 100 == 0:
                        log(f"  {site}: {i + 1}/{len(alive)}")
                pd.DataFrame(scan).to_csv(out / f"scan_{site}.csv", index=False,
                                          float_format="%.6g")
                log(f"  scanned {len(alive)} {site} latents")
        elif step == "curves":
            sizes = ec["curve_sizes"]
            for site in ec["sites"]:
                for cname in CLS:
                    top = top_list(site, cname, max(sizes))
                    ctrl = matched_groups_sequential(h.rate[site][cname], top,
                                                     cap(ec["curve_controls"]), ec["k_nearest"],
                                                     rng)
                    for n in sizes:
                        if n > len(top):
                            continue
                        lg, size = switch_off(site, top[:n])
                        add(step, f"{site}-{cname}-top{n}", "target", lg, size, site=site,
                            cls=cname, n=n, latents=" ".join(map(str, top[:n])))
                        for g in ctrl:
                            lg, size = switch_off(site, list(g[:n]))
                            add(step, f"{site}-{cname}-top{n}", "control", lg, size, site=site,
                                cls=cname, n=n, latents=" ".join(map(str, g[:n])))
                        log(f"  {site} {cname} top {n}: {len(ctrl)} controls")
                        flush()
        elif step == "faithful":
            for site in ec["sites"]:
                L = saes[site].W_dec.shape[1]
                lg, size = mean_ablate(site, list(range(L)))
                add(step, f"{site}-none", "none", lg, size, site=site)
                for cname in CLS:
                    top = top_list(site, cname, max(ec["curve_sizes"]))
                    for n in ec["curve_sizes"]:
                        S = top[:n]
                        rest = sorted(set(range(L)) - set(S))
                        lg, size = mean_ablate(site, rest)
                        add(step, f"{site}-{cname}-keep{n}", "keep_only", lg, size, site=site,
                            cls=cname, n=n)
                        lg, size = mean_ablate(site, S)
                        add(step, f"{site}-{cname}-ablate{n}", "mean_ablated", lg, size,
                            site=site, cls=cname, n=n)
                flush()
        elif step == "group":
            sae = saes["L4"]
            G = [int(x) for x in ec["group"]]
            # (a) per-jet Δscore of the switch-off, and its first-order prediction
            lg, size = switch_off("L4", G)
            add(step, "group-switch-off", "target", lg, size)
            d_real = lg.astype(np.float64) - h.base
            pred = np.zeros(h.n)
            Gi = torch.as_tensor(G, device=device)
            for b in h.batches:
                g, _ = head_gradients(model, b["act"], b["mask"])
                with torch.no_grad():
                    X = b["act"][b["mask"]]
                    contrib = (sae.encode(X)[:, Gi] @ sae.W_dec[:, Gi].T) / sae.scale
                    a = (g[b["mask"]] * contrib).sum(1)
                    pj = torch.zeros(len(b["idx"]), device=device).index_add_(0, b["jet"], a)
                pred[b["idx"].cpu().numpy()] = -pj.cpu().numpy()
            pj_rows = []
            for cname, c in CLS.items():
                m = h.label == c
                dr, sc = d_real[m], h.base[m]
                tr, te = split_rows(np.zeros(m.sum(), int), ec["regression_seed"])
                r2_score, _ = flexible_r2(sc[:, None], dr, tr, te)
                pj_rows.append({
                    "class": cname, "n": int(m.sum()), "mean": dr.mean(), "sd": dr.std(),
                    "sd_over_abs_mean": dr.std() / abs(dr.mean()),
                    "q05": np.percentile(dr, 5), "q50": np.median(dr), "q95": np.percentile(dr, 95),
                    "spearman_with_score": float(spearmanr(dr, sc).statistic),
                    "spearman_with_tau32":
                        float(spearmanr(dr, B.obs.tau32.to_numpy()[m]).statistic),
                    "spearman_with_mass":
                        float(spearmanr(dr, B.obs.mass.to_numpy()[m]).statistic),
                    "r2_on_score_heldout": r2_score,
                    "first_order_spearman": float(spearmanr(dr, pred[m]).statistic),
                    "first_order_mean": pred[m].mean()})
            tab = explain_by_observables({"group_dscore": d_real}, B.obs, h.label,
                                         ec["regression_seed"],
                                         extra={"score": h.base, "jet_pt": B.obs.jet_pt.to_numpy(),
                                                "first_order": pred}, n_top_leftover=6)
            pj = pd.DataFrame(pj_rows).merge(tab.rename(columns={"target": "t"}), on="class")
            pj.to_csv(out / "group_perjet.csv", index=False, float_format="%.5g")
            # (b) the span removal split into parts (Freeze 3 centering: pooled mean μ)
            Bm = orth_basis(sae.W_dec.detach().cpu().numpy().astype(np.float64), G)
            P = torch.as_tensor(Bm @ Bm.T, dtype=torch.float32, device=device)
            mu = torch.as_tensor(mu_pooled["L4"], dtype=torch.float32, device=device)
            parts_fn = span_part_delta(sae, G, "group", P, None).parts
            sums = {k: torch.zeros(128, dtype=torch.float64, device=device)
                    for k in ("group", "others", "error", "nongroup")}
            ntok = 0
            with torch.no_grad():
                for b in h.batches:
                    X = b["act"][b["mask"]].float()
                    for k, v in parts_fn(X).items():
                        sums[k] += v.double().sum(0)
                    ntok += X.shape[0]
            means = {k: (v / ntok).float() for k, v in sums.items()}
            bias = (sae.b_dec / sae.scale).detach()
            const = means["group"] + means["others"] + means["error"] + bias - mu
            edits = {"full_span": affine_delta({None: (Bm @ Bm.T, mu_pooled["L4"])}, device),
                     "group_uncentered": span_part_delta(sae, G, "group", P, None),
                     "group_centered": span_part_delta(sae, G, "group", P, means["group"]),
                     "others_centered": span_part_delta(sae, G, "others", P, means["others"]),
                     "error_centered": span_part_delta(sae, G, "error", P, means["error"]),
                     "nongroup_centered": span_part_delta(sae, G, "nongroup", P,
                                                          means["nongroup"]),
                     "constant_remainder": (lambda X, cls, jet, nj, c=-(const @ P.T):
                                            c.expand_as(X).clone())}
            for name, fn in edits.items():
                lg, size, _ = h.run_l4(fn)
                add(step, name, "part", lg, size, const_norm=float((const @ P.T).norm()))
            flush()
        elif step == "regress":
            targets = {}
            want = {}
            for site in ec["sites"]:
                for cname in CLS:
                    for j in top_list(site, cname, ec["top_n"]):
                        want.setdefault(site, set()).add(j)
            want.setdefault("L4", set()).update(int(x) for x in ec["group"])
            cols = {s: sorted(v) for s, v in want.items()}
            jm = {s: np.zeros((h.n, len(c))) for s, c in cols.items()}
            jx = {s: np.zeros((h.n, len(c))) for s, c in cols.items()}
            with torch.no_grad():
                for b in h.batches:
                    rows = b["idx"].cpu().numpy()
                    nj = len(rows)
                    for s, c in cols.items():
                        X = b["act"][b["mask"]] if s == "L4" else b["act3"]
                        z = saes[s].encode(X)[:, torch.as_tensor(c, device=device)]
                        sm = torch.zeros(nj, len(c), device=device).index_add_(0, b["jet"], z)
                        mx = torch.zeros(nj, len(c), device=device).index_reduce_(
                            0, b["jet"], z, "amax", include_self=True)
                        jm[s][rows] = (sm / b["counts"].float()[:, None]).cpu().numpy()
                        jx[s][rows] = mx.cpu().numpy()
            for s, c in cols.items():
                for i, j in enumerate(c):
                    targets[f"{s}#{j}:mean"] = jm[s][:, i]
                    targets[f"{s}#{j}:max"] = jx[s][:, i]
            gi = [cols["L4"].index(int(x)) for x in ec["group"]]
            targets["L4-group:mean"] = jm["L4"][:, gi].sum(1)
            targets["L4-group:max"] = jx["L4"][:, gi].max(1)
            tab = explain_by_observables(targets, B.obs, h.label, ec["regression_seed"],
                                         extra={"score": h.base,
                                                "jet_pt": B.obs.jet_pt.to_numpy()},
                                         n_top_leftover=4)
            tab.to_csv(out / "regress.csv", index=False, float_format="%.4g")
        elif step == "sweep":
            sc = ec["sweep"]
            for site in sc["sites"]:
                W = saes[site].W_dec.detach().cpu().numpy().astype(np.float64)
                Wn = W / np.linalg.norm(W, axis=0, keepdims=True)
                alive = (h.rate[site]["top"] > 0) | (h.rate[site]["qcd"] > 0)
                la = lat_attr[lat_attr.key == site].pivot(index="latent", columns="class",
                                                          values="mean_abs_attr")
                seeds = la.mean(axis=1).sort_values(ascending=False).index[:sc["top_per_site"]]
                seeds = [int(x) for x in seeds]
                if site == "L4":
                    seeds += [int(x) for x in ec["group"] if int(x) not in seeds]
                done = set()
                for j in seeds:
                    cname = "top" if la.loc[j, "top"] >= la.loc[j, "qcd"] else "qcd"
                    cos = Wn[:, j] @ Wn
                    for t in sc["thresholds"]:
                        grp = sorted({j} | set(np.flatnonzero((cos >= t) & alive).tolist()))
                        n_abs = int(((np.abs(cos) >= t) & alive).sum() + (not alive[j]))
                        key = (site, cname, tuple(grp))
                        rid = f"{site}-{j}-t{t}"
                        if key in done or len(grp) == 1:
                            runs.append({"step": step, "id": rid, "role": "skipped",
                                         "site": site, "seed_latent": j, "cls": cname,
                                         "threshold": t, "group_size": len(grp),
                                         "group_size_abs": n_abs})
                            continue
                        done.add(key)
                        lg, size = switch_off(site, grp)
                        add(step, rid, "target", lg, size, site=site, seed_latent=j, cls=cname,
                            threshold=t, group_size=len(grp), group_size_abs=n_abs,
                            latents=" ".join(map(str, grp)))
                        ctrl = matched_groups_sequential(h.rate[site][cname], grp,
                                                         cap(sc["n_controls"]), ec["k_nearest"],
                                                         rng)
                        for g in ctrl:
                            lg, size = switch_off(site, list(g))
                            add(step, rid, "control", lg, size, site=site, seed_latent=j,
                                cls=cname, threshold=t, group_size=len(grp))
                        log(f"  {rid}: group of {len(grp)} ({cname}); {len(ctrl)} controls")
                        flush()
        flush()
        timing.append({"step": step, "seconds": time.time() - ta})
        pd.DataFrame(timing).to_csv(out / "timing.csv", index=False, float_format="%.1f")
        log(f"step {step} done ({time.time() - ta:.0f} s)")
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
