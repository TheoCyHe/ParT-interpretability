"""Freeze 3 runner (RQ3): causal edits at L4 (and L3 for single latents) with the fixed controls
(DECISIONS.md, Nov 30 item 6; Dec 1 "Freeze 3 controls"). The frozen run is on `causal_a`
after the `freeze-3` tag; before it, the same config runs on `discovery` as a check
(`--split discovery`; everything it produces is labelled "discovery check").

Arms (config sections of configs/rq3/freeze3.yaml; `--arms` selects):
  scan        switch off every alive latent at each scan site (L3, L4) in turn: each
              latent's rank among all latents of its site (secondary arms)
  directions  particle-level LEACE at L4: P1 (τ₃₂, label-free eraser), P2 (τ₃₂ beyond mass and
              multiplicity, label-free), P3 (mass, per class), and the per-class τ₃₂ eraser
              (secondary); each against random LEACE-shaped edits matched in size per jet
  ridge       remove the ridge-probe weight direction (declared expected null) and, as a
              contrast, the pattern direction; random directions matched in size per jet
  spans       P4 / P5: project out the τ₃₂ (top) / mass (QCD) fs4 span; controls: random SAE
              spans matched member by member on firing rate in the outcome class AND on share
              of activation spread; the same-rank top-PCA span as a reference
  latents     switch off L3 #60, L3 #64, L4 #565 (SAE error kept); pool: the ~50 latents
              nearest in firing rate within the class, two-sided
  group       switch off the #565 group's members; random groups of 4 matched member by member
              on firing rate within top jets

Usage: python scripts/rq3_freeze3.py --config configs/rq3/freeze3.yaml [--split discovery]
           [--n-per-class N] [--arms ...] [--run-id ID] [--max-controls N] [--scan-limit N]

Outputs in results/rq3/<part_run>/<split>/<run-id>/: runs.csv.gz (one row per edit), checks.csv
(probe R² after edits), pools.csv (control pools and their matching), scan_<site>.csv,
timing.csv, run_info.json. Decisions: scripts/rq3_freeze3_report.py.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jetsae.ablation import edit_intervention
from jetsae.analysis_data import load_analysis_jets, load_jet_observables, sae_run_dir
from jetsae.forward import load_part, set_fp32_precision
from jetsae.groups import orth_basis
from jetsae.provenance import load_config, write_run_info
from jetsae.rq3 import (
    affine_delta,
    matched_delta,
    residual_cross,
    sae_delta,
    unit_sphere,
    whitened_random_eraser,
)
from jetsae.rq3_freeze3 import (
    CLS,
    Harness,
    nearest_in_share,
    rate_matched_groups,
    span_share,
    two_sided_pool,
)
from jetsae.rq3_inputs import fs4_groups, leace_matrix, load_patterns, pattern_direction
from jetsae.sae import load_sae
from jetsae.train import Tensors

ARM_SEED = {"scan": 201, "directions": 202, "ridge": 203, "spans": 204, "latents": 205,
            "group": 206}
ARMS = list(ARM_SEED)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen_inputs(cfg: dict) -> tuple[dict, dict]:
    """The Freeze 3 inputs file (ridge directions, τ₃₂-residual standardization), checked by
    hash; and the file hashes of every frozen input."""
    fi = cfg["frozen_inputs"]
    path = Path(fi["file"])
    got = sha256(path)
    if got != fi["sha256"]:
        raise ValueError(f"{path}: sha256 {got} != config {fi['sha256']}")
    z = np.load(path)
    hashes = {str(path): got}
    for site in ("L3", "L4"):
        d = Path(load_config(cfg["inputs"])["jobs"][site])
        for f in (d / "coverage" / "patterns" / f"patterns_{site}.npz",
                  d / "structure" / "fs4_groups.csv"):
            hashes[str(f)] = sha256(f)
    return {k: z[k] for k in z.files}, hashes


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default=None, help="override the config's split (discovery check)")
    ap.add_argument("--n-per-class", type=int, default=None,
                    help="random jets per class (default: all jets of the split)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--arms", nargs="*", default=None, choices=ARMS)
    ap.add_argument("--max-controls", type=int, default=None, help="cap every control count")
    ap.add_argument("--scan-limit", type=int, default=None, help="scan only the first N latents")
    args = ap.parse_args()
    cfg = load_config(args.config)
    split = args.split or cfg["split"]
    if split not in ("discovery", cfg["split"]):
        raise ValueError(f"split {split!r}: the runner runs on discovery (check) or "
                         f"{cfg['split']!r} (the frozen run)")
    label = cfg["label"] if split == cfg["split"] else "discovery check"
    arms = args.arms or cfg["arms"]
    npc = args.n_per_class or cfg.get("n_per_class")
    cap = (lambda n: min(n, args.max_controls)) if args.max_controls else (lambda n: n)
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/rq3") / cfg["part_run"] / split / run_id
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32 = set_fp32_precision()
    t0 = time.time()
    timing = []

    frozen, hashes = load_frozen_inputs(cfg)
    arrays = load_patterns("L4", config=cfg["inputs"])
    mu_pooled = {"L4": arrays["pooled__mean"]}
    model, part_info = load_part(cfg["part_run"], device=device)

    # jets: all of the split, or n per class drawn exactly as the RQ3 pilot drew its jets
    jets = load_analysis_jets(split)
    props = sorted({*cfg["checks"]["props"], *(p for p, _ in cfg["correlations"])})
    all_obs = load_jet_observables(split).set_index("jet_id")
    if npc:
        rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(jets.label == c), npc,
                                                  replace=False) for c in (0, 1)]))
        keep = np.zeros(len(jets.label), bool)
        keep[rows] = True
    else:
        keep = np.ones(len(jets.label), bool)
    defined = all_obs.loc[jets.jet_id, props].notna().all(axis=1).to_numpy()
    n_undefined = int((keep & ~defined).sum())
    keep &= defined
    sub = jets.subset(keep)
    del jets
    obs = all_obs.loc[sub.jet_id].reset_index()
    if not np.array_equal(obs["label"].to_numpy(), sub.label):
        raise RuntimeError("observables and jets disagree on labels")
    jet_hash = hashlib.sha256(np.ascontiguousarray(sub.jet_id).tobytes()).hexdigest()
    data = Tensors.from_arrays(sub, device)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    write_run_info(out, args.config, label=label, split=split, part=part_info,
                   device=str(device), gpu=gpu, forward=fp32, n_jets=int(keep.sum()),
                   n_per_class=npc, n_dropped_undefined=n_undefined, jet_ids_sha256=jet_hash,
                   arms=arms, max_controls=args.max_controls, scan_limit=args.scan_limit,
                   frozen_inputs=hashes)
    log(f"{label} on {split}: {int(keep.sum()):,} jets ({n_undefined} dropped: undefined "
        f"observable) on {gpu}; arms {arms}")

    saes = {}
    for site in ("L3", "L4"):
        saes[site], _ = load_sae(sae_run_dir(site) / "sae.pt", device=device)
        saes[site].eval()
    need_l3 = any(a in arms for a in ("scan", "latents")) and (
        "L3" in cfg["scan"]["sites"] or any(t["site"] == "L3" for t in cfg["latents"]["targets"]))
    if need_l3:
        mu_pooled["L3"] = load_patterns("L3", config=cfg["inputs"])["pooled__mean"]
    resid = {}
    for r in cfg["residuals"]:
        key = f"{r['prop']}|" + ",".join(r["given"])
        resid[key] = {cname: ([r["prop"], *r["given"]],
                              frozen[f"resid__{cname}__beta"], frozen[f"resid__{cname}__mean"],
                              frozen[f"resid__{cname}__sd"]) for cname in CLS}
    h = Harness(cfg, model, data, obs, resid, mu_pooled, saes, device,
                np.random.default_rng([seed, 0]), cache_l3=need_l3)
    log(f"harness ready: head(L4) vs forward max |diff| {h.max_head_diff:.2e}; baseline "
        + ", ".join(f"{k} {v:.3f}" for k, v in h.base_out.items() if k.startswith("rho")))
    pd.DataFrame([{"site": s, "class": c, "latent": j, "rate": float(r[j])}
                  for s, rr in h.rate.items() for c, r in rr.items()
                  for j in range(len(r))]).to_csv(out / "rates.csv", index=False,
                                                   float_format="%.6g")

    runs, checks, pools = [], [], []

    def add(arm, arm_id, role, logits, size, family="", desc="", **extra):
        runs.append({"arm": arm, "id": arm_id, "role": role, "family": family, "desc": desc,
                     **extra, **h.outcomes(logits, size)})

    def add_checks(arm, arm_id, role, rows):
        checks.extend({"arm": arm, "id": arm_id, "role": role, **r} for r in rows)

    def flush():
        pd.DataFrame(runs).to_csv(out / "runs.csv.gz", index=False, float_format="%.6g")
        if checks:
            pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, float_format="%.5g")
        if pools:
            pd.DataFrame(pools).to_csv(out / "pools.csv", index=False, float_format="%.5g")

    add("baseline", "baseline", "baseline", h.base, {0: 0.0, 1: 0.0})
    _, _, f0 = h.run_l4(None, collect=True)
    add_checks("baseline", "baseline", "baseline", h.checks(f0, ["*"], extra=list(resid)))
    flush()
    timing.append({"step": "setup + baseline", "seconds": time.time() - t0})

    S = {k: arrays[f"{k}__cov"].astype(np.float64) for k in ("top", "qcd", "pooled")}
    MU = {k: arrays[f"{k}__mean"].astype(np.float64) for k in ("top", "qcd", "pooled")}
    W4 = saes["L4"].W_dec.detach().cpu().numpy().astype(np.float64)
    single_cache: dict[tuple[str, int], dict] = {}

    def switch_off(site, latents):
        """(logits, size) of switching off latents at a site (SAE error kept)."""
        sae = saes[site]
        if site == "L4":
            lg, size, _ = h.run_l4(sae_delta(sae, latents))
            return lg, size
        lg = h.run_full(site, edit_intervention(sae, list(latents), "zero"))
        return lg, h.size_l3(sae_delta(sae, latents))

    def stats_for(kind, make_P):
        if kind == "per_class":
            return {1: (make_P("top"), MU["top"]), 0: (make_P("qcd"), MU["qcd"])}
        return {None: (make_P(kind), MU[kind])}

    for arm in [a for a in ARMS if a in arms]:      # fixed order: scan first (cache)
        ta = time.time()
        arng = np.random.default_rng([seed, ARM_SEED[arm]])
        log(f"arm {arm}")
        if arm == "scan":
            for site in cfg["scan"]["sites"]:
                alive = np.flatnonzero((h.rate[site]["top"] > 0) | (h.rate[site]["qcd"] > 0))
                if args.scan_limit:
                    alive = alive[:args.scan_limit]
                scan = []
                for i, j in enumerate(alive):
                    lg, size = switch_off(site, [int(j)])
                    o = h.outcomes(lg, size)
                    single_cache[(site, int(j))] = (lg, size)
                    scan.append({"site": site, "latent": int(j),
                                 "rate_top": float(h.rate[site]["top"][j]),
                                 "rate_qcd": float(h.rate[site]["qcd"][j]), **o})
                    if (i + 1) % 100 == 0:
                        log(f"  {site}: {i + 1}/{len(alive)} latents")
                pd.DataFrame(scan).to_csv(out / f"scan_{site}.csv", index=False,
                                          float_format="%.6g")
                log(f"  scanned {len(alive)} {site} latents")
        elif arm == "directions":
            dc = cfg["directions"]
            for a in dc["arms"]:
                prop, kind = a["prop"], a["stats"]
                if a.get("given"):
                    key = f"{prop}|" + ",".join(a["given"])
                    def cross_of(pop, prop=prop, given=a["given"]):
                        corr = frozen[f"resid__{pop}__corr"]
                        return residual_cross(arrays, pop, prop, given, corr)
                    erased = [key, prop]
                else:
                    def cross_of(pop, prop=prop):
                        return arrays[f"{pop}__{prop}__z__particle_cross"]
                    erased = [prop]
                tgt = affine_delta(
                    stats_for(kind, lambda pop, f=cross_of: leace_matrix(S[pop], f(pop))), device)
                lg, size, feats = h.run_l4(tgt, collect=True)
                add(arm, a["id"], "target", lg, size, desc=f"{prop} {kind}")
                add_checks(arm, a["id"], "target", h.checks(feats, erased, list(resid)))
                n_ctrl = cap(dc["n_controls"])
                for i in range(n_ctrl):
                    hh = unit_sphere(128, arng)
                    rnd = affine_delta(stats_for(kind, lambda pop, hh=hh:
                                                 whitened_random_eraser(S[pop], hh)), device)
                    collect = i < dc["n_control_checks"]
                    lg, size, feats = h.run_l4(matched_delta(tgt, rnd), collect=collect)
                    add(arm, a["id"], "control", lg, size, family="random_leace_size_matched",
                        desc=f"control{i + 1}")
                    if collect:
                        add_checks(arm, a["id"], f"control{i + 1}",
                                   h.checks(feats, erased, list(resid)))
                t = [r for r in runs if r["id"] == a["id"] and r["role"] == "target"][0]
                log(f"  {a['id']}: shrink τ32(top) {t['shrink_tau32_top']:+.3f} "
                    f"mass(qcd) {t['shrink_mass_qcd']:+.3f}; {n_ctrl} controls")
                flush()
        elif arm == "ridge":
            rc = cfg["ridge"]
            mu_p = MU["pooled"]
            for a in rc["targets"]:
                prop, cname = a["prop"], a["class"]
                dirs = [(a["id"], frozen[f"ridge__{prop}__{cname}"])]
                if rc.get("pattern_contrast"):
                    dirs.append((a["id"] + "-pattern", pattern_direction(arrays, cname, prop)))
                for arm_id, u in dirs:
                    u = np.asarray(u, np.float64) / np.linalg.norm(u)
                    share = float(u @ S[cname] @ u / np.trace(S[cname]))
                    tgt = affine_delta({None: (np.outer(u, u), mu_p)}, device)
                    lg, size, feats = h.run_l4(tgt, collect=True)
                    add(arm, arm_id, "target", lg, size, desc=f"{prop} {cname}", var_share=share)
                    add_checks(arm, arm_id, "target", h.checks(feats, [prop]))
                    for i in range(cap(rc["n_controls"])):
                        r_ = unit_sphere(128, arng)
                        rnd = affine_delta({None: (np.outer(r_, r_), mu_p)}, device)
                        lg, size, _ = h.run_l4(matched_delta(tgt, rnd))
                        add(arm, arm_id, "control", lg, size, family="random_dir_size_matched",
                            desc=f"control{i + 1}")
                    log(f"  {arm_id}: share of spread {share:.5f}")
                    flush()
        elif arm == "spans":
            sc = cfg["spans"]
            G = fs4_groups("L4", config=cfg["inputs"]).query("dictionary == 'sae'")
            mu_p = MU["pooled"]

            def span_run(arm_id, role, B, family="", desc="", check_props=None, share=None,
                         mu_p=mu_p):
                tgt = affine_delta({None: (B @ B.T, mu_p)}, device)
                lg, size, feats = h.run_l4(tgt, collect=check_props is not None)
                add("spans", arm_id, role, lg, size, family=family, desc=desc, rank=B.shape[1],
                    var_share=share)
                if check_props is not None:
                    add_checks("spans", arm_id, role, h.checks(feats, check_props))

            for a in sc["arms"]:
                prop, cname = a["prop"], a["class"]
                row = G[(G.quantity == prop) & (G.population == cname)].iloc[0]
                lat = [int(x) for x in row.latents.split()]
                B = orth_basis(W4, lat)
                target_share = span_share(B, S[cname])
                span_run(a["id"], "target", B, desc=" ".join(map(str, lat)), check_props=[prop],
                         share=target_share)
                cand = rate_matched_groups(h.rate["L4"][cname], lat, sc["n_candidates"],
                                           sc["k_nearest"], arng)
                shares = np.array([span_share(orth_basis(W4, list(g)), S[cname]) for g in cand])
                n_ctrl = cap(sc["n_controls"])
                pick = nearest_in_share(shares, target_share, n_ctrl)
                lr = np.abs(np.log(shares[pick] / target_share))
                pools.append({"arm": "spans", "id": a["id"], "class": cname,
                              "target": " ".join(map(str, lat)), "n": len(pick),
                              "target_share": target_share,
                              "share_min": float(shares[pick].min()),
                              "share_max": float(shares[pick].max()),
                              "max_abs_log_share_ratio": float(lr.max()),
                              "candidates": len(cand),
                              "candidate_share_mean": float(shares.mean())})
                for g, s_ in zip(cand[pick], shares[pick], strict=True):
                    span_run(a["id"], "control", orth_basis(W4, list(g)),
                             family="sae_span_rate_share_matched",
                             desc=" ".join(map(str, g)), share=float(s_))
                lam, V = np.linalg.eigh(S[cname])
                Bp = V[:, ::-1][:, :B.shape[1]]
                span_run(a["id"], "reference", Bp, desc=f"pca_top{B.shape[1]}_{cname}",
                         check_props=[prop], share=span_share(Bp, S[cname]))
                log(f"  {a['id']}: latents {lat}, share {target_share:.3f}; controls' share "
                    f"{shares[pick].min():.3f}-{shares[pick].max():.3f}")
                flush()
        elif arm == "latents":
            lc = cfg["latents"]
            for t in lc["targets"]:
                site, j = t["site"], int(t["latent"])
                members = {}
                for cname in t["classes"]:
                    pool, info = two_sided_pool(h.rate[site][cname], j, lc["n_pool"])
                    pools.append({"arm": "latents", "id": t["id"], "class": cname,
                                  "target": j, "n": len(pool),
                                  "target_rate": float(h.rate[site][cname][j]), **info,
                                  "pool": " ".join(map(str, pool))})
                    for c in pool:
                        members.setdefault(int(c), []).append(cname)
                for role, lat in [("target", j)] + [("control", c) for c in sorted(members)]:
                    if (site, lat) in single_cache:
                        lg, size = single_cache[(site, lat)]
                    else:
                        lg, size = switch_off(site, [lat])
                    add(arm, t["id"], role, lg, size,
                        family="" if role == "target" else "pool_" + "+".join(members[lat]),
                        desc=f"{site} latent {lat}", latents=str(lat),
                        rate_top=float(h.rate[site]["top"][lat]),
                        rate_qcd=float(h.rate[site]["qcd"][lat]))
                log(f"  {t['id']}: {len(members)} pool latents")
                flush()
        elif arm == "group":
            gc = cfg["group"]
            g = [int(x) for x in gc["latents"]]
            cname = gc["class"]
            ctrl = rate_matched_groups(h.rate["L4"][cname], g, cap(gc["n_controls"]),
                                       gc["k_nearest"], arng)
            r = h.rate["L4"][cname]
            pools.append({"arm": "group", "id": gc["id"], "class": cname,
                          "target": " ".join(map(str, g)), "n": len(ctrl),
                          "max_abs_log10_ratio": float(np.abs(np.log10(r[ctrl])
                                                              - np.log10(r[g])).max())})
            for i, ls in enumerate([g] + [list(map(int, c)) for c in ctrl]):
                role = "target" if i == 0 else "control"
                lg, size, feats = h.run_l4(sae_delta(saes["L4"], ls), collect=(i == 0))
                add(arm, gc["id"], role, lg, size,
                    family="" if i == 0 else "rate_matched_member_by_member",
                    desc=" ".join(map(str, ls)), latents=" ".join(map(str, ls)))
                if i == 0:
                    add_checks(arm, gc["id"], "target", h.checks(feats, ["tau32"]))
            flush()
        flush()
        timing.append({"step": arm, "seconds": time.time() - ta})
        log(f"arm {arm} done ({time.time() - ta:.0f} s)")
        pd.DataFrame(timing).to_csv(out / "timing.csv", index=False, float_format="%.1f")
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
