"""Freeze 2b: test the bottom-up claims B1, B2, B4 on one split (docs/PREREG.md, "Freeze 2b").

One process per part; each part declares its own analysis (jetsae.guard), so ``validation``
opens only after the ``freeze-2b`` tag:
  inputs  discovery only, once before the tag: the new frozen inputs from discovery half A
          (half-A particle covariances that shape the rotated controls, L4 at QCD jets and L3 at
          top jets; the half-A mean latent activations for mean-ablation; the decoder-family
          member lists). Writes edit_stats.npz and families.csv with their SHA-256.
  b1      B1 (CPU): the saved surrogates applied to every tested jet without refitting
  b2      B2-1..3 (direction removals vs size-matched random directions), B2-4, B2-5
  b4      B4-2, B4-3, B4-5, B4-6 and the all-jet secondary rows (B4-1 at L4, B4-3 top 5/20,
          B4-4, B4-7)
  b4sub   on the 20,000-jet subsample: B4-8, B4-9, B4-1 at L3
  combine claims.csv (primary claims with ``holds``, secondary rows without) and run_info.json
          from the parts' values_<part>.json in this run's folder (and --combine-with folders)

The statistics are those of the discovery code, imported from it: scripts/b2_active_subspace.py
(gradient_pass, analyse_matrices), scripts/b4_report.py (seven_of_ten),
scripts/b4_followup_tables.py (f1), scripts/b4_attribution.py (attribute), scripts/b4_rotated.py
(rotated, switch_off_delta), and jetsae.rq3 / rq3_freeze3 / attribution / bottomup / b1.

Tested jets: on ``validation`` all its jets with every observable defined; on ``discovery`` half
B, where the discovery values were measured (``jetsae.bottomup.load_eval_jets``).

Usage: python scripts/freeze2b_claims.py --claims configs/validation/freeze2b.yaml
           --split {discovery,validation} --part {inputs,b1,b2,b4,b4sub,combine}
           [--run-id ID] [--combine-with DIR ...] [--b1-dir DIR]
           [--n-jets N --max-controls N --scan-limit N --edit-stats F --families F]  (smoke)
Outputs: results/validation/<part_run>/<split>/<run-id>/freeze2b/ (inputs: .../freeze2b_inputs/).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from jetsae.freeze2b import (  # noqa: E402
    PART_ANALYSIS,
    cov_shape,
    decide_claim,
    secondary_rows,
    sha256_file,
    stream,
    verify_file,
)
from jetsae.guard import check_analysis, declare_analysis  # noqa: E402
from jetsae.provenance import git_info, load_config, write_run_info  # noqa: E402

PARTS = ["inputs", "b1", "b2", "b4", "b4sub", "combine"]
LINK = {"top": "shrink_tau32_top", "qcd": "shrink_mass_qcd"}
CLS_ID = {"top": 1, "qcd": 0}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def guard_part(part: str, split: str) -> str:
    """Declare the part's analysis and refuse a split it may not read, before any data is
    touched (``validation`` needs ``freeze-2b`` in the checked-out history)."""
    if part == "inputs" and split != "discovery":
        raise ValueError("the frozen inputs are computed from discovery half A only")
    name = PART_ANALYSIS[part]
    declare_analysis(name)
    check_analysis(name, split)
    return name


class Run:
    """Shared state of one part: config, output folder, values, frozen-input hashes, timing."""

    def __init__(self, args, cfg: dict):
        self.args, self.cfg, self.part, self.split = args, cfg, args.part, args.split
        self.seed = int(cfg["seed"])
        self.smoke = args.n_jets is not None
        job = os.environ.get("SLURM_JOB_ID")
        run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
        sub = "freeze2b_inputs" if self.part == "inputs" else "freeze2b"
        self.out = (Path(args.out) if args.out else
                    ROOT / "results/validation" / cfg["part_run"] / self.split / run_id / sub)
        self.out.mkdir(parents=True, exist_ok=True)
        self.values: dict = {}
        self.hashes: dict = {}
        self.timing: dict = {}
        self.t0 = time.time()
        self.info: dict = {"part": self.part, "split": self.split, "smoke_n_jets": args.n_jets,
                           "max_controls": args.max_controls, "scan_limit": args.scan_limit}

    def n(self, key: str) -> int:
        n = int(self.cfg["draws"][key])
        return min(n, self.args.max_controls) if self.args.max_controls else n

    def rng(self, key: str, extra: list[int] | None = None) -> np.random.Generator:
        k = self.cfg["streams"][key]
        return stream(self.seed, [k, *(extra or [])])

    def frozen(self, key: str) -> Path:
        """Path of a frozen input, its SHA-256 checked against the claim file (smoke runs may
        pass --edit-stats / --families instead; recorded as unchecked)."""
        override = {"edit_stats": self.args.edit_stats, "families": self.args.families}.get(key)
        if override:
            if not self.smoke:
                raise ValueError(f"--{key.replace('_', '-')} is for smoke runs (--n-jets) only")
            p = Path(override)
            self.hashes[key] = {"file": str(p), "sha256": sha256_file(p), "checked": False}
            return p
        f = self.cfg["frozen"][key]
        if not f.get("file") or not f.get("sha256"):
            raise RuntimeError(f"frozen input {key!r} has no file or sha256 in the claim file")
        p = ROOT / f["file"]
        self.hashes[key] = {"file": f["file"], "sha256": verify_file(p, f["sha256"]),
                            "checked": True}
        return p

    def step(self, name: str, t: float) -> None:
        self.timing[name] = round(time.time() - t, 1)
        log(f"{name}: {self.timing[name]:.0f} s")
        self.save()

    def save(self) -> None:
        if self.part == "inputs":
            return
        (self.out / f"values_{self.part}.json").write_text(
            json.dumps(self.values, indent=1, default=float) + "\n")
        info = {**self.info, "git": git_info(), "frozen_inputs": self.hashes,
                "timing_seconds": self.timing, "seconds": round(time.time() - self.t0, 1),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename
                if hasattr(os, "uname") else os.environ.get("COMPUTERNAME")}
        (self.out / f"{self.part}_info.json").write_text(json.dumps(info, indent=1,
                                                                    default=str) + "\n")


# ── shared GPU set-up ───────────────────────────────────────────────────────────────────


def gpu_setup(run: Run):
    import torch

    from jetsae.forward import load_part, set_fp32_precision

    torch.manual_seed(run.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run.info["forward"] = set_fp32_precision()
    run.info["gpu"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    model, part_info = load_part(run.cfg["part_run"], device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    run.info["part"] = part_info
    log(f"{run.part} on {run.info['gpu']}, split {run.split}")
    return torch, device, model


def harness(run: Run, model, jets, mu: dict, saes: dict, device, cache_l3: bool = False):
    from jetsae.rq3_freeze3 import Harness
    from jetsae.train import Tensors

    hcfg = {**run.cfg["harness"], "batch_size": run.cfg["batch_size"]}
    h = Harness(hcfg, model, Tensors.from_arrays(jets.jets, device), jets.obs, {}, mu, saes,
                device, run.rng("harness"), cache_l3=cache_l3)
    log(f"harness: {h.n:,} jets; head vs forward {h.max_head_diff:.1e}; links "
        + ", ".join(f"{k} {v:.4f}" for k, v in h.base_out.items() if k.startswith("rho")))
    return h


def eval_jets(run: Run, n_per_class: int | None = None, seed: int = 0, expect: str | None = None):
    from jetsae.bottomup import load_eval_jets

    J = load_eval_jets(run.split, run.cfg["props"], n_per_class=n_per_class,
                       subsample_seed=seed, n_jets=run.args.n_jets)
    if expect and run.split == "discovery" and not run.smoke \
            and J.info["jet_ids_sha256"] != expect:
        raise RuntimeError(f"discovery jets {J.info['jet_ids_sha256']} != expected {expect}")
    log(f"jets: {J.info['n_jets']:,} ({J.info['n_top']:,} top, {J.info['n_qcd']:,} QCD); "
        f"hash {J.info['jet_ids_sha256'][:12]}")
    return J


def patterns(run: Run, site: str) -> dict:
    from jetsae.rq3_inputs import _job_dir, load_patterns

    p = run.frozen(f"patterns_{site}")
    d = _job_dir(site, run.cfg["inputs"]) / "coverage" / "patterns" / f"patterns_{site}.npz"
    if d.resolve() != p.resolve():
        raise RuntimeError(f"{run.cfg['inputs']} names {d}, the claim file {p}")
    return load_patterns(site, config=run.cfg["inputs"])


def vs_controls(target: float, ctrl: np.ndarray, prefix: str) -> dict:
    from jetsae.rq3 import percentile_of
    from jetsae.rq3_freeze3 import p_value

    c = np.asarray(ctrl, np.float64)
    return {f"{prefix}_p": p_value(target, c), f"{prefix}_pct": percentile_of(target, c),
            f"{prefix}_n_atleast": int((c >= target).sum()), f"{prefix}_n": int(len(c)),
            f"{prefix}_ctrl_mean": float(c.mean()) if len(c) else np.nan,
            f"{prefix}_ctrl_q95": float(np.percentile(c, 95)) if len(c) else np.nan,
            f"{prefix}_ctrl_max": float(c.max()) if len(c) else np.nan}


# ── B1 ──────────────────────────────────────────────────────────────────────────────────


def part_b1(run: Run) -> None:
    import joblib
    import sklearn
    from scipy.stats import spearmanr

    from jetsae import paths
    from jetsae.analysis_data import codes_dir, load_code_tables, load_jet_observables
    from jetsae.b1 import ado_pairs, assemble, defined_rows, draw_pairs, join_scores, r2
    from jetsae.bottomup import OBSERVABLES, jet_hash

    t = time.time()
    fb = run.cfg["frozen"]["b1_models"]
    d = Path(run.args.b1_dir) if run.args.b1_dir else paths.data_root() / fb["dir"]
    files = {}
    for k in ("gbm", "mlp", "manifest"):
        files[k] = d / fb[k]["file"]
        run.hashes[f"b1_{k}"] = {"file": str(files[k]), "checked": True,
                                 "sha256": verify_file(files[k], fb[k]["sha256"])}
    man = json.loads(files["manifest"].read_text())
    cols = man["inputs"]["columns_in_order"]
    if cols != OBSERVABLES:
        raise RuntimeError("B1 manifest column order differs from jetsae.bottomup.OBSERVABLES")
    have = {"scikit-learn": sklearn.__version__, "numpy": np.__version__,
            "joblib": joblib.__version__}
    run.info["b1_versions"] = {"saved": man["versions"], "loaded_with": have}
    if have["scikit-learn"] != man["versions"]["scikit-learn"]:
        raise RuntimeError(f"scikit-learn {have['scikit-learn']} != the saved models' "
                           f"{man['versions']['scikit-learn']} (uv.lock)")

    obs = load_jet_observables(run.split)
    _, jets = load_code_tables(run.split, root=codes_dir("freeze-1a", run.cfg["part_run"]))
    if run.smoke:
        ids = np.sort(obs.jet_id.to_numpy())[:run.args.n_jets]
        obs, jets = obs[obs.jet_id.isin(ids)], jets[jets.jet_id.isin(ids)]
    if run.split == "discovery" and not run.smoke:
        data = assemble(obs, jets)
        df = data.df[data.df.half == 1].reset_index(drop=True)
        n_undef = data.info["n_dropped_undefined"]
    else:
        df = join_scores(obs, jets)
        ok = defined_rows(df)
        n_undef = int((~ok).sum())
        df = df[ok].reset_index(drop=True)
    X = df[cols].to_numpy(np.float64)
    s = df["part_logit"].to_numpy(np.float64)
    y = df["label"].to_numpy()
    pred = {k: joblib.load(files[k]).predict(X) for k in ("gbm", "mlp")}
    pairs = draw_pairs(y, run.n("b1_pairs"), run.rng("b1_pairs"))
    v = run.values
    v.update({"b1_n_jets": len(df), "b1_n_top": int((y == 1).sum()),
              "b1_n_qcd": int((y == 0).sum()), "b1_n_dropped_undefined": n_undef,
              "b1_n_pairs": len(pairs[0]), "b1_jet_ids_sha256": jet_hash(df.jet_id.to_numpy())})
    for k, f in pred.items():
        v[f"b1_ado_{k}"] = ado_pairs(f, s, pairs)
        for cname, c in CLS_ID.items():
            m = y == c
            v[f"b1_r2_{cname}_{k}"] = r2(s[m], f[m])
            v[f"b1_spearman_{cname}_{k}"] = float(spearmanr(s[m], f[m]).statistic)
    q = y == 0
    v["b1_rho_absdis_mass_qcd"] = float(spearmanr(np.abs(s[q] - pred["gbm"][q]),
                                                  df["mass"].to_numpy()[q]).statistic)
    run.info["jets"] = {"n_jets": len(df), "jet_ids_sha256": v["b1_jet_ids_sha256"]}
    log("B1: " + ", ".join(f"{k} {v[k]:.4f}" for k in (
        "b1_ado_gbm", "b1_r2_top_gbm", "b1_r2_top_mlp", "b1_r2_qcd_gbm",
        "b1_rho_absdis_mass_qcd")))
    run.step("b1", t)


# ── B2 ──────────────────────────────────────────────────────────────────────────────────


def part_b2(run: Run) -> None:
    from b2_active_subspace import analyse_matrices, gradient_pass

    from jetsae.active_subspace import principal_cosines
    from jetsae.forward import load_part
    from jetsae.rq3 import affine_delta, matched_delta, unit_sphere
    from jetsae.train import Tensors

    torch, device, model = gpu_setup(run)
    D = np.load(run.frozen("b2_directions"))
    mu_p = patterns(run, "L4")["pooled__mean"].astype(np.float64)
    J = eval_jets(run, expect=run.cfg["discovery_half_b_jet_ids_sha256"])
    run.info["jets"] = J.info
    t = time.time()
    h = harness(run, model, J, {"L4": mu_p}, {}, device)
    run.values.update({"rho_tau32_top_base": h.base_out["rho_tau32_top"],
                       "rho_mass_qcd_base": h.base_out["rho_mass_qcd"],
                       "b2_n_jets": h.n, "b2_jet_ids_sha256": J.info["jet_ids_sha256"]})
    run.step("b2_harness", t)

    def unit(v):
        v = np.asarray(v, np.float64)
        return v / np.linalg.norm(v)

    arms = [("b2_1", unit(D["natural__Cp__top"][:, 0]), "shrink_tau32_top", "shrink"),
            ("b2_2", unit(D["natural__Cp__qcd"][:, 1]), "shrink_mass_qcd", "shrink"),
            ("b2_3", unit(D["natural__Cp__top"][:, 1]), "dabs_top", "dabs_top")]
    rows = []
    for key, v, stat, name in arms:
        t = time.time()
        rng = run.rng(key)
        tgt = affine_delta({None: (np.outer(v, v), mu_p)}, device)
        lg, size, _ = h.run_l4(tgt)
        target = h.outcomes(lg, size)
        rows.append({"arm": key, "role": "target", **target})
        ctrl = []
        for i in range(run.n("b2_controls")):
            r = unit_sphere(128, rng)[:, None]
            lg, size, _ = h.run_l4(matched_delta(tgt, affine_delta({None: (r @ r.T, mu_p)},
                                                                   device)))
            o = h.outcomes(lg, size)
            rows.append({"arm": key, "role": "control", **o})
            ctrl.append(o[stat])
            if (i + 1) % 250 == 0:
                log(f"  {key}: {i + 1} controls")
        run.values[f"{key}_{name}"] = target[stat]
        run.values.update(vs_controls(target[stat], np.array(ctrl), key))
        for k in ("shrink_tau32_top", "shrink_mass_qcd", "dabs_top", "dabs_qcd", "d_auc"):
            run.values[f"{key}_target_{k}"] = target[k]
        pd.DataFrame(rows).to_csv(run.out / "controls_b2.csv.gz", index=False,
                                  float_format="%.6g")
        log(f"{key}: {stat} {target[stat]:.4f}, p {run.values[key + '_p']:.4f}, controls' "
            f"q95 {run.values[key + '_ctrl_q95']:.4f}")
        run.step(key, t)
    del h
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # B2-4, B2-5: the primary sensitivity matrix recomputed on 20,000 jets per class
    t = time.time()
    sc = run.cfg["spectrum_subsample"]
    S = eval_jets(run, n_per_class=sc["n_per_class"], seed=sc["seed"])
    run.info["spectrum_jets"] = S.info
    dS = Tensors.from_arrays(S.jets, device)
    mcfg = {"k_rule": {"frac": 0.9, "cap": 8}}
    models = [("trained", model)]
    try:
        rmodel, rinfo = load_part(run.cfg["random_part_run"], which=run.cfg["random_part_which"],
                                  device=device)
        for p in rmodel.parameters():
            p.requires_grad_(False)
        models.append(("random", rmodel))
        run.info["random_part"] = rinfo
    except FileNotFoundError as e:
        if not run.smoke:
            raise
        log(f"random-weight ParT not available ({e}); skipped in the smoke run")
    for tag, m in models:
        acc, _, md = gradient_pass(m, dS, run.cfg["batch_size"], 0, run.seed, device)
        o = run.out / f"b2_spectrum_{tag}"
        o.mkdir(exist_ok=True)
        res = analyse_matrices(acc, mcfg, 20, o, tag)
        for pop in ("top", "qcd"):
            r = res[("natural", "Cp", pop)]
            lam = r["evals"]
            run.values[f"b2_4_share_{pop}_{tag}"] = float(lam[0] / lam.clip(0).sum())
            run.values[f"b2_4_k_{pop}_{tag}"] = int(r["k"])
            if tag == "trained":
                F = D[f"natural__Cp__{pop}"][:, :3].astype(np.float64)
                pc = principal_cosines(r["V"][:, :3], F)
                run.values[f"b2_5_mincos_{pop}"] = float(pc.min())
                run.values[f"b2_5_cosines_{pop}"] = " ".join(f"{x:.4f}" for x in pc)
        log(f"B2-4 {tag}: shares " + ", ".join(
            f"{p} {run.values[f'b2_4_share_{p}_{tag}']:.3f}" for p in ("top", "qcd"))
            + f" (head vs forward {md:.1e})")
        del acc
    run.step("b2_4_5", t)


# ── B4 helpers ──────────────────────────────────────────────────────────────────────────


def b4_inputs(run: Run):
    tops = pd.read_csv(run.frozen("b4_top_latents")).query(
        "model == 'part_seed0' and ranking == 'mean_abs_attr'")

    def top_list(site: str, cname: str, n: int) -> list[int]:
        t = tops[(tops.key == site) & (tops["class"] == cname)]
        return t.sort_values("rank").latent.astype(int).tolist()[:n]

    G = pd.read_csv(run.frozen("fs4_L4"))
    G = G[(G.dictionary == "sae") & (G.site == "L4")]
    fs4 = {int(x) for s in G.latents for x in s.split()}
    grp = [int(x) for x in G[(G.quantity == "tau32") & (G.population == "top")]
           .latents.iloc[0].split()]
    lat = run.cfg["latents"]
    if grp != lat["group"] or len(fs4) != 28:
        raise RuntimeError(f"fs4 file: group {grp}, {len(fs4)} members (expected "
                           f"{lat['group']}, 28)")
    if top_list("L4", "qcd", 2) != lat["b4_3_pair"]:
        raise RuntimeError(f"top-2 QCD L4 latents {top_list('L4', 'qcd', 2)} != "
                           f"{lat['b4_3_pair']}")
    return top_list, fs4, grp


def load_saes(sites, device):
    from jetsae.analysis_data import sae_run_dir
    from jetsae.sae import load_sae

    return {s: load_sae(sae_run_dir(s) / "sae.pt", device=device)[0].eval() for s in sites}


def run_rotated(run: Run, h, site: str, sae, lat, shape, n: int, rng, device, tag: str,
                rows: list) -> tuple[dict, list[dict]]:
    """The switch-off of ``lat`` and n covariance-shaped rotations of it (scripts/b4_rotated.py,
    run_set with kind 'cov'). Returns (target outcomes, control outcomes)."""
    import torch
    from b4_rotated import rotated, switch_off_delta

    from jetsae.rq3 import haar_basis

    d = switch_off_delta(sae, torch.as_tensor(lat, device=device))
    R12, Rm12 = shape
    target, ctrl = None, []
    for i in range(n + 1):
        if i == 0:
            A = None
        else:
            R = haar_basis(128, 128, rng)
            A = torch.as_tensor(R12 @ R @ Rm12, dtype=torch.float32, device=device)
        f = rotated(d, A)
        if site == "L4":
            lg, size, _ = h.run_l4(lambda X, c_, j_, n_, f=f: f(X))
        else:
            def interv(act, mask, f=f):
                o = act.clone()
                o[mask] = act[mask] + f(act[mask].float()).to(act.dtype)
                return o
            lg = h.run_full("L3", interv)
            size = h.size_l3(lambda X, c_, j_, n_, f=f: f(X))
        o = h.outcomes(lg, size)
        rows.append({"id": tag, "site": site, "role": "target" if i == 0 else "cov",
                     "n_latents": len(lat), **o})
        if i == 0:
            target = o
        else:
            ctrl.append(o)
        if i and i % 500 == 0:
            log(f"  {tag}: {i} rotations")
    return target, ctrl


def scan_site(run: Run, h, site: str, sae, needed: set[int]) -> pd.DataFrame:
    """Every alive latent of the site switched off alone (b4_effects step 'scan')."""
    from jetsae.ablation import edit_intervention
    from jetsae.rq3 import sae_delta

    alive = np.flatnonzero((h.rate[site]["top"] > 0) | (h.rate[site]["qcd"] > 0))
    if run.args.scan_limit:
        keep = set(alive[:run.args.scan_limit].tolist()) | needed
        alive = np.array(sorted(keep & set(alive.tolist())))
    rows = []
    for i, j in enumerate(alive):
        if site == "L4":
            lg, size, _ = h.run_l4(sae_delta(sae, [int(j)]))
        else:
            lg = h.run_full(site, edit_intervention(sae, [int(j)], "zero"))
            size = h.size_l3(sae_delta(sae, [int(j)]))
        rows.append({"site": site, "latent": int(j), "rate_top": float(h.rate[site]["top"][j]),
                     "rate_qcd": float(h.rate[site]["qcd"][j]), **h.outcomes(lg, size)})
        if (i + 1) % 200 == 0:
            log(f"  scan {site}: {i + 1}/{len(alive)}")
    scan = pd.DataFrame(rows)
    scan.to_csv(run.out / f"scan_{site}.csv.gz", index=False, float_format="%.6g")
    return scan


def attribution_top100(run: Run, model, h, sae, site: str, scan: pd.DataFrame, device) -> None:
    """B4-1: Spearman of attribution-predicted vs real mean Δscore over the 100 latents with
    the largest real |mean Δscore| (scripts/b4_followup_tables.py f1), per class."""
    from b4_attribution import attribute
    from b4_followup_tables import f1

    acc, _ = attribute(model, h.data, {site: sae}, [site], run.cfg["grad_batch_size"], device)
    lt = acc.latent_table().rename(columns={"site": "key"})
    lt["half"] = "eval"
    lt.to_csv(run.out / f"attr_{site}.csv.gz", index=False, float_format="%.6g")
    tab = f1(lt, {"eval": scan})
    tab.to_csv(run.out / f"b4_1_{site}.csv", index=False, float_format="%.5f")
    for cname in ("top", "qcd"):
        r = tab[(tab["class"] == cname) & (tab.top_n.astype(str) == "100")]
        run.values[f"b4_1_{site}_{cname}"] = float(r.spearman_signed.iloc[0]) if len(r) else np.nan
    run.info[f"attribution_{site}_max_additivity"] = acc.max_additivity[site]


# ── B4, all jets ────────────────────────────────────────────────────────────────────────


def part_b4(run: Run) -> None:
    from b4_report import seven_of_ten
    from scipy.stats import spearmanr

    from jetsae.attribution import sae_mean_delta, span_part_delta
    from jetsae.groups import orth_basis
    from jetsae.rq3 import affine_delta, sae_delta

    torch, device, model = gpu_setup(run)
    top_list, fs4, grp = b4_inputs(run)
    edit = dict(np.load(run.frozen("edit_stats")))
    mu4 = patterns(run, "L4")["pooled__mean"].astype(np.float64)
    sae4 = load_saes(["L4"], device)["L4"]
    J = eval_jets(run, expect=run.cfg["discovery_half_b_jet_ids_sha256"])
    run.info["jets"] = J.info
    t = time.time()
    h = harness(run, model, J, {"L4": mu4}, {"L4": sae4}, device)
    v = run.values
    v.update({"b4_n_jets": h.n, "b4_jet_ids_sha256": J.info["jet_ids_sha256"],
              "b4_rho_tau32_top_base": h.base_out["rho_tau32_top"],
              "b4_rho_mass_qcd_base": h.base_out["rho_mass_qcd"]})
    run.step("b4_harness", t)

    # B4-2: every L4 latent switched off alone; "7 of 10" against frequency-matched sets
    t = time.time()
    need = set(fs4) | {j for c in CLS_ID for j in top_list("L4", c, 20)}
    scan = scan_site(run, h, "L4", sae4, need)
    rates = pd.DataFrame([{"site": "L4", "class": c, "latent": j, "rate": float(r[j])}
                          for c, r in h.rate["L4"].items() for j in range(len(r))])
    rates.to_csv(run.out / "rates_L4.csv.gz", index=False, float_format="%.6g")
    s7 = seven_of_ten(scan, rates, fs4, run.rng("b4_2"), n_sets=run.n("b4_2_sets"),
                      k=run.cfg["draws"]["b4_2_k_nearest"], n_pool=run.cfg["draws"]["b4_2_n_pool"])
    s7.to_csv(run.out / "b4_2_seven_of_ten.csv", index=False, float_format="%.5g")
    for name, key in (("raw mean |Δscore|", "b4_2"), ("per unit of edit size", "b4_2_persize"),
                      ("relative to its firing-rate pool", "b4_2_pool")):
        r = s7[s7.ranking == name].iloc[0]
        v.update({f"{key}_n_fs4": int(r.n_fs4), f"{key}_p": float(r.p),
                  f"{key}_top10": r.top10, f"{key}_null_mean": float(r.null_mean),
                  f"{key}_null_max": float(r.null_max)})
    v["b4_2_n_sets"] = run.n("b4_2_sets")
    log(f"B4-2: top 10 {v['b4_2_top10']}; {v['b4_2_n_fs4']} fs4 members, p {v['b4_2_p']:.5f}")
    run.step("b4_2", t)

    # B4-1 at L4 (secondary): attribution on the same jets vs the scan
    t = time.time()
    attribution_top100(run, model, h, sae4, "L4", scan, device)
    run.step("b4_1_L4", t)

    # B4-3 (pair, 5,000 rotations) and the top 5 / top 20 (1,000 each)
    rows: list[dict] = []
    shape = cov_shape(edit["cov_L4_qcd"])
    for tag, n_lat, nkey, skey in (("b4_3", 2, "b4_3_rotations", "b4_3"),
                                   ("b4_3_top5", 5, "b4_3_secondary_rotations", "b4_3_top5"),
                                   ("b4_3_top20", 20, "b4_3_secondary_rotations", "b4_3_top20")):
        t = time.time()
        lat = top_list("L4", "qcd", n_lat)
        tgt, ctrl = run_rotated(run, h, "L4", sae4, lat, shape, run.n(nkey), run.rng(skey),
                                device, tag, rows)
        c = np.array([o["shrink_mass_qcd"] for o in ctrl])
        v[f"{tag}_shrink"] = tgt["shrink_mass_qcd"]
        v[f"{tag}_latents"] = " ".join(map(str, lat))
        v.update(vs_controls(tgt["shrink_mass_qcd"], c, tag))
        v[f"{tag}_dmean_qcd"] = tgt["dmean_qcd"]
        v[f"{tag}_size_qcd"] = tgt["size_qcd"]
        pd.DataFrame(rows).to_csv(run.out / "controls_b4_rotated.csv.gz", index=False,
                                  float_format="%.6g")
        log(f"{tag}: shrink {tgt['shrink_mass_qcd']:.4f}, p {v[tag + '_p']:.4f} "
            f"({v[tag + '_n_atleast']} of {len(c)} at least as large)")
        run.step(tag, t)

    # B4-4: the top 20 L4 latents (top-jet ranking) switched off together
    t = time.time()
    top20 = top_list("L4", "top", 20)
    lg, size, _ = h.run_l4(sae_delta(sae4, top20))
    o = h.outcomes(lg, size)
    v.update({"b4_4_shrink": o["shrink_tau32_top"], "b4_4_dmean_top": o["dmean_top"],
              "b4_4_latents": " ".join(map(str, top20))})

    # B4-5, B4-6: the #565 group (b4_effects step 'group')
    lg, size, _ = h.run_l4(sae_delta(sae4, grp))
    d_real = lg.astype(np.float64) - h.base
    m = h.label == 1
    v["b4_5_rho"] = float(spearmanr(d_real[m], h.base[m]).statistic)
    v["b4_5_dmean_top"] = float(d_real[m].mean())
    v["b4_5_shrink_tau32_top"] = h.outcomes(lg, size)["shrink_tau32_top"]
    W4 = sae4.W_dec.detach().cpu().numpy().astype(np.float64)
    Bm = orth_basis(W4, grp)
    P = torch.as_tensor(Bm @ Bm.T, dtype=torch.float32, device=device)
    mu = torch.as_tensor(mu4, dtype=torch.float32, device=device)
    parts_fn = span_part_delta(sae4, grp, "group", P, None).parts
    sums = {k: torch.zeros(128, dtype=torch.float64, device=device)
            for k in ("group", "others", "error", "nongroup")}
    ntok = 0
    with torch.no_grad():
        for b in h.batches:
            X = b["act"][b["mask"]].float()
            for k, val in parts_fn(X).items():
                sums[k] += val.double().sum(0)
            ntok += X.shape[0]
    means = {k: (val / ntok).float() for k, val in sums.items()}
    bias = (sae4.b_dec / sae4.scale).detach()
    const = means["group"] + means["others"] + means["error"] + bias - mu
    edits = {"full_span": affine_delta({None: (Bm @ Bm.T, mu4)}, device),
             "group_uncentered": span_part_delta(sae4, grp, "group", P, None),
             "group_centered": span_part_delta(sae4, grp, "group", P, means["group"]),
             "others_centered": span_part_delta(sae4, grp, "others", P, means["others"]),
             "error_centered": span_part_delta(sae4, grp, "error", P, means["error"]),
             "nongroup_centered": span_part_delta(sae4, grp, "nongroup", P, means["nongroup"]),
             "constant_remainder": (lambda X, cls, jet, nj, c=-(const @ P.T):
                                    c.expand_as(X).clone())}
    gp = []
    for name, fn in edits.items():
        lg, size, _ = h.run_l4(fn)
        o = h.outcomes(lg, size)
        gp.append({"part": name, **o})
        v[f"b4_6_{name}"] = o["shrink_tau32_top"]
    v["b4_6_constant_norm"] = float((const @ P.T).norm())
    pd.DataFrame(gp).to_csv(run.out / "b4_6_group_parts.csv", index=False, float_format="%.6g")
    log(f"B4-5 rho {v['b4_5_rho']:.3f}; B4-6 shrinks group {v['b4_6_group_centered']:.4f}, "
        f"non-group {v['b4_6_nongroup_centered']:.4f}, full span {v['b4_6_full_span']:.4f}")

    # B4-7: mean-ablation with the frozen half-A means (b4_effects step 'faithful')
    mz = edit["mean_z_L4"]
    L = W4.shape[1]
    o_none = h.outcomes(*h.run_l4(sae_mean_delta(sae4, list(range(L)), mz))[:2])
    o_keep = h.outcomes(*h.run_l4(sae_mean_delta(sae4, sorted(set(range(L)) - set(top20)),
                                                 mz))[:2])
    o_abl = h.outcomes(*h.run_l4(sae_mean_delta(sae4, top20, mz))[:2])
    nd, m0 = o_none["d_auc"], o_none["dmean_top"]
    v.update({"b4_7_none_d_auc": nd, "b4_7_none_dmean_top": m0,
              "b4_7_faithfulness_auc": (o_keep["d_auc"] - nd) / (0 - nd),
              "b4_7_completeness_auc": (0 - o_abl["d_auc"]) / (0 - nd),
              "b4_7_faithfulness_mean": (o_keep["dmean_top"] - m0) / (0 - m0),
              "b4_7_completeness_mean": (0 - o_abl["dmean_top"]) / (0 - m0)})
    log(f"B4-4 shrink {v['b4_4_shrink']:.4f}; B4-7 completeness "
        f"{v['b4_7_completeness_auc']:.4f}, faithfulness {v['b4_7_faithfulness_auc']:.4f}")
    run.step("b4_4_5_6_7", t)


# ── B4, the 20,000-jet subsample ────────────────────────────────────────────────────────


def part_b4sub(run: Run) -> None:
    torch, device, model = gpu_setup(run)
    b4_inputs(run)
    edit = dict(np.load(run.frozen("edit_stats")))
    fam = pd.read_csv(run.frozen("families"))
    mu = {s: patterns(run, s)["pooled__mean"].astype(np.float64) for s in ("L3", "L4")}
    saes = load_saes(["L3", "L4"], device)
    sc = run.cfg["subsample"]
    J = eval_jets(run, n_per_class=sc["n_per_class"], seed=sc["seed"],
                  expect=sc["discovery_jet_ids_sha256"])
    run.info["jets"] = J.info
    t = time.time()
    h = harness(run, model, J, mu, saes, device, cache_l3=True)
    v = run.values
    v.update({"b4sub_n_jets": h.n, "b4sub_jet_ids_sha256": J.info["jet_ids_sha256"],
              "b4sub_rho_tau32_top_base": h.base_out["rho_tau32_top"],
              "b4sub_rho_mass_qcd_base": h.base_out["rho_mass_qcd"]})
    run.step("b4sub_harness", t)

    rows: list[dict] = []
    shapes = {("L3", "top"): cov_shape(edit["cov_L3_top"]),
              ("L4", "qcd"): cov_shape(edit["cov_L4_qcd"])}
    t_fam = run.cfg["latents"]["family_threshold"]
    for f in run.cfg["latents"]["families"]:
        t = time.time()
        r = fam[(fam.site == f["site"]) & (fam.seed == f["seed"]) & (fam.threshold == t_fam)]
        lat = [int(x) for x in r.latents.iloc[0].split()]
        if len(lat) != f["expect_n"]:
            raise RuntimeError(f"family {f}: {len(lat)} members")
        if f["site"] == "L3":
            tag, n, rng = f"b4_8_{f['seed']}", run.n("b4_8_rotations"), run.rng("b4_8", [f["seed"]])
        else:
            tag, n, rng = "b4_9", run.n("b4_9_rotations"), run.rng("b4_9")
        stat = LINK[f["cls"]]
        tgt, ctrl = run_rotated(run, h, f["site"], saes[f["site"]], lat,
                                shapes[(f["site"], f["cls"])], n, rng, device, tag, rows)
        c = np.array([o[stat] for o in ctrl])
        v[f"{tag}_shrink"] = tgt[stat]
        v[f"{tag}_n_latents"] = len(lat)
        v.update(vs_controls(tgt[stat], c, tag))
        pd.DataFrame(rows).to_csv(run.out / "controls_b4sub_rotated.csv.gz", index=False,
                                  float_format="%.6g")
        log(f"{tag}: {len(lat)} latents, shrink {tgt[stat]:.4f}, p {v[tag + '_p']:.4f} "
            f"({v[tag + '_n_atleast']} of {len(c)})")
        run.step(tag, t)

    # B4-1 at L3 (secondary): every L3 latent switched off alone, attribution on these jets
    t = time.time()
    scan = scan_site(run, h, "L3", saes["L3"], set())
    attribution_top100(run, model, h, saes["L3"], "L3", scan, device)
    run.step("b4_1_L3", t)


# ── frozen inputs (discovery half A) ────────────────────────────────────────────────────


def part_inputs(run: Run) -> None:
    from jetsae.bottomup import decoder_family, load_half
    from jetsae.forward import run_forward
    from jetsae.train import Tensors

    torch, device, model = gpu_setup(run)
    saes = load_saes(["L3", "L4"], device)
    A = load_half("A", run.cfg["props"], n_jets=run.args.n_jets)
    if not run.smoke and A.info["half_a_sha256"] != run.cfg["frozen"]["half_a_sha256"]:
        raise RuntimeError("half A jet hash differs from the frozen one")
    run.info["half_a"] = A.info
    log(f"half A: {A.info['n_jets']:,} jets (hash checked {A.info['half_a_hash_checked']})")
    t = time.time()
    dA = Tensors.from_arrays(A.jets, device)
    mom = {(s, c): [torch.zeros(128, dtype=torch.float64, device=device),
                    torch.zeros(128, 128, dtype=torch.float64, device=device), 0]
           for s in ("L3", "L4") for c in (0, 1)}
    zsum = {s: torch.zeros(1024, dtype=torch.float64, device=device) for s in saes}
    fired = {s: torch.zeros(1024, dtype=torch.float64, device=device) for s in saes}
    ntok = 0
    with torch.no_grad():
        for b in run_forward(model, dA, run.cfg["batch_size"], capture=("L3", "L4")):
            lab = dA.label[b.idx]
            cls = lab[torch.repeat_interleave(torch.arange(len(b.idx), device=device),
                                              b.mask.sum(1))]
            for s in ("L3", "L4"):
                X = b.acts[s][b.mask]
                Xd = X.double()
                for c in (0, 1):
                    Xc = Xd[cls == c]
                    m = mom[(s, c)]
                    m[0] += Xc.sum(0)
                    m[1] += Xc.T @ Xc
                    m[2] += Xc.shape[0]
                z = saes[s].encode(X.float())
                zsum[s] += z.double().sum(0)
                fired[s] += (z > 0).double().sum(0)
            ntok += int(b.mask.sum())
    cov = {}
    for (s, c), (s1, s2, n) in mom.items():
        cov[(s, c)] = (s2 / n - torch.outer(s1 / n, s1 / n)).cpu().numpy()
    mz_recomputed = (zsum["L4"] / ntok).cpu().numpy()
    run.step("half_a_pass", t)

    src = run.cfg["frozen"]["b4_mean_z_source"]
    p = ROOT / src["file"]
    run.hashes["b4_mean_z_source"] = {"file": src["file"], "checked": True,
                                      "sha256": verify_file(p, src["sha256"])}
    mz = np.load(p)[src["key"]]
    diff = float(np.abs(mz - mz_recomputed).max())
    log(f"mean_z_L4: copied from {src['file']}; max |copy - recomputed on half A| {diff:.2e}")
    stats = {"cov_L4_qcd": cov[("L4", 0)], "cov_L3_top": cov[("L3", 1)], "mean_z_L4": mz}
    np.savez(run.out / "edit_stats.npz", **stats)

    sweep = pd.read_csv(ROOT / run.cfg["frozen"]["b4_sweep_runs"]["file"])
    sweep = sweep[(sweep.step == "sweep") & (sweep.role == "target")]
    t_fam = run.cfg["latents"]["family_threshold"]
    frows = []
    for f in run.cfg["latents"]["families"]:
        s = f["site"]
        W = saes[s].W_dec.detach().cpu().numpy().astype(np.float64)
        alive = fired[s].cpu().numpy() > 0
        lat = decoder_family(W, f["seed"], t_fam, alive)
        sw = sweep[(sweep.site == s) & (sweep.seed_latent == f["seed"])
                   & np.isclose(sweep.threshold, t_fam)]
        same = (sorted(int(x) for x in sw.latents.iloc[0].split()) == lat) if len(sw) else None
        frows.append({"site": s, "seed": f["seed"], "threshold": t_fam, "cls": f["cls"],
                      "n_latents": len(lat), "n_alive_half_a": int(alive.sum()),
                      "same_as_discovery_sweep": same, "latents": " ".join(map(str, lat))})
        log(f"family {s} #{f['seed']}: {len(lat)} latents (expected {f['expect_n']}); "
            f"same as the discovery sweep: {same}")
        if not run.smoke and (len(lat) != f["expect_n"] or same is False):
            raise RuntimeError(f"family {s} #{f['seed']} differs from discovery")
    pd.DataFrame(frows).to_csv(run.out / "families.csv", index=False)
    info = {**run.info, "git": git_info(), "frozen_inputs": run.hashes,
            "mean_z_max_abs_diff_recomputed": diff, "timing_seconds": run.timing,
            "outputs": {f: sha256_file(run.out / f) for f in ("edit_stats.npz", "families.csv")},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    (run.out / "inputs_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    for f, h in info["outputs"].items():
        log(f"{run.out / f}: sha256 {h}")


# ── combine ─────────────────────────────────────────────────────────────────────────────


def combine(args, cfg: dict) -> None:
    run = Run(args, cfg)
    dirs = [run.out, *[Path(d) for d in args.combine_with]]
    values, infos = {}, {}
    for d in dirs:
        for f in sorted(d.glob("values_*.json")):
            part = f.stem.removeprefix("values_")
            values.update(json.loads(f.read_text()))
            infos[part] = {"dir": str(d), **json.loads((d / f"{part}_info.json").read_text())}
    missing = sorted({c["part"] for c in cfg["claims"]} - set(infos))
    if missing:
        log(f"WARNING: no values for parts {missing}; their claims are left undecided")
    rows = [r for c in cfg["claims"] for r in decide_claim(c, values)]
    rows += [r for s in cfg["secondary"] for r in secondary_rows(s, values)]
    cols = ["id", "kind", "check", "statistic", "value", "op", "bar", "bar_from", "passes",
            "holds", "discovery", "description"]
    tab = pd.DataFrame(rows)[cols]
    tab.to_csv(run.out / "claims.csv", index=False, float_format="%.6g")
    hashes = {p: i.get("jets", {}).get("jet_ids_sha256") for p, i in infos.items()}
    full = {hashes.get(p) for p in ("b1", "b2", "b4") if hashes.get(p)}
    frozen = {}
    for i in infos.values():
        frozen.update(i.get("frozen_inputs", {}))
    write_run_info(run.out, args.claims, label="Freeze 2b claims", split=args.split,
                   claim_file_sha256=sha256_file(args.claims), parts=infos,
                   frozen_inputs=frozen, jets_same_across_b1_b2_b4=len(full) <= 1,
                   jet_hashes=hashes, missing_parts=missing)
    if len(full) > 1:
        log(f"WARNING: B1, B2 and B4 tested different jets: {hashes}")
    for r in tab[tab.check == "claim"].itertuples():
        verdict = {True: "holds", False: "fails", None: "MISSING"}[r.holds]
        log(f"{r.id}: {verdict} ({r.statistic})")
    log(f"claims.csv -> {run.out}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--claims", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--part", required=True, choices=PARTS)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=None, help="output folder (default: under results/)")
    ap.add_argument("--combine-with", nargs="*", default=[],
                    help="combine: other folders holding values_<part>.json of this run")
    ap.add_argument("--b1-dir", default=None, help="B1 models folder (default $JETSAE_DATA/...)")
    ap.add_argument("--n-jets", type=int, default=None, help="smoke: first N jets of the split")
    ap.add_argument("--max-controls", type=int, default=None, help="smoke: cap every draw count")
    ap.add_argument("--scan-limit", type=int, default=None, help="smoke: latents per scan")
    ap.add_argument("--edit-stats", default=None, help="smoke: unchecked edit_stats.npz")
    ap.add_argument("--families", default=None, help="smoke: unchecked families.csv")
    args = ap.parse_args(argv)
    cfg = load_config(args.claims)
    if args.part == "combine":
        combine(args, cfg)
        return 0
    guard_part(args.part, args.split)
    if not args.n_jets and (args.max_controls or args.scan_limit):
        raise ValueError("--max-controls and --scan-limit are for smoke runs (--n-jets) only")
    run = Run(args, cfg)
    run.info["claim_file_sha256"] = sha256_file(args.claims)
    {"inputs": part_inputs, "b1": part_b1, "b2": part_b2, "b4": part_b4,
     "b4sub": part_b4sub}[args.part](run)
    run.save()
    log(f"{args.part} done in {(time.time() - run.t0) / 60:.1f} min -> {run.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
