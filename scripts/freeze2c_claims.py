"""Freeze 2c: test the bottom-up claims C1, B3-SAE, C3, B3 on one split.

docs/PREREG.md, "Freeze 2c". One process per part; each part declares its own analysis
(jetsae.guard) before reading anything, so ``validation`` opens only after the ``freeze-2c`` tag:
  inputs_c3  (C3; discovery only, once before the tag) C3's frozen fits from discovery half A:
             principal components, the curve (300 k-means nodes, curve seed 0, longest path of
             their minimum spanning tree, its direction), the 40-knot score spline, the off-curve
             mean and its 8 main directions, the label test's scaler, score basis, three
             logistic classifiers and 50 bin edges, C3-3's gradient-boosting model (seed 0).
             Writes c3_fits.joblib and its SHA-256.
  inputs_b3  (B3; discovery only, once before the tag) the 181 discovery EFPs from raw particles,
             compared with B3's original file; B3's frozen fits from discovery half A: the GBM on
             the 18 observables + all 181 EFPs, on the 18 observables + the 5 top-top EFPs, and
             the 7 GBMs predicting log(EFP) from the 18 observables. Writes b3_fits.joblib.
  c1         (C1) C1-1..C1-7: scripts/c1_claims.py's measures and decisions with
             configs/validation/freeze2c_c1.yaml
  b3s        (B3) B3S-1 and its secondary rows: disagreement = ParT's logit - B1's frozen GBM;
             the tested jets split 50/50 per class into a choosing and a scoring half;
             scripts/b3_sae.py's probes (run_site) on the split's codes and activation caches
  c3         (C3) C3-1, C3-2, C3-4 and secondary rows, from the frozen C3 fits
  b3         (B3) the 181 EFPs of the tested jets from raw particles (padding masked), then
             B3-1, B3-4 and secondary rows, from the frozen B3 fits and B1's frozen GBM
  combine    claims.csv (primary claims with ``holds``, secondary rows without) and run_info.json
             from the parts' values_<part>.json in this run's folder (and --combine-with folders)

Statistics come from the discovery code, imported from it: scripts/c1_claims.py (decide,
decide_partial) and scripts/c1_exceptions.py (build_context, run_site); scripts/b3_sae.py
(run_site, with jetsae.sparse_probe and jetsae.atlas); jetsae.clscurve and scripts/c3_class_token.py
(gbm, score_basis, rho); jetsae.b3, jetsae.b1 and scripts/b3_efp.py (step_efp, Evaluator).

Tested jets: on ``validation`` all its jets with every one of the 18 observables defined; on
``discovery`` half B (where the discovery values were measured), except C1, which used all
discovery jets.

Usage: python scripts/freeze2c_claims.py --claims configs/validation/freeze2c.yaml
           --split {discovery,validation} --part {inputs_c3,inputs_b3,c1,b3s,c3,b3,combine}
           [--run-id ID] [--combine-with DIR ...] [--b1-dir DIR]
           [--n-jets N --sites L2 --n-boot N --c3-fits F --b3-fits F --josh-efp F]  (smoke)
Outputs: results/validation/<part_run>/<split>/<run-id>/freeze2c/ (input parts:
.../freeze2c_inputs/, and the fits in $JETSAE_DATA/freeze2c/<run-id>/).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from jetsae.freeze2c import (  # noqa: E402
    INPUT_PARTS,
    PART_ANALYSIS,
    c1_claim_rows,
    check_versions,
    compare_efps,
    decide_claim,
    secondary_rows,
    sha256_file,
    split_choose_score,
    stream,
    verify_file,
)
from jetsae.guard import check_analysis, declare_analysis  # noqa: E402
from jetsae.provenance import git_info, load_config, write_run_info  # noqa: E402

PARTS = [*INPUT_PARTS, "c1", "b3s", "c3", "b3", "combine"]
CLASSES = (("top", 1), ("qcd", 0))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def plain(x):
    """JSON-safe copy of numpy scalars inside dicts and lists."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def guard_part(part: str, split: str) -> str:
    """Declare the part's analysis and refuse a split it may not read, before any data is
    touched (``validation`` needs ``freeze-2c`` in the checked-out history)."""
    if part in INPUT_PARTS and split != "discovery":
        raise ValueError("the frozen fits are computed from discovery half A only")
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
        self.run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
        sub = "freeze2c_inputs" if self.part in INPUT_PARTS else "freeze2c"
        self.out = (Path(args.out) if args.out else
                    ROOT / "results/validation" / cfg["part_run"] / self.split / self.run_id / sub)
        self.out.mkdir(parents=True, exist_ok=True)
        self.values: dict = {}
        self.hashes: dict = {}
        self.timing: dict = {}
        self.t0 = time.time()
        self.info: dict = {"part": self.part, "split": self.split, "smoke_n_jets": args.n_jets,
                           "smoke_sites": args.sites, "smoke_n_boot": args.n_boot}

    def rng(self, key: str) -> np.random.Generator:
        return stream(self.seed, self.cfg["streams"][key])

    def data_file(self, rel: str) -> Path:
        from jetsae import paths

        return paths.data_root() / rel

    def frozen(self, key: str) -> Path:
        """Path of a frozen input, its SHA-256 checked against the claim file. Smoke runs may
        pass --c3-fits / --b3-fits instead (recorded as unchecked)."""
        override = {"c3_fits": self.args.c3_fits, "b3_fits": self.args.b3_fits}.get(key)
        if override:
            if not self.smoke:
                raise ValueError(f"--{key.replace('_', '-')} is for smoke runs (--n-jets) only")
            p = Path(override)
            self.hashes[key] = {"file": str(p), "sha256": sha256_file(p), "checked": False}
            return p
        f = self.cfg["frozen"][key]
        if not f.get("file") or not f.get("sha256"):
            raise RuntimeError(f"frozen input {key!r} has no file or sha256 in the claim file")
        p = (self.data_file(f["file"]) if f.get("under") == "JETSAE_DATA" else ROOT / f["file"])
        self.hashes[key] = {"file": f["file"], "under": f.get("under", "repo"),
                            "sha256": verify_file(p, f["sha256"]), "checked": True}
        return p

    def b1_file(self, key: str) -> Path:
        """One of B1's shared files ($JETSAE_DATA/bottomup/B1/ on Bouchet; --b1-dir on a
        laptop), SHA-256 checked."""
        fb = self.cfg["frozen"]["b1"]
        d = Path(self.args.b1_dir) if self.args.b1_dir else self.data_file(fb["dir"])
        p = d / fb[key]["file"]
        self.hashes[f"b1_{key}"] = {"file": str(p), "checked": True,
                                    "sha256": verify_file(p, fb[key]["sha256"])}
        return p

    def b1_gbm(self):
        """B1's frozen score surrogate (gradient boosting, seed 0, fit on discovery half A),
        after checking its manifest's input columns."""
        import joblib

        from jetsae.bottomup import OBSERVABLES

        man = json.loads(self.b1_file("manifest").read_text())
        if man["inputs"]["columns_in_order"] != OBSERVABLES:
            raise RuntimeError("B1 manifest column order differs from jetsae.bottomup.OBSERVABLES")
        return joblib.load(self.b1_file("gbm"))

    def config(self, key: str) -> dict:
        """A settings file the claim file names (configs/...), its SHA-256 recorded."""
        p = ROOT / self.cfg["settings"][key]
        self.hashes[f"settings_{key}"] = {"file": self.cfg["settings"][key], "checked": False,
                                          "sha256": sha256_file(p)}
        return load_config(p)

    def step(self, name: str, t: float) -> None:
        self.timing[name] = round(time.time() - t, 1)
        log(f"{name}: {self.timing[name]:.0f} s")
        self.save()

    def save(self) -> None:
        (self.out / f"values_{self.part}.json").write_text(
            json.dumps(plain(self.values), indent=1, default=float) + "\n")
        info = {**self.info, "git": git_info(), "frozen_inputs": self.hashes,
                "timing_seconds": self.timing, "seconds": round(time.time() - self.t0, 1),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "cpus": os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count(),
                "host": os.uname().nodename if hasattr(os, "uname")
                else os.environ.get("COMPUTERNAME")}
        (self.out / f"{self.part}_info.json").write_text(
            json.dumps(plain(info), indent=1, default=str) + "\n")


def fit_dir(run: Run) -> Path:
    """Where the input parts write their fits: $JETSAE_DATA/freeze2c/<run-id>/ (smoke runs:
    the output folder). Existing fits are never overwritten."""
    d = run.out if run.smoke else run.data_file(f"freeze2c/{run.run_id}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def dump_new(obj, path: Path) -> str:
    import joblib

    if path.exists():
        raise FileExistsError(f"{path} exists; frozen fits are never overwritten")
    joblib.dump(obj, path)
    return sha256_file(path)


# ── jets ────────────────────────────────────────────────────────────────────────────────


def export_jets(run: Run, root: Path | None = None):
    """The split's export jets table (jet_id, label, logit) and per-jet observables, in the
    export's order (checked to be the same); first N jets in smoke runs."""
    from jetsae.analysis_data import codes_dir, load_code_tables, load_jet_observables

    _, jets = load_code_tables(run.split, root=root or codes_dir("freeze-1a", run.cfg["part_run"]))
    obs = load_jet_observables(run.split)
    if not np.array_equal(jets["jet_id"].to_numpy(), obs["jet_id"].to_numpy()):
        raise RuntimeError("export jets table and observables are not in the same jet order")
    if not np.array_equal(jets["label"].to_numpy(), obs["label"].to_numpy()):
        raise RuntimeError("export jets table and observables disagree on labels")
    return jets.reset_index(drop=True), obs.reset_index(drop=True)


def tested_mask(run: Run, jets: pd.DataFrame, obs: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Tested jets in the export's order: every one of ``cols`` finite; on discovery only
    half B (jetsae.bottomup's half A, its hash checked); the first N jets in smoke runs."""
    from jetsae.bottomup import HALF_A_SHA256, half_a_rows, jet_hash

    ok = np.isfinite(obs[cols].to_numpy(np.float64)).all(1)
    ok &= np.isfinite(jets["logit"].to_numpy(np.float64))
    if run.split == "discovery":
        rows_a = half_a_rows(jets["label"].to_numpy())
        h = jet_hash(jets["jet_id"].to_numpy()[rows_a])
        if h != HALF_A_SHA256:
            raise RuntimeError(f"half A hash {h} != {HALF_A_SHA256}")
        ok[rows_a] = False
    if run.smoke:
        ok &= np.arange(len(ok)) < run.args.n_jets
    return ok


def jet_info(jid: np.ndarray, label: np.ndarray, n_undef: int | None = None) -> dict:
    from jetsae.bottomup import jet_hash

    out = {"n_jets": int(len(jid)), "n_top": int((label == 1).sum()),
           "n_qcd": int((label == 0).sum()), "jet_ids_sha256": jet_hash(jid)}
    if n_undef is not None:
        out["n_dropped_undefined"] = int(n_undef)
    return out


# ── C1 ──────────────────────────────────────────────────────────────────────────────────


def part_c1(run: Run) -> None:
    from c1_claims import decide, decide_partial
    from c1_exceptions import build_context, run_site

    t = time.time()
    spec_path = ROOT / run.cfg["c1"]["claims"]
    run.hashes["c1_claims"] = {"file": run.cfg["c1"]["claims"], "checked": False,
                               "sha256": sha256_file(spec_path)}
    spec = load_config(spec_path)
    run.hashes["settings_c1"] = {"file": spec["c1_config"], "checked": False,
                                 "sha256": sha256_file(ROOT / spec["c1_config"])}
    ccfg = {**load_config(ROOT / spec["c1_config"]), "split": run.split}
    # as scripts/c1_claims.py: one generator from the C1 config's seed (0) draws the token
    # subsets (20,000 jets per class) first, then is passed to every site
    rng = np.random.default_rng(ccfg["seed"])
    ctx = build_context(ccfg, run.args.n_jets, rng)
    sites = list(dict.fromkeys(c["site"] for c in spec["claims"]))
    rows, tables = [], {}
    for site in sites:
        items = [it for it in ccfg["targets"] if it["site"] == site]
        r, jt, col_of, _ = run_site(site, items, ccfg, ctx, rng)
        rows += r
        tables[site] = (jt, col_of)
    metrics = pd.DataFrame(rows)
    claims = [row for c in spec["claims"]
              for row in (decide_partial(c, tables, ctx) if c["test"] == "partial"
                          else decide(c, metrics))]
    metrics.to_csv(run.out / "c1_metrics.csv", index=False, float_format="%.5g")
    pd.DataFrame(claims).to_csv(run.out / "c1_claims.csv", index=False, float_format="%.4f")
    jid = ctx["obs"]["jet_id"].to_numpy()[ctx["jet_ok"]]
    run.info["jets"] = jet_info(jid, ctx["label"][ctx["jet_ok"]],
                                int((~ctx["jet_ok"]).sum()))
    run.values["c1_rows"] = plain(claims)
    run.values["c1_n_jets"] = int(ctx["jet_ok"].sum())
    for r in claims:
        if r["cls"] == "all":
            log(f"{r['id']}: {'holds' if r['holds'] else 'fails'}")
        else:
            log(f"  {r['id']} {r['cls']} #{r['latent']}: {r['value']:.4f} vs bar {r['bar']:.4f}")
    run.step("c1", t)


# ── B3-SAE ──────────────────────────────────────────────────────────────────────────────


def part_b3s(run: Run) -> None:
    from b3_sae import run_site

    from jetsae.analysis_data import codes_root_of
    from jetsae.bottomup import OBSERVABLES

    t = time.time()
    bcfg = run.config("b3s")
    if run.args.n_boot:
        bcfg["probe"]["n_boot"] = run.args.n_boot
    elif bcfg["probe"]["n_boot"] != run.cfg["draws"]["b3s_boot"]:
        raise RuntimeError("the B3-SAE config's n_boot differs from the claim file's")
    gbm = run.b1_gbm()
    jets, obs = export_jets(run, codes_root_of(bcfg))
    ok = tested_mask(run, jets, obs, OBSERVABLES)
    rows = np.flatnonzero(ok)
    lab = jets["label"].to_numpy()[rows]
    X = obs[OBSERVABLES].to_numpy(np.float64)[rows]
    logit = jets["logit"].to_numpy(np.float64)[rows]
    sur = gbm.predict(X)
    targets = {"disagreement": logit - sur, "score": logit,
               "tau32": obs["tau32"].to_numpy(np.float64)[rows]}
    half = split_choose_score(lab, run.seed, run.cfg["streams"]["b3s_split"])
    run.info["jets"] = jet_info(jets["jet_id"].to_numpy()[rows], lab)
    run.info["split_halves"] = {f"n_{h}_{c}": int(((half == hv) & (lab == cv)).sum())
                                for h, hv in (("choose", 0), ("score", 1)) for c, cv in CLASSES}
    log(f"B3S: {len(rows):,} tested jets; " + json.dumps(run.info["split_halves"]))
    rng_boot = run.rng("b3s_boot")
    sites = run.args.sites.split(",") if run.args.sites else bcfg["sites"]
    P, V, C = [], [], []
    for site in sites:
        p, v, c = run_site(bcfg, site, rows, half, lab, targets, run.args.n_jets, rng_boot,
                           run.out, split=run.split)
        P += p
        V += v
        C += c
        pd.DataFrame(P).to_csv(run.out / "b3s_probe.csv", index=False, float_format="%.5f")
        pd.DataFrame(V).to_csv(run.out / "b3s_verdict.csv", index=False, float_format="%.5f")
        pd.DataFrame(C).to_csv(run.out / "b3s_chosen.csv", index=False)
    keep = ("best_k", "sae_r2", "best_random_r2", "best_random", "margin", "margin_lo",
            "margin_hi", "boot_share_margin_ge_bar", "raw_margin_over_random", "raw_margin_lo",
            "raw_margin_hi", "dense_r2", "sae_all_ridge_r2", "sae_over_dense_at_best_k",
            "n_train", "n_test")
    for r in V:
        key = f"b3s_{r['site']}_{r['target']}_{r['population']}"
        for k in keep:
            run.values[f"{key}_{k}"] = r[k]
    run.step("b3s", t)


# ── C3 ──────────────────────────────────────────────────────────────────────────────────


def c3_data(run: Run, ccfg: dict, discovery_all: bool = False):
    """C3's jets in the export's order with their score, label and the 18 observables + jet
    p_T (scripts/c3_class_token.py's DRIVERS). Tested jets: every driver and the logit finite;
    on discovery half B. ``discovery_all``: all discovery jets with half A marked (input part)."""
    from c3_class_token import DRIVERS

    from jetsae.analysis_data import codes_dir

    root = codes_dir(ccfg["codes_freeze"], ccfg["part_run"])
    jets, obs = export_jets(run, root)
    if discovery_all:
        from jetsae.bottomup import HALF_A_SHA256, half_a_rows, jet_hash

        keep = np.isfinite(obs[DRIVERS].to_numpy(np.float64)).all(1)
        keep &= np.isfinite(jets["logit"].to_numpy(np.float64))
        rows_a = half_a_rows(jets["label"].to_numpy())
        if jet_hash(jets["jet_id"].to_numpy()[rows_a]) != HALF_A_SHA256:
            raise RuntimeError("half A hash differs")
        in_a = np.zeros(len(jets), bool)
        in_a[rows_a] = True
        if run.smoke:
            keep &= np.arange(len(keep)) < run.args.n_jets
    else:
        keep = tested_mask(run, jets, obs, DRIVERS)
        in_a = np.zeros(len(jets), bool)
    d = SimpleNamespace(keep=keep, root=root, jet_id=jets["jet_id"].to_numpy()[keep],
                        y=jets["label"].to_numpy()[keep],
                        s=jets["logit"].to_numpy(np.float64)[keep],
                        obs=obs[DRIVERS].to_numpy(np.float64)[keep], A=in_a[keep],
                        drivers=DRIVERS)
    return d


def c3_stats(f: dict, F: dict, x: np.ndarray, d, boot_idx, min_per_class: int) -> dict:
    """C3's statistics of one site on the tested jets, from the frozen fits ``f`` (the site's)
    and ``F`` (shared): the C3-1 rank correlations, the C3-2 share, the C3-4 label test (and
    its bootstrap range over ``boot_idx``), C3-3's R²."""
    from c3_class_token import rho

    from jetsae.b1 import r2
    from jetsae.clscurve import binned_auc, project_curve

    y, s = d.y, d.s
    v = {}
    p = (x - f["mean"]) @ f["pcs"].T
    pos, _ = project_curve(p, f["nodes"])
    if f["flip_position"]:
        pos = -pos                          # discovery code: max - pos (same ranks)
    for cname, c in CLASSES:
        m = y == c
        v[f"rho_position_score_{cname}"] = rho(pos[m], s[m])
        v[f"rho_pc1_score_{cname}"] = rho(p[m, 0], s[m])
    r = f["score_curve"].residual(x, s)
    xc, rc = x - x.mean(0), r - r.mean(0)
    v["offcurve_share"] = float((rc ** 2).sum() / (xc ** 2).sum())
    Q = (r - f["off_mean"]) @ f["off_dirs"].T
    S = F["score_basis"].transform(s[:, None])
    feats = {"score": S, "score+offcurve_pcs8": np.c_[S, Q],
             "score+offcurve_full": np.c_[S, f["off_scaler"].transform(r)]}
    outs = {k: f["classifiers"][k].decision_function(X) for k, X in feats.items()}
    sbin = np.searchsorted(F["bin_edges"], s)

    def wauc(g, idx=None):
        gg, yy, bb = (g, y, sbin) if idx is None else (g[idx], y[idx], sbin[idx])
        _, a, n = binned_auc(gg, yy, bb, min_per_class)
        return float((a * n).sum() / n.sum())

    ids, _, n = binned_auc(outs["score"], y, sbin, min_per_class)
    v["label_n_bins"] = int(len(ids))
    v["label_n_jets_in_bins"] = int(n.sum())
    v["label_bins_used"] = " ".join(str(int(b)) for b in ids)
    base = wauc(outs["score"])
    v["auc_within_bin_score"] = base
    for k, tag in (("score+offcurve_full", "full"), ("score+offcurve_pcs8", "pcs8")):
        v[f"auc_within_bin_{tag}"] = wauc(outs[k])
        v[f"label_gain_{tag}"] = v[f"auc_within_bin_{tag}"] - base
        diffs = [wauc(outs[k], i) - wauc(outs["score"], i) for i in boot_idx]
        v[f"label_gain_{tag}_lo"] = float(np.quantile(diffs, 0.025))
        v[f"label_gain_{tag}_hi"] = float(np.quantile(diffs, 0.975))
    m = y == 0
    v["c3_3_r2_qcd"] = r2(Q[m, 0], f["c3_3_gbm"].predict(d.obs[m]))
    return v


def part_c3(run: Run) -> None:
    import joblib

    from jetsae.analysis_data import load_class_tokens

    t = time.time()
    ccfg = run.config("c3")
    F = joblib.load(run.frozen("c3_fits"))
    d = c3_data(run, ccfg)
    run.info["jets"] = jet_info(d.jet_id, d.y)
    log(f"C3: {len(d.y):,} tested jets")
    # bootstrap of the tested jets for C3-4's range: the discovery code's own generator
    # (np.random.default_rng(seed 0), 200 index draws made once, shared by both sites)
    brng = np.random.default_rng(run.cfg["c3"]["boot_seed"])
    n = len(d.y)
    nb = run.args.n_boot or run.cfg["draws"]["c3_boot"]
    boot_idx = [brng.integers(0, n, n) for _ in range(nb)]
    for site in ccfg["sites"]:
        x = load_class_tokens(site, run.split, root=d.root).astype(np.float64)[d.keep]
        v = c3_stats(F["sites"][site], F, x, d, boot_idx, ccfg["min_per_class"])
        for k, val in v.items():
            run.values[f"c3_{site}_{k}"] = val
        log(f"C3 {site}: rho position-score top {v['rho_position_score_top']:.5f}, QCD "
            f"{v['rho_position_score_qcd']:.5f}; off-curve share {v['offcurve_share']:.3e}; "
            f"label gain {v['label_gain_full']:+.4f} [{v['label_gain_full_lo']:+.4f}, "
            f"{v['label_gain_full_hi']:+.4f}] ({v['label_n_bins']} bins, "
            f"{v['label_n_jets_in_bins']} jets); C3-3 R2 {v['c3_3_r2_qcd']:.4f}")
    run.step("c3", t)


# ── B3 ──────────────────────────────────────────────────────────────────────────────────


def b3_specs(b3cfg: dict, catalogue: pd.DataFrame):
    """The EFP specs of B3's config; their catalogue must equal the frozen one."""
    from jetsae.b3 import efp_catalogue, spec_from_cfg

    specs = [spec_from_cfg(s) for s in b3cfg["efp"]["sets"]]
    cat = pd.concat([efp_catalogue(s) for s in specs], ignore_index=True)
    ref = catalogue.reset_index(drop=True)
    same = (list(cat.columns) == list(ref.columns) and len(cat) == len(ref)
            and cat.astype(str).equals(ref.astype(str)))
    if not same:
        raise RuntimeError("the EFP catalogue from configs/bottomup/b3.yaml differs from the "
                           "frozen efp_catalogue.csv")
    return specs, cat["efp"].tolist()


def b3_metrics(run: Run, d, preds: dict, b3cfg: dict, cut: float) -> dict:
    """Half-B style metrics (scripts/b3_efp.py's Evaluator) of each prediction on the jets of
    ``d`` (all of them scored): top-top share, ADO, within-class R². Pairs: the Evaluator's
    stream [seed, 99] and draw count (the claim file's must be the same)."""
    from b3_efp import Evaluator

    if run.cfg["streams"]["b3_pairs"] != 99:
        raise RuntimeError("B3's pairs use scripts/b3_efp.py's Evaluator, stream [seed, 99]")
    ecfg = {"evaluate": {"n_pairs_b": run.cfg["draws"]["b3_pairs"]}}
    ev = Evaluator(d, ecfg, cut, run.seed)
    return {k: ev.metrics(p[ev.Bi]) for k, p in preds.items()}


def b3_summary(run: Run, m: dict, z_r2: dict, prefix: str = "b3") -> None:
    v = run.values
    b = m["b1"]
    v[f"{prefix}_start_r2_top"] = b["r2_top"]
    v[f"{prefix}_start_toptop"] = b["agree_toptop"]
    v[f"{prefix}_start_ado"] = b["agree_topqcd"]
    v[f"{prefix}_start_r2_qcd"] = b["r2_qcd"]
    for k in ("all181", "top5"):
        for s in ("r2_top", "agree_toptop", "agree_topqcd", "r2_qcd"):
            v[f"{prefix}_{k}_{s}"] = m[k][s]
    v[f"{prefix}_1_gain_r2_top"] = m["all181"]["r2_top"] - b["r2_top"]
    v[f"{prefix}_2_gain_toptop"] = m["all181"]["agree_toptop"] - b["agree_toptop"]
    v[f"{prefix}_3_gain_toptop"] = m["top5"]["agree_toptop"] - b["agree_toptop"]
    v[f"{prefix}_5_change_ado"] = m["all181"]["agree_topqcd"] - b["agree_topqcd"]
    v[f"{prefix}_5_abs_change_ado"] = abs(v[f"{prefix}_5_change_ado"])
    for name, (r_all, r_top) in z_r2.items():
        v[f"{prefix}_4_{name}_r2_all"] = r_all
        v[f"{prefix}_4_{name}_r2_top"] = r_top


def part_b3(run: Run) -> None:
    import joblib

    from jetsae.analysis_data import codes_dir, load_code_tables
    from jetsae.b3 import compute_efps, log_floor, particles_epxpypz, weighted_r2
    from jetsae.bottomup import OBSERVABLES, load_eval_jets

    t = time.time()
    b3cfg = run.config("b3")
    cat = pd.read_csv(run.frozen("efp_catalogue"))
    specs, names = b3_specs(b3cfg, cat)
    fits = joblib.load(run.frozen("b3_fits"))
    gbm = run.b1_gbm()
    J = load_eval_jets(run.split, OBSERVABLES, n_jets=run.args.n_jets)
    run.info["jets"] = J.info
    log(f"B3: {J.info['n_jets']:,} tested jets ({J.info['n_top']:,} top, {J.info['n_qcd']:,} "
        f"QCD); hash {J.info['jet_ids_sha256'][:12]}")
    _, ej = load_code_tables(run.split, root=codes_dir("freeze-1a", run.cfg["part_run"]))
    logit = ej.set_index("jet_id").loc[J.jets.jet_id, "logit"].to_numpy(np.float64)
    run.step("b3_load", t)

    t = time.time()
    events = particles_epxpypz(J.jets.vectors, J.jets.mask)
    n_jobs = min(int(run.cfg["b3"]["efp_n_jobs"]), os.cpu_count() or 1)
    E = pd.concat([compute_efps(events, s, n_jobs) for s in specs], axis=1)
    if E.columns.tolist() != names or E.isna().any().any():
        raise RuntimeError("EFP columns differ from the catalogue, or an EFP is undefined")
    run.info["efp_n_jobs"] = n_jobs
    run.step("b3_efps", t)

    t = time.time()
    Xobs = J.obs[OBSERVABLES].to_numpy(np.float64)
    Ev = E.to_numpy(np.float64)
    col = {n: j for j, n in enumerate(names)}

    def with_efps(cols):
        return np.column_stack([Xobs, Ev[:, [col[c] for c in cols]]])

    preds = {"b1": gbm.predict(Xobs),
             "all181": fits["all181"].predict(with_efps(fits["all181_columns"])),
             "top5": fits["top5"].predict(with_efps(fits["top5_columns"]))}
    y = np.asarray(J.jets.label).astype(int)
    d = SimpleNamespace(B=np.ones(len(y), bool), y=y, part=logit,
                        mass=J.obs["mass"].to_numpy(np.float64))
    m = b3_metrics(run, d, preds, b3cfg, run.cfg["b3"]["heavy_qcd_cut"])
    z_r2 = {}
    top = y == 1
    for name, mdl in fits["irc_safe_models"].items():
        z = log_floor(Ev[:, col[name]])
        pz = mdl.predict(Xobs)
        z_r2[name] = (weighted_r2(z, pz), weighted_r2(z[top], pz[top]))
    b3_summary(run, m, z_r2)
    run.values["b3_n_pairs"] = run.cfg["draws"]["b3_pairs"]
    v = run.values
    log(f"B3: start R2_top {v['b3_start_r2_top']:.4f}, top-top {v['b3_start_toptop']:.4f}; "
        f"B3-1 gain {v['b3_1_gain_r2_top']:+.4f}; B3-2 {v['b3_2_gain_toptop']:+.4f}; "
        f"B3-3 {v['b3_3_gain_toptop']:+.4f}; B3-5 {v['b3_5_change_ado']:+.5f}; B3-4 R2 "
        + ", ".join(f"{k} {a:.4f}" for k, (a, _) in z_r2.items()))
    run.step("b3_claims", t)


# ── frozen fits (discovery half A) ──────────────────────────────────────────────────────


def fit_c3_site(x: np.ndarray, s: np.ndarray, y: np.ndarray, A: np.ndarray, obs: np.ndarray,
                S: np.ndarray, ccfg: dict) -> dict:
    """C3's fits of one site on the rows ``A`` (discovery half A), exactly as
    scripts/c3_class_token.py makes them (steps cited). x [n, 128] class tokens, s [n] score,
    y [n] label, obs [n, 19] the 18 observables + jet p_T, S [n, ·] the score basis."""
    from c3_class_token import gbm, rho
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from jetsae.clscurve import ScoreCurve, fit_curve, project_curve

    seed = int(ccfg["seed"])
    mu = x[A].mean(0)                                             # step 1
    _, _, Vt = np.linalg.svd(x[A] - mu, full_matrices=False)
    V = Vt[:ccfg["n_pcs"]].copy()
    p = (x - mu) @ V.T
    if rho(p[A, 0], s[A]) < 0:
        p[:, 0] *= -1
        V[0] *= -1
    nodes = fit_curve(p[A], ccfg["arc_nodes"], seed)
    ps, _ = project_curve(p, nodes)
    flip = bool(rho(ps[A], s[A]) < 0)
    sc = ScoreCurve(ccfg["score_knots"]).fit(x[A], s[A])          # step 4
    r = sc.residual(x, s)
    off_mean = r[A].mean(0)
    Vr = np.linalg.svd(r[A] - off_mean, full_matrices=False)[2][:ccfg["off_pcs"]]
    Q = (r - off_mean) @ Vr.T
    zs = StandardScaler().fit(r[A])                               # step 4b
    feats = {"score": S, "score+offcurve_pcs8": np.c_[S, Q],
             "score+offcurve_full": np.c_[S, zs.transform(r)]}
    clfs = {}
    for k, X in feats.items():
        clfs[k] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        clfs[k].fit(X[A], y[A])
    mA = A & (y == 0)                                             # step 4a: QCD, direction 1
    g = gbm(seed).fit(obs[mA], Q[mA, 0])
    return {"mean": mu, "pcs": V, "nodes": nodes, "flip_position": flip, "score_curve": sc,
            "off_mean": off_mean, "off_dirs": Vr, "off_scaler": zs, "classifiers": clfs,
            "c3_3_gbm": g}


def part_inputs_c3(run: Run) -> None:
    """C3's fits on discovery half A, exactly as scripts/c3_class_token.py makes them
    (``fit_c3_site``), saved; then the discovery values recomputed from the saved fits."""
    from c3_class_token import score_basis

    from jetsae.analysis_data import load_class_tokens

    t = time.time()
    ccfg = run.config("c3")
    d = c3_data(run, ccfg, discovery_all=True)
    # C3's discovery run took its halves from B1's surrogate_scores.parquet; check they are
    # these (jetsae.bottomup's half A) and that it kept the same jets
    sc_file = run.b1_file("scores")
    sur = pd.read_parquet(sc_file, columns=["jet_id", "half", "part_logit"])
    sur = sur.set_index("jet_id")
    if not run.smoke:
        if len(sur) != len(d.jet_id) or not sur.index.isin(d.jet_id).all():
            raise RuntimeError("C3's jets differ from B1's file's jets")
        if not np.array_equal(sur.loc[d.jet_id, "half"].to_numpy() == 0, d.A):
            raise RuntimeError("B1's half A differs from jetsae.bottomup's half A")
    if not np.allclose(sur.loc[d.jet_id, "part_logit"].to_numpy(), d.s, atol=1e-3):
        raise RuntimeError("B1 parquet logits disagree with the export")
    A, B, y, s = d.A, ~d.A, d.y, d.s
    log(f"C3 inputs: {len(y):,} jets (half A {A.sum():,}, half B {B.sum():,})")
    fits: dict = {"sites": {}, "drivers": d.drivers, "config": ccfg, "half_a_n": int(A.sum())}
    # label test basis and bin edges (c3_class_token.py step 4b)
    fits["bin_edges"] = np.quantile(s[A], np.linspace(0, 1, ccfg["label_bins"] + 1)[1:-1])
    fits["score_basis"] = score_basis(s[A], ccfg["score_knots"])
    S = fits["score_basis"].transform(s[:, None])
    for site in ccfg["sites"]:
        ts = time.time()
        x = load_class_tokens(site, "discovery", root=d.root).astype(np.float64)[d.keep]
        f = fit_c3_site(x, s, y, A, d.obs, S, ccfg)
        fits["sites"][site] = f
        log(f"C3 inputs {site}: {len(f['nodes'])} curve nodes, flip {f['flip_position']} "
            f"({time.time() - ts:.0f} s)")
    out = fit_dir(run) / "c3_fits.joblib"
    run.values["c3_fits_sha256"] = dump_new(fits, out)
    run.values["c3_fits_file"] = str(out)
    run.step("c3_fit", t)

    # the discovery values (half B) recomputed from the saved fits, as a first check
    import joblib

    t = time.time()
    F = joblib.load(out)
    dB = SimpleNamespace(y=y[B], s=s[B], obs=d.obs[B])
    brng = np.random.default_rng(run.cfg["c3"]["boot_seed"])
    nb = run.args.n_boot or run.cfg["draws"]["c3_boot"]
    boot_idx = [brng.integers(0, int(B.sum()), int(B.sum())) for _ in range(nb)]
    for site in ccfg["sites"]:
        x = load_class_tokens(site, "discovery", root=d.root).astype(np.float64)[d.keep][B]
        for k, val in c3_stats(F["sites"][site], F, x, dB, boot_idx,
                               ccfg["min_per_class"]).items():
            run.values[f"halfB_c3_{site}_{k}"] = val
    log("C3 inputs, half B: " + ", ".join(
        f"{k.removeprefix('halfB_c3_')} {v:.5f}" for k, v in run.values.items()
        if k.startswith("halfB_") and isinstance(v, float)))
    run.step("c3_halfB_check", t)


def part_inputs_b3(run: Run) -> None:
    """The discovery EFPs from raw particles (scripts/b3_efp.py step_efp), compared with B3's
    original file; then B3's fits on discovery half A exactly as scripts/b3_efp.py makes them
    (fit_predict with seed 0 on B1's file order), saved; then the half-B values."""
    import joblib
    from b3_efp import step_efp

    from jetsae.b1 import fit_predict
    from jetsae.b3 import log_floor, weighted_r2
    from jetsae.bottomup import HALF_A_SHA256, OBSERVABLES, jet_hash

    t = time.time()
    b3cfg = run.config("b3")
    cat = pd.read_csv(run.frozen("efp_catalogue"))
    _, names = b3_specs(b3cfg, cat)
    fd = fit_dir(run)
    efp_path = fd / "efp_discovery.parquet"
    if efp_path.exists():
        raise FileExistsError(f"{efp_path} exists")
    ecfg = {**b3cfg, "efp": {**b3cfg["efp"], "out": str(efp_path.resolve()),
                             "n_jobs": min(int(run.cfg["b3"]["efp_n_jobs"]), os.cpu_count() or 1)}}
    info = step_efp(ecfg, run.out, run.args.n_jets)["efp"]
    run.values["efp_discovery"] = info
    run.step("efp_discovery", t)

    # cross-check against B3's original discovery EFPs (Josh's file)
    t = time.time()
    new = pd.read_parquet(efp_path)
    if run.args.josh_efp:
        if not run.smoke:
            raise ValueError("--josh-efp is for smoke runs only")
        jp = Path(run.args.josh_efp)
        run.hashes["josh_efp"] = {"file": str(jp), "sha256": sha256_file(jp), "checked": False}
    else:
        jp = run.frozen("josh_efp")
    ref = pd.read_parquet(jp)
    if run.smoke:
        ref = ref[ref.jet_id.isin(new.jet_id)].reset_index(drop=True)
    cmp = compare_efps(new, ref, names)
    run.values["efp_vs_original"] = cmp
    log(f"EFPs vs B3's original file: {json.dumps(plain(cmp))}")
    bar = float(run.cfg["b3"]["efp_max_rel_diff"])
    if not (cmp["same_jets"] and cmp["same_columns"] and cmp.get("same_labels", True)
            and cmp["max_rel_diff"] <= bar):
        raise RuntimeError(f"discovery EFPs differ from B3's original file (bar {bar}): {cmp}")
    run.step("efp_compare", t)

    # B3's data, in B1's file order (scripts/b3_efp.py, class Data)
    t = time.time()
    b1 = pd.read_parquet(run.b1_file("scores")).sort_values("jet_id").reset_index(drop=True)
    from jetsae.analysis_data import load_jet_observables

    obs = load_jet_observables("discovery")[["jet_id", *OBSERVABLES]]
    df = b1.merge(obs, on="jet_id", how="left", validate="1:1")
    df = df.merge(new.drop(columns="label"), on="jet_id", how="left", validate="1:1")
    if run.smoke:
        df = df[df.jet_id.isin(new.jet_id)].reset_index(drop=True)
    A = df.half.to_numpy() == 0
    checks = {"n_jets": len(df), "n_half_a": int(A.sum()),
              "obs_nan": int(df[OBSERVABLES].isna().any(axis=1).sum()),
              "efp_nan": int(df[names].isna().any(axis=1).sum()),
              "half_a_hash_ok": jet_hash(np.sort(df.jet_id[A].to_numpy())) == HALF_A_SHA256}
    run.values["b3_input_checks"] = checks
    if checks["obs_nan"] or checks["efp_nan"] or not (run.smoke or checks["half_a_hash_ok"]):
        raise RuntimeError(f"B3 input checks failed: {checks}")
    y = df.label.to_numpy().astype(int)
    part = df.part_logit.to_numpy().astype(np.float64)
    Xobs = df[OBSERVABLES].to_numpy()
    E = df[names].to_numpy(np.float64)
    col = {n: j for j, n in enumerate(names)}
    kind, params = b3cfg["surrogate"]["kind"], b3cfg["surrogate"]["params"]

    def fit(X):          # scripts/b3_efp.py fit_eval: fit_predict(kind, 'score', X, part, A, 0)
        return fit_predict(kind, "score", X, part, A, 0, params)

    top5 = list(run.cfg["b3"]["top5"])
    safe = list(run.cfg["b3"]["irc_safe_chosen"])
    pred_all, m_all = fit(np.column_stack([Xobs, E[:, [col[c] for c in names]]]))
    pred_5, m_5 = fit(np.column_stack([Xobs, E[:, [col[c] for c in top5]]]))
    zmods, z_r2 = {}, {}
    B, top = ~A, y == 1
    for nm in safe:      # scripts/b3_efp.py is_new: log(EFP) from the 18 observables, seed 0
        z = log_floor(E[:, col[nm]])
        pz, zmods[nm] = fit_predict("gbm", "score", Xobs, z, A, 0, {})
        z_r2[nm] = (weighted_r2(z[B], pz[B]), weighted_r2(z[B & top], pz[B & top]))
    run.step("b3_fit", t)
    t = time.time()
    if not run.smoke:    # the refit with no EFP reproduces B1's half-B predictions (B3's check)
        p0, _ = fit(Xobs)
        run.values["refit_no_efp_vs_b1_max_abs_diff"] = float(
            np.abs(p0[B] - df.surrogate_score.to_numpy()[B]).max())
        log(f"refit without EFPs vs B1's file: {run.values['refit_no_efp_vs_b1_max_abs_diff']:.1e}")
    fits = {"all181": m_all, "all181_columns": names, "top5": m_5, "top5_columns": top5,
            "irc_safe_models": zmods, "observables": OBSERVABLES,
            "efp_sets": b3cfg["efp"]["sets"], "surrogate": b3cfg["surrogate"]}
    out = fd / "b3_fits.joblib"
    run.values["b3_fits_sha256"] = dump_new(fits, out)
    run.values["b3_fits_file"] = str(out)
    # half-B values from the saved fits (B1's file on half B is B1's frozen GBM's prediction)
    F = joblib.load(out)
    XB = Xobs[B]
    preds = {"b1": df.surrogate_score.to_numpy(np.float64)[B],
             "all181": F["all181"].predict(np.column_stack([XB, E[B][:, [col[c] for c in names]]])),
             "top5": F["top5"].predict(np.column_stack([XB, E[B][:, [col[c] for c in top5]]]))}
    if not np.allclose(preds["all181"], pred_all[B]) or not np.allclose(preds["top5"], pred_5[B]):
        raise RuntimeError("saved B3 fits do not reproduce their own predictions")
    dB = SimpleNamespace(B=np.ones(int(B.sum()), bool), y=y[B], part=part[B],
                         mass=df["mass"].to_numpy(np.float64)[B])
    m = b3_metrics(run, dB, preds, b3cfg, run.cfg["b3"]["heavy_qcd_cut"])
    b3_summary(run, m, z_r2, prefix="halfB_b3")
    log("B3 inputs, half B: " + ", ".join(f"{k.removeprefix('halfB_b3_')} {v:.5f}"
                                          for k, v in run.values.items()
                                          if k.startswith("halfB_b3_")))
    run.step("b3_halfB_check", t)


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
    need = {"c1", *(c["part"] for c in cfg["claims"])}
    missing = sorted(need - set(infos))
    if missing:
        log(f"WARNING: no values for parts {missing}; their claims are left undecided")
    rows = []
    if "c1_rows" in values:
        rows += c1_claim_rows(values["c1_rows"], cfg["c1"]["texts"])
    else:
        rows += [{"id": cid, "kind": "primary", "check": "claim", "statistic": "part c1 missing",
                  "holds": None, "description": txt} for cid, txt in cfg["c1"]["texts"].items()]
    rows += [r for c in cfg["claims"] for r in decide_claim(c, values)]
    rows += [r for s in cfg["secondary"] for r in secondary_rows(s, values)]
    cols = ["id", "kind", "check", "statistic", "value", "op", "bar", "bar_from", "passes",
            "holds", "discovery", "description"]
    tab = pd.DataFrame(rows).reindex(columns=cols)
    tab.to_csv(run.out / "claims.csv", index=False, float_format="%.6g")
    hashes = {p: i.get("jets", {}).get("jet_ids_sha256") for p, i in infos.items()}
    same = {hashes.get(p) for p in ("b3s", "c3", "b3") if hashes.get(p)}
    frozen = {}
    for i in infos.values():
        frozen.update(i.get("frozen_inputs", {}))
    write_run_info(run.out, args.claims, label="Freeze 2c claims", split=args.split,
                   claim_file_sha256=sha256_file(args.claims), parts=plain(infos),
                   frozen_inputs=frozen, jets_same_across_b3s_c3_b3=len(same) <= 1,
                   jet_hashes=hashes, missing_parts=missing)
    if len(same) > 1:
        log(f"WARNING: B3-SAE, C3 and B3 tested different jets: {hashes}")
    for r in tab[tab.check == "claim"].itertuples():
        verdict = {True: "holds", False: "fails"}.get(r.holds, "MISSING")
        log(f"{r.id}: {verdict}")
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
    ap.add_argument("--b1-dir", default=None, help="B1's files (default $JETSAE_DATA/bottomup/B1)")
    ap.add_argument("--n-jets", type=int, default=None, help="smoke: first N jets of the split")
    ap.add_argument("--sites", default=None, help="smoke: B3-SAE sites (e.g. L2)")
    ap.add_argument("--n-boot", type=int, default=None, help="smoke: bootstrap resamples")
    ap.add_argument("--c3-fits", default=None, help="smoke: unchecked c3_fits.joblib")
    ap.add_argument("--b3-fits", default=None, help="smoke: unchecked b3_fits.joblib")
    ap.add_argument("--josh-efp", default=None, help="smoke: unchecked original EFP file")
    args = ap.parse_args(argv)
    cfg = load_config(args.claims)
    if args.part == "combine":
        combine(args, cfg)
        return 0
    guard_part(args.part, args.split)
    if not args.n_jets and (args.sites or args.n_boot):
        raise ValueError("--sites and --n-boot are for smoke runs (--n-jets) only")
    run = Run(args, cfg)
    run.info["claim_file_sha256"] = sha256_file(args.claims)
    run.info["versions"] = check_versions(cfg["versions"])
    {"inputs_c3": part_inputs_c3, "inputs_b3": part_inputs_b3, "c1": part_c1, "b3s": part_b3s,
     "c3": part_c3, "b3": part_b3}[args.part](run)
    run.save()
    log(f"{args.part} done in {(time.time() - run.t0) / 60:.1f} min -> {run.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
