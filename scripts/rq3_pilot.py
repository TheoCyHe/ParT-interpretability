"""RQ3 pilot on `discovery` ("discovery pilot"): build and debug the causal arms planned for
Freeze 3 (DECISIONS.md, Nov 26 item 3 and Nov 28 "RQ3 pilot design"), check that the
manipulation checks pass, and get rough effect sizes. `causal` stays locked (jetsae.guard):
jets and observables are loaded through the guarded loaders.

Arms (config sections of configs/rq3/pilot.yaml):
  single       switch off one latent at its own site (SAE error kept) vs rate- and
               strength-matched control latents
  group        subtract the contributions of the #565 group's members at L4 vs matched groups
  leace        particle-level LEACE at L4 (per-class, pooled, top statistics everywhere) vs
               random LEACE-shaped edits matched in size per jet
  conditional  LEACE of tau32's residual after regressing out mass (and mass + multiplicity)
  ridge        remove the ridge-probe weight direction (pre-declared expected null); the
               pattern direction removed the same way as a contrast
  span         project out the fs4 span vs the same-rank top-PCA span, uniformly random spans
               and rate-matched random SAE groups' spans
  scan         (exploratory) switch off every L4 latent in turn; describe the top ones
All L4 edits run the class blocks only (ParT.head) on cached L4 activations; L2/L3 edits run
the full model.

Outcomes, per class: mean signed and mean absolute change of the pre-sigmoid score (logit);
the within-class Spearman correlation of the score with tau32 / mass; ΔAUC (base − edited).
Manipulation checks after erasures: held-out R² of a linear probe on the jet-mean activation,
a linear probe on single particles (each carrying its jet's property), and a small MLP on the
jet-mean and jet-max activation, for the erased property and correlated ones.

Usage: python scripts/rq3_pilot.py --config configs/rq3/pilot.yaml [--arms leace span]
           [--run-id ID] [--n-per-class N] [--max-controls N] [--scan-limit N]

Outputs in results/atlas/<part_run>/<run-id>/rq3_pilot/:
  runs.csv     one row per edit (arm, variant, role, family, latents/notes, outcomes)
  summary.csv  per target: value, control mean / 5th / 95th percentile, target's percentile
  checks.csv   manipulation-check probe R² per edit, class and property
  scan.csv, scan_top.csv   arm 7
  timing.csv, run_info.json
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from jetsae.ablation import control_groups, edit_intervention, matched_controls
from jetsae.analysis_data import (
    load_analysis_jets,
    load_jet_observables,
    load_qualifying,
    sae_run_dir,
)
from jetsae.forward import load_part, run_forward, set_fp32_precision
from jetsae.groups import orth_basis
from jetsae.model import top_logit
from jetsae.provenance import load_config, write_run_info
from jetsae.rq3 import (
    affine_delta,
    haar_basis,
    matched_delta,
    mlp_r2,
    normal_scores,
    percentile_of,
    residual_cross,
    ridge_direction,
    ridge_r2,
    sae_delta,
    spearman_with_ranks,
    unit_sphere,
    whitened_random_eraser,
)
from jetsae.rq3_inputs import fs4_groups, leace_matrix, load_patterns, pattern_direction
from jetsae.sae import load_sae
from jetsae.train import Tensors

CLS = {"top": 1, "qcd": 0}
ARM_SEED = {"single": 101, "group": 102, "leace": 103, "conditional": 104, "ridge": 105,
            "span": 106, "scan": 107}
ARMS = list(ARM_SEED)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Pilot:
    """Pilot jets, cached L4 activations, baseline outcomes and the probe splits."""

    def __init__(self, cfg, model, data: Tensors, obs: pd.DataFrame, all_obs: pd.DataFrame,
                 arrays: dict, device, rng: np.random.Generator):
        self.cfg, self.model, self.data, self.device = cfg, model, data, device
        self.label = data.label.cpu().numpy()
        self.n = len(self.label)
        self.obs = obs
        self.mu_pooled = torch.as_tensor(arrays["pooled__mean"], dtype=torch.float32,
                                         device=device)
        bs = cfg["batch_size"]
        npart = data.mask.sum(1).cpu().numpy()
        self.order = np.argsort(npart, kind="stable")      # little padding per batch
        n_ptcl = cfg["checks"]["n_particles"]
        tok_per_class = {c: int(npart[self.label == c].sum()) for c in (0, 1)}
        p_keep = {c: min(1.0, n_ptcl / tok_per_class[c]) for c in (0, 1)}
        self.batches, base = [], np.empty(self.n, np.float32)
        self.ref = {0: 0.0, 1: 0.0}
        max_head_diff = 0.0
        g = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**31)))
        for b in run_forward(model, data, bs, capture=("L4",), order=self.order):
            mask = b.mask
            counts = mask.sum(1)
            jet = torch.repeat_interleave(torch.arange(len(b.idx), device=device), counts)
            cls = data.label[b.idx][jet]
            act = b.acts["L4"]
            X = act[mask]
            with torch.no_grad():
                hl = top_logit(model.head(act, mask).float())
            max_head_diff = max(max_head_diff, float((hl - b.logit).abs().max()))
            for c in (0, 1):
                self.ref[c] += float(((X[cls == c] - self.mu_pooled) ** 2).sum())
            u = torch.rand(len(X), generator=g).to(device)
            pk = torch.where(cls == 1, p_keep[1], p_keep[0])
            sel = u < pk
            self.batches.append({"idx": b.idx, "act": act, "mask": mask, "jet": jet,
                                 "cls": cls, "counts": counts, "sel": sel,
                                 "sel_rows": b.idx[jet[sel]].cpu().numpy()})
            base[b.idx.cpu().numpy()] = b.logit.cpu().numpy()
        if max_head_diff > 1e-4:
            raise RuntimeError(f"head(L4) differs from the full forward by {max_head_diff}")
        self.max_head_diff = max_head_diff
        self.base = base
        self.ptcl_rows = np.concatenate([b["sel_rows"] for b in self.batches])
        log(f"L4 cached: {self.n:,} jets, {int(npart.sum()):,} particles; head(L4) vs "
            f"forward max |diff| {max_head_diff:.2e}; particle sample {len(self.ptcl_rows):,}")

        # property ranks for the score correlations
        self.corrs = [tuple(x) for x in cfg["correlations"]]
        self.ranks = {}
        for prop, cname in self.corrs:
            m = self.label == CLS[cname]
            self.ranks[(prop, cname)] = rankdata(obs[prop].to_numpy()[m])
        # probe properties, incl. tau32 residuals with betas from the whole discovery split
        self.values = {p: obs[p].to_numpy().astype(np.float64) for p in cfg["checks"]["props"]}
        self.class_corr = {}
        for given in (["mass"], ["mass", "multiplicity"]):
            key = "tau32|" + ",".join(given)
            v = np.zeros(self.n)
            for cname, c in CLS.items():
                a = all_obs[all_obs.label == c]
                cols = ["tau32", *given]
                R = a[cols].corr().to_numpy()
                self.class_corr[(cname, tuple(given))] = R
                beta = np.linalg.solve(R[1:, 1:], R[1:, 0])
                m = self.label == c
                def z(col, m=m, a=a):
                    return (obs[col].to_numpy()[m] - a[col].mean()) / a[col].std(ddof=0)

                v[m] = z("tau32") - sum(b_ * z(gc) for b_, gc in zip(beta, given, strict=True))
            self.values[key] = v
        # probe split: half of each class's jets train, half test
        self.tr, self.te = {}, {}
        for c in (0, 1):
            rows = rng.permutation(np.flatnonzero(self.label == c))
            self.tr[c], self.te[c] = np.sort(rows[:len(rows) // 2]), np.sort(rows[len(rows) // 2:])
        self.is_tr = np.zeros(self.n, bool)
        for c in (0, 1):
            self.is_tr[self.tr[c]] = True
        self.base_out = self.outcomes(base, {0: 0.0, 1: 0.0})

    # ── forward passes ──
    @torch.no_grad()
    def run_l4(self, delta=None, collect: bool = False):
        """Logits [n] after an L4 delta (None = no edit), per-class relative edit size
        sqrt(Σ‖D‖² / Σ‖x − μ_pooled‖²), and (if collect) jet-mean / jet-max / sampled
        particle activations after the edit."""
        out = np.empty(self.n, np.float32)
        d2 = {0: 0.0, 1: 0.0}
        feats = {"mean": [], "max": [], "ptcl": [], "rows": []} if collect else None
        for b in self.batches:
            act, mask = b["act"], b["mask"]
            if delta is not None:
                X = act[mask]
                D = delta(X, b["cls"], b["jet"], len(b["idx"]))
                a2 = act.clone()
                a2[mask] = X + D
                dd = (D ** 2).sum(1)
                for c in (0, 1):
                    d2[c] += float(dd[b["cls"] == c].sum())
            else:
                a2 = act
            out[b["idx"].cpu().numpy()] = top_logit(self.model.head(a2, mask).float()).cpu().numpy()
            if collect:
                X2 = a2[mask]
                jm = torch.zeros(len(b["idx"]), X2.shape[1], device=X2.device).index_add_(
                    0, b["jet"], X2) / b["counts"][:, None]
                jx = a2.masked_fill(~mask[..., None], float("-inf")).amax(1)
                feats["mean"].append(jm.cpu().numpy())
                feats["max"].append(jx.cpu().numpy())
                feats["ptcl"].append(X2[b["sel"]].cpu().numpy())
                feats["rows"].append(b["idx"].cpu().numpy())
        size = {c: float(np.sqrt(d2[c] / self.ref[c])) for c in (0, 1)}
        if collect:
            rows = np.concatenate(feats["rows"])
            inv = np.empty(self.n, np.int64)
            inv[rows] = np.arange(self.n)
            feats = {"mean": np.concatenate(feats["mean"])[inv],
                     "max": np.concatenate(feats["max"])[inv],
                     "ptcl": np.concatenate(feats["ptcl"])}
        return out, size, feats

    @torch.no_grad()
    def run_full(self, site: str, fn):
        out = np.empty(self.n, np.float32)
        for b in run_forward(self.model, self.data, self.cfg["batch_size"],
                             interventions={site: fn}, order=self.order):
            out[b.idx.cpu().numpy()] = b.logit.cpu().numpy()
        return out

    # ── outcomes ──
    def outcomes(self, logits: np.ndarray, size: dict) -> dict:
        dl = logits.astype(np.float64) - self.base
        r = {}
        for cname, c in CLS.items():
            m = self.label == c
            r[f"dmean_{cname}"] = float(dl[m].mean())
            r[f"dabs_{cname}"] = float(np.abs(dl[m]).mean())
            r[f"size_{cname}"] = size.get(c, 0.0)
        for prop, cname in self.corrs:
            m = self.label == CLS[cname]
            rho = spearman_with_ranks(logits[m], self.ranks[(prop, cname)])
            r[f"rho_{prop}_{cname}"] = rho
            if hasattr(self, "base_out"):
                r[f"shrink_{prop}_{cname}"] = abs(self.base_out[f"rho_{prop}_{cname}"]) - abs(rho)
            else:
                r[f"shrink_{prop}_{cname}"] = 0.0
        r["d_auc"] = float(roc_auc_score(self.label, self.base)
                           - roc_auc_score(self.label, logits))
        return r

    def checks(self, feats: dict, erased: list[str], extra: list[str] = ()) -> list[dict]:
        """Held-out probe R² on the edited activations, per class: linear (jet mean), linear
        (particles), and MLP (jet mean + max) for the erased properties."""
        cc = self.cfg["checks"]
        rows = []
        X = feats["mean"]
        XM = np.concatenate([feats["mean"], feats["max"]], axis=1)
        P, prow = feats["ptcl"], self.ptcl_rows
        for cname, c in CLS.items():
            tr, te = self.tr[c], self.te[c]
            pm = self.label[prow] == c
            ptr, pte = pm & self.is_tr[prow], pm & ~self.is_tr[prow]
            for prop in [*cc["props"], *extra]:
                y = self.values[prop]
                row = {"class": cname, "property": prop, "erased": prop in erased,
                       "linear_jetmean": ridge_r2(X[tr], y[tr], X[te], y[te]),
                       "linear_particle": ridge_r2(P[ptr], y[prow[ptr]], P[pte], y[prow[pte]])}
                if prop in erased or erased == ["*"]:
                    feats_sets = {"mlp_jetmean_max": XM}
                    if cc.get("mlp_split_summaries"):
                        # where does what the MLP reads sit: in the jet mean or the jet max?
                        feats_sets |= {"mlp_jetmean": X, "mlp_jetmax": feats["max"]}
                    for name, F in feats_sets.items():
                        row[name] = mlp_r2(F[tr], y[tr], F[te], y[te], hidden=cc["mlp_hidden"],
                                           epochs=cc["mlp_epochs"], seed=0, device=self.device)
                rows.append(row)
        return rows


class Recorder:
    def __init__(self, pilot: Pilot, out: Path):
        self.p, self.out = pilot, out
        self.runs, self.checks = [], []

    def add(self, arm, variant, role, logits, size, family="", desc="", **extra):
        self.runs.append({"arm": arm, "variant": variant, "role": role, "family": family,
                          "desc": desc, **extra, **self.p.outcomes(logits, size)})

    def add_checks(self, arm, variant, role, rows, family=""):
        for r in rows:
            self.checks.append({"arm": arm, "variant": variant, "role": role,
                                "family": family, **r})

    def flush(self):
        pd.DataFrame(self.runs).to_csv(self.out / "runs.csv", index=False, float_format="%.6g")
        if self.checks:
            pd.DataFrame(self.checks).to_csv(self.out / "checks.csv", index=False,
                                             float_format="%.5g")


def summarize(R: pd.DataFrame) -> pd.DataFrame:
    """Target vs controls of the same arm and variant (or variant 'shared') and family."""
    metrics = {"dabs_top": "abs", "dabs_qcd": "abs", "dmean_top": "abs", "dmean_qcd": "abs",
               "shrink_tau32_top": "signed", "shrink_mass_qcd": "signed",
               "shrink_mass_top": "signed", "d_auc": "signed"}
    out = []
    for (arm, variant), g in R[R.role == "target"].groupby(["arm", "variant"], sort=False):
        t = g.iloc[0]
        ctrl_all = R[(R.arm == arm) & (R.role == "control")
                     & ((R.variant == variant) | (R.variant == "shared"))]
        comp = R[(R.arm == arm) & (R.role == "comparison")
                 & ((R.variant == variant) | (R.variant == "shared"))]
        for fam, c in ctrl_all.groupby("family", sort=False):
            for m, kind in metrics.items():
                if m not in R:
                    continue
                f = np.abs if kind == "abs" else (lambda v: v)
                cv = f(c[m].to_numpy())
                tv = float(f(np.asarray(t[m])))
                out.append({"arm": arm, "variant": variant, "family": fam, "metric": m,
                            "compare": "|value|" if kind == "abs" else "value",
                            "target": tv, "n_controls": len(cv),
                            "control_mean": float(np.mean(cv)),
                            "control_q05": float(np.quantile(cv, 0.05)),
                            "control_q95": float(np.quantile(cv, 0.95)),
                            "target_percentile": percentile_of(tv, cv),
                            "comparison": "; ".join(f"{r.desc}={f(np.asarray(r[m])):.4g}"
                                                    for _, r in comp.iterrows())})
    return pd.DataFrame(out)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--arms", nargs="*", default=None, choices=ARMS)
    ap.add_argument("--n-per-class", type=int, default=None)
    ap.add_argument("--max-controls", type=int, default=None, help="cap every control count")
    ap.add_argument("--scan-limit", type=int, default=None, help="scan only the first N latents")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if cfg["split"] != "discovery":
        raise ValueError("the RQ3 pilot runs on discovery only")
    arms = args.arms or cfg["arms"]
    npc = args.n_per_class or cfg["n_per_class"]
    cap = (lambda n: min(n, args.max_controls)) if args.max_controls else (lambda n: n)
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/atlas") / cfg["part_run"] / run_id / "rq3_pilot"
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32 = set_fp32_precision()
    t0 = time.time()
    timing = []

    model, part_info = load_part(cfg["part_run"], device=device)
    arrays = load_patterns("L4", config=cfg["inputs"])
    jets = load_analysis_jets(cfg["split"])
    all_obs = load_jet_observables(cfg["split"]).set_index("jet_id")
    rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(jets.label == c), npc,
                                              replace=False) for c in (0, 1)]))
    keep = np.zeros(len(jets.label), bool)
    keep[rows] = True
    sub = jets.subset(keep)
    del jets
    obs = all_obs.loc[sub.jet_id].reset_index()
    if not np.array_equal(obs["label"].to_numpy(), sub.label):
        raise RuntimeError("observables and jets disagree on labels")
    data = Tensors.from_arrays(sub, device)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    write_run_info(out, args.config, label=cfg["label"], part=part_info, device=str(device),
                   gpu=gpu, forward=fp32, n_jets=len(rows), arms=arms,
                   max_controls=args.max_controls, scan_limit=args.scan_limit)
    log(f"{cfg['label']}: {len(rows):,} jets ({npc:,} per class) on {gpu}; arms {arms}")
    p = Pilot(cfg, model, data, obs, all_obs.reset_index(), arrays, device,
              np.random.default_rng([seed, 0]))
    rec = Recorder(p, out)
    rec.add("baseline", "none", "baseline", p.base, {0: 0.0, 1: 0.0})
    _, _, f0 = p.run_l4(None, collect=True)
    rec.add_checks("baseline", "none", "baseline",
                   p.checks(f0, ["*"], extra=["tau32|mass", "tau32|mass,multiplicity"]))
    log("baseline: " + ", ".join(f"{k} {v:.3f}" for k, v in p.base_out.items()
                                 if k.startswith("rho")))
    rec.flush()
    timing.append({"step": "setup + baseline", "seconds": time.time() - t0})

    sae4, _ = load_sae(sae_run_dir("L4") / "sae.pt", device=device)
    sae4.eval()

    def site_tables(site):
        q = load_qualifying(site).set_index("latent")
        sae, _ = load_sae(sae_run_dir(site) / "sae.pt", device=device)
        sae.eval()
        q = q.reindex(range(sae.W_dec.shape[1]))
        freq = q["freq"].fillna(0).to_numpy()
        strength = (q["energy"].fillna(0) / q["freq"].where(q["freq"] > 0)).fillna(0).to_numpy()
        return sae, q, freq, strength

    S = {k: arrays[f"{k}__cov"].astype(np.float64) for k in ("top", "qcd", "pooled")}
    MU = {k: arrays[f"{k}__mean"].astype(np.float64) for k in ("top", "qcd", "pooled")}

    def stats_for(kind, make_P):
        """(P, μ) per class (per_class) or one for all jets (pooled / top / qcd)."""
        if kind == "per_class":
            return {1: (make_P("top"), MU["top"]), 0: (make_P("qcd"), MU["qcd"])}
        return {None: (make_P(kind), MU[kind])}

    def run_leace_family(arm, variant, kind, cross_of, n_ctrl, arng, erased, extra=()):
        tgt = affine_delta(stats_for(kind, lambda pop: leace_matrix(S[pop], cross_of(pop))),
                           device)
        lg, size, feats = p.run_l4(tgt, collect=True)
        rec.add(arm, variant, "target", lg, size)
        rec.add_checks(arm, variant, "target", p.checks(feats, erased, extra))
        for i in range(n_ctrl):
            h = unit_sphere(128, arng)
            rnd = affine_delta(stats_for(kind, lambda pop, h=h: whitened_random_eraser(S[pop], h)),
                               device)
            collect = i < cfg["checks"]["n_control_checks"]
            lg, size, feats = p.run_l4(matched_delta(tgt, rnd), collect=collect)
            rec.add(arm, variant, "control", lg, size, family="random_leace_size_matched",
                    desc=f"control{i + 1}")
            if collect:
                rec.add_checks(arm, variant, f"control{i + 1}", p.checks(feats, erased, extra),
                               family="random_leace_size_matched")
        o = rec.runs[-n_ctrl - 1] if n_ctrl else rec.runs[-1]
        log(f"  {arm}/{variant}: Δabs top {o['dabs_top']:.3f} qcd {o['dabs_qcd']:.3f}; "
            f"shrink τ32(top) {o['shrink_tau32_top']:+.3f} mass(qcd) {o['shrink_mass_qcd']:+.3f}")

    for arm in arms:
        ta = time.time()
        arng = np.random.default_rng([seed, ARM_SEED[arm]])
        log(f"arm {arm}")
        if arm == "single":
            for site, lat in cfg["single"]["targets"]:
                sae, q, freq, strength = site_tables(site)
                ctrl = matched_controls(freq, [lat], cap(cfg["single"]["n_controls"]), arng,
                                        strength=strength)[0]
                v = f"{site}#{lat}"
                for role, j in [("target", lat)] + [("control", int(c)) for c in ctrl]:
                    if site == "L4":
                        lg, size, _ = p.run_l4(sae_delta(sae, [j]))
                    else:
                        lg, size = p.run_full(site, edit_intervention(sae, [j], "zero")), {}
                    rec.add(arm, v, role, lg, size, family="rate_strength_matched" if
                            role == "control" else "", desc=f"latent {j}", latents=str(j),
                            freq=float(freq[j]), strength=float(strength[j]))
                t = [r for r in rec.runs if r["variant"] == v and r["role"] == "target"][0]
                log(f"  {v}: Δabs top {t['dabs_top']:.4f} qcd {t['dabs_qcd']:.4f} "
                    f"({len(ctrl)} controls)")
                rec.flush()
        elif arm == "group":
            sae, q, freq, strength = site_tables("L4")
            g = [int(x) for x in cfg["group"]["latents"]]
            ctrl = control_groups(freq, g, cap(cfg["group"]["n_controls"]), arng,
                                  strength=strength)
            v = "L4 " + " ".join(f"#{x}" for x in g)
            for i, ls in enumerate([g] + [list(map(int, c)) for c in ctrl]):
                role = "target" if i == 0 else "control"
                lg, size, feats = p.run_l4(sae_delta(sae, ls), collect=(i == 0))
                rec.add(arm, v, role, lg, size, family="" if i == 0 else "rate_strength_matched",
                        desc=" ".join(map(str, ls)), latents=" ".join(map(str, ls)),
                        freq=float(freq[ls].mean()), strength=float(strength[ls].mean()))
                if i == 0:
                    rec.add_checks(arm, v, "target", p.checks(feats, ["tau32"]))
        elif arm == "leace":
            lc = cfg["leace"]
            for var in lc["variants"]:
                prop, kind = var["prop"], var["stats"]
                run_leace_family(arm, f"{prop} {kind}", kind,
                                 lambda pop, prop=prop: arrays[f"{pop}__{prop}__z__particle_cross"],
                                 cap(lc["n_controls"]), arng, [prop])
                rec.flush()
        elif arm == "conditional":
            cc = cfg["conditional"]
            for var in cc["variants"]:
                prop, given = var["prop"], list(var["given"])
                key = f"{prop}|" + ",".join(given)

                def cross_of(pop, prop=prop, given=given):
                    return residual_cross(arrays, pop, prop, given,
                                          p.class_corr[(pop, tuple(given))])

                run_leace_family(arm, key + " per_class", "per_class", cross_of,
                                 cap(cc["n_controls"]), arng, [key, prop])
                rec.flush()
        elif arm == "ridge":
            rc = cfg["ridge"]
            mu_p = MU["pooled"]
            for prop, cname in rc["targets"]:
                c = CLS[cname]
                trc = p.tr[c]
                w = ridge_direction(f0["mean"][trc], normal_scores(obs[prop].to_numpy()[trc]),
                                    rc["alpha"])
                dirs = [("ridge", w)]
                if rc.get("pattern_contrast"):
                    dirs.append(("pattern", pattern_direction(arrays, cname, prop)))
                for name, u in dirs:
                    v = f"{name} {prop} {cname}"
                    share = float(u @ S["pooled"] @ u / np.trace(S["pooled"]))
                    tgt = affine_delta({None: (np.outer(u, u), mu_p)}, device)
                    lg, size, feats = p.run_l4(tgt, collect=True)
                    rec.add(arm, v, "target", lg, size, desc=f"variance share {share:.5f}",
                            var_share=share)
                    rec.add_checks(arm, v, "target", p.checks(feats, [prop]))
                    for i in range(cap(rc["n_controls"])):
                        r = unit_sphere(128, arng)
                        rnd = affine_delta({None: (np.outer(r, r), mu_p)}, device)
                        lg, size, _ = p.run_l4(matched_delta(tgt, rnd))
                        rec.add(arm, v, "control", lg, size, family="random_dir_size_matched",
                                desc=f"control{i + 1}")
                    t = [x for x in rec.runs if x["variant"] == v and x["role"] == "target"][0]
                    log(f"  {v}: share {share:.5f}; Δabs top {t['dabs_top']:.4f} "
                        f"qcd {t['dabs_qcd']:.4f}")
                rec.flush()
        elif arm == "span":
            sc = cfg["span"]
            sae, q, freq, strength = site_tables("L4")
            W = sae.W_dec.detach().cpu().numpy().astype(np.float64)
            mu_p = MU["pooled"]
            G = fs4_groups("L4", config=cfg["inputs"]).query("dictionary == 'sae'")

            def span_run(variant, role, B, family="", desc="", checks=None, arm=arm, mu_p=mu_p):
                tgt = affine_delta({None: (B @ B.T, mu_p)}, device)
                lg, size, feats = p.run_l4(tgt, collect=checks is not None)
                rec.add(arm, variant, role, lg, size, family=family, desc=desc, rank=B.shape[1],
                        var_share=float(np.trace(B.T @ S["pooled"] @ B) / np.trace(S["pooled"])))
                if checks is not None:
                    rec.add_checks(arm, variant, role, p.checks(feats, checks), family=family)

            lam, V = np.linalg.eigh(S["pooled"])
            ranks = set()
            for prop, cname in sc["targets"]:
                row = G[(G.quantity == prop) & (G.population == cname)].iloc[0]
                lat = [int(x) for x in row.latents.split()]
                B = orth_basis(W, lat)
                ranks.add(B.shape[1])
                v = f"fs4 {prop} {cname}"
                span_run(v, "target", B, desc=" ".join(map(str, lat)), checks=[prop])
                for ls in control_groups(freq, lat, cap(sc["n_sae_groups"]), arng,
                                         strength=strength):
                    span_run(v, "control", orth_basis(W, ls), family="sae_group_rate_matched",
                             desc=" ".join(map(str, ls)))
                log(f"  {v}: latents {lat}")
                rec.flush()
            for r in sorted(ranks):
                span_run("shared", "comparison", V[:, ::-1][:, :r], desc=f"pca_top{r}",
                         checks=["tau32", "mass"])
                for i in range(cap(sc["n_random"])):
                    span_run("shared", "control", haar_basis(128, r, arng),
                             family=f"random_span_rank{r}", desc=f"random{i + 1}")
        elif arm == "scan":
            sae, q, freq, strength = site_tables("L4")
            alive = np.flatnonzero(freq > 0)
            if args.scan_limit:
                alive = alive[:args.scan_limit]
            scan = []
            for j in alive:
                lg, size, _ = p.run_l4(sae_delta(sae, [int(j)]))
                scan.append({"latent": int(j), "freq": float(freq[j]),
                             **p.outcomes(lg, size)})
            Sx = pd.DataFrame(scan)
            Sx["dabs_mean"] = (Sx.dabs_top + Sx.dabs_qcd) / 2
            Sx = Sx.sort_values("dabs_mean", ascending=False)
            Sx.to_csv(out / "scan.csv", index=False, float_format="%.6g")
            top = [int(x) for x in Sx.head(cfg["scan"]["n_top"]).latent]
            # what the top latents respond to: Spearman of the jet-mean activation with every
            # jet property, within each class (pilot jets)
            lat = torch.as_tensor(np.array(top), device=device)
            jm = np.zeros((p.n, len(top)))
            fires = np.zeros((p.n, len(top)), bool)
            with torch.no_grad():
                for b in p.batches:
                    z = sae.encode(b["act"][b["mask"]])[:, lat]
                    s = torch.zeros(len(b["idx"]), len(top), device=device).index_add_(
                        0, b["jet"], z)
                    rows_b = b["idx"].cpu().numpy()
                    jm[rows_b] = (s / b["counts"][:, None]).cpu().numpy()
                    fires[rows_b] = (s > 0).cpu().numpy()
            props = [c for c in obs.columns if c not in ("jet_id", "label", "jet_pt")]
            desc = []
            for i, j in enumerate(top):
                d = {"latent": int(j), "rank": i + 1, "freq": float(freq[j]),
                     "qualifies": q.loc[j, "qualifies"] is True or q.loc[j, "qualifies"] == True,  # noqa: E712
                     "dec_cos_s1": q.loc[j, "dec_cos_s1"], "dec_cos_s2": q.loc[j, "dec_cos_s2"],
                     **{k: Sx.set_index("latent").loc[j, k] for k in
                        ("dmean_top", "dabs_top", "dmean_qcd", "dabs_qcd", "d_auc")}}
                for cname, c in CLS.items():
                    m = p.label == c
                    d[f"jets_firing_{cname}"] = float(fires[m, i].mean())
                    rho = {pr: spearman_with_ranks(jm[m, i], rankdata(obs[pr].to_numpy()[m]))
                           for pr in props}
                    best = sorted(rho, key=lambda k: -abs(rho[k]))[:3]
                    d[f"best_{cname}"] = "; ".join(f"{k} {rho[k]:+.2f}" for k in best)
                desc.append(d)
            pd.DataFrame(desc).to_csv(out / "scan_top.csv", index=False, float_format="%.4g")
            log(f"  scanned {len(alive)} latents; top: {list(top)}")
        rec.flush()
        timing.append({"step": arm, "seconds": time.time() - ta})
        log(f"arm {arm} done ({time.time() - ta:.0f} s)")
        pd.DataFrame(timing).to_csv(out / "timing.csv", index=False, float_format="%.1f")

    R = pd.DataFrame(rec.runs)
    summarize(R).to_csv(out / "summary.csv", index=False, float_format="%.5g")
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
