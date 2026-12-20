"""B2: which L4 directions does the tagger's score depend on most? (active-subspace method;
plan approved Dec 2, 2026). Discovery only: half A selects (gradients, matrices, directions),
half B evaluates (erasures, regressions on the 18 observables).

Steps (configs/bottomup/b2.yaml):
  grads     on half A: g = ∂score/∂(particle L4 activation) through ParT.head; matrices per
            population (top, qcd, pooled): per-particle (each particle equal / each jet equal),
            jet-summed, raw and natural scale (Σ^{1/2} C Σ^{1/2}); spectra, the k rule (≥ 90% of
            the trace, at most 8), Poisson bootstrap stability; alignment with the frozen
            discovery inputs (pattern / LEACE / ridge directions, fs4 spans) and the half-A PCA
  erase     on half B: remove each primary direction and the top-k span from every particle
            (Freeze 3 centering: every particle to the pooled discovery mean along it); 1,000
            random directions / subspaces, each jet's change size-matched; secondary: the top-k
            span with per-jet-mean centering, and the top raw direction
  regress   on half B: each primary direction's per-jet projection (mean, max over particles)
            regressed on the 18 observables (gradient boosting, 50/50 held-out split); leftover
            correlations with jet p_T, the score and every L4 SAE latent's jet-mean activation
  random    the random-weight ParT on half A: matrices, spectra, k, bootstrap, alignment with
            its own pattern directions (half A), PCA and fs4 spans

Usage: python scripts/b2_active_subspace.py --config configs/bottomup/b2.yaml [--run-id ID]
           [--steps grads erase regress random] [--n-jets N --max-controls N --n-boot N]  (smoke)
Outputs: results/bottomup/<part_run>/discovery/b2/<run-id>/. Tables: scripts/b2_report.py.
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B2")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from jetsae.active_subspace import (  # noqa: E402
    POPS,
    MomentAccumulator,
    bootstrap_stability,
    directions,
    head_gradients,
    n_directions,
    orthonormal,
    principal_cosines,
    share_of_spread,
)
from jetsae.analysis_data import sae_run_dir  # noqa: E402
from jetsae.bottomup import OBSERVABLES, explain_by_observables, load_half  # noqa: E402
from jetsae.forward import load_part, run_forward, set_fp32_precision  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.rq3 import affine_delta, haar_basis, matched_delta, residual_cross, unit_sphere  # noqa: E402
from jetsae.rq3_freeze3 import Harness  # noqa: E402
from jetsae.rq3_inputs import fs4_groups, leace_matrix, load_patterns  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402
from jetsae.train import Tensors  # noqa: E402

STEPS = ["grads", "erase", "regress", "random"]
SCALES = ("natural", "raw")
MATS = ("Cp", "Cjeq", "Cjs")
CLASS_POPS = ("top", "qcd")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tokens_of(act, mask, label_b):
    """Real tokens of a batch: X [T, d], jet index [T], token class [T]."""
    counts = mask.sum(1)
    jet = torch.repeat_interleave(torch.arange(mask.shape[0], device=mask.device), counts)
    return act[mask], jet, label_b[jet]


def gradient_pass(model, data, bs, n_boot, seed, device, prop_values=None):
    """One pass over the jets: moments (with bootstrap weights) and, if prop_values is given
    ({name: per-jet values standardized within class}), per-class particle cross-covariances
    with those properties (for the random ParT's own pattern directions). Returns
    (accumulator, cross {pop: {prop: [d]}}, max |head − forward|)."""
    acc = MomentAccumulator(128, n_boot, device, seed)
    xs = {p: {k: torch.zeros(128, dtype=torch.float64, device=device) for k in (prop_values or {})}
          for p in CLASS_POPS}
    ys = {p: {k: 0.0 for k in (prop_values or {})} for p in CLASS_POPS}
    xsum = {p: torch.zeros(128, dtype=torch.float64, device=device) for p in CLASS_POPS}
    ntok = {p: 0 for p in CLASS_POPS}
    max_diff = 0.0
    pv = {k: torch.as_tensor(v, dtype=torch.float64, device=device)
          for k, v in (prop_values or {}).items()}
    for b in run_forward(model, data, bs, capture=("L4",)):
        act, mask = b.acts["L4"], b.mask
        g, s = head_gradients(model, act, mask)
        max_diff = max(max_diff, float((s - b.logit).abs().max()))
        lab = data.label[b.idx]
        X, jet, cls = tokens_of(act, mask, lab)
        acc.add(g[mask], X, jet, cls, len(b.idx), lab)
        if prop_values:
            for p, c in (("top", 1), ("qcd", 0)):
                t = cls == c
                Xt = X[t].double()
                xsum[p] += Xt.sum(0)
                ntok[p] += int(t.sum())
                for k, v in pv.items():
                    y = v[b.idx][jet[t]]
                    xs[p][k] += (Xt * y[:, None]).sum(0)
                    ys[p][k] += float(y.sum())
    cross = {}
    if prop_values:
        for p in CLASS_POPS:
            mx = xsum[p] / ntok[p]
            cross[p] = {k: (xs[p][k] / ntok[p] - mx * ys[p][k] / ntok[p]).cpu().numpy()
                        for k in pv}
    return acc, cross, max_diff


def analyse_matrices(acc, mcfg, n_saved, out: Path, tag: str):
    """Spectra, k, directions, bootstrap stability for every variant. Returns
    {(scale, mat, pop): dict(evals, V, k, Sigma, mean)} for the full data."""
    res, spec_rows, stab_rows = {}, [], []
    for pop in POPS:
        M = acc.matrices(pop)
        for mat in MATS:
            for scale in SCALES:
                Sig = M["Sigma"][0] if scale == "natural" else None
                lam, V = directions(M[mat][0], Sig)
                k = n_directions(lam, **mcfg["k_rule"])
                res[(scale, mat, pop)] = {"evals": lam, "V": V, "k": k, "Sigma": M["Sigma"][0],
                                          "mean": M["mean"][0]}
                tr = lam.clip(0).sum()
                boot_l, boot_V = [], []
                for bi in range(1, M[mat].shape[0]):
                    lb, Vb = directions(M[mat][bi],
                                        M["Sigma"][bi] if scale == "natural" else None)
                    boot_l.append(lb)
                    boot_V.append(Vb)
                for i in range(min(n_saved, len(lam))):
                    bl = np.array([x[i] / x.clip(0).sum() for x in boot_l]) if boot_l else []
                    spec_rows.append({"model": tag, "scale": scale, "matrix": mat, "pop": pop,
                                      "i": i + 1, "eigenvalue": lam[i], "share": lam[i] / tr,
                                      "cum_share": lam[:i + 1].clip(0).sum() / tr,
                                      "share_boot_q05": np.percentile(bl, 5) if len(bl) else np.nan,
                                      "share_boot_q95":
                                          np.percentile(bl, 95) if len(bl) else np.nan,
                                      "k_rule": k,
                                      "spread_share": share_of_spread(V[:, i:i + 1],
                                                                      M["Sigma"][0])})
                if boot_V:
                    st = bootstrap_stability(V, boot_V, k)
                    sc = st["subspace_cos"]
                    stab_rows.append({"model": tag, "scale": scale, "matrix": mat, "pop": pop,
                                      "direction": "span", "k": k, "n_boot": len(boot_V),
                                      "min_cos_median": float(np.median(sc.min(1))),
                                      "min_cos_q05": float(np.percentile(sc.min(1), 5)),
                                      "mean_cos_median": float(np.median(sc.mean(1)))})
                    for i in range(k):
                        stab_rows.append({"model": tag, "scale": scale, "matrix": mat,
                                          "pop": pop, "direction": i + 1, "k": k,
                                          "n_boot": len(boot_V),
                                          "same_index_cos_median":
                                              float(np.median(st["same_index_cos"][:, i])),
                                          "same_index_cos_q05":
                                              float(np.percentile(st["same_index_cos"][:, i], 5)),
                                          "best_match_cos_median":
                                              float(np.median(st["best_match_cos"][:, i])),
                                          "best_match_cos_q05":
                                              float(np.percentile(st["best_match_cos"][:, i], 5))})
    pd.DataFrame(spec_rows).to_csv(out / "spectra.csv", index=False, float_format="%.6g")
    pd.DataFrame(stab_rows).to_csv(out / "stability.csv", index=False, float_format="%.5g")
    np.savez_compressed(out / "directions.npz", **{
        f"{s}__{m}__{p}": r["V"][:, :n_saved].astype(np.float32)
        for (s, m, p), r in res.items()}, **{f"evals__{s}__{m}__{p}": r["evals"]
                                              for (s, m, p), r in res.items()},
        **{f"sigma__{p}": res[("raw", "Cp", p)]["Sigma"] for p in POPS},
        **{f"mean__{p}": res[("raw", "Cp", p)]["mean"] for p in POPS})
    return res


def alignment(res, targets_1d: dict, targets_span: dict, out: Path, tag: str, primary):
    """|cos| of each of a variant's top-k directions with every 1-D target; norm fraction of
    each direction inside every span target; principal cosines of the top-k span with every
    span target (and with each 1-D target)."""
    rows = []
    for (scale, mat, pop), r in res.items():
        V, k = r["V"], r["k"]
        is_primary = (scale, mat) == (primary["scale"], primary["matrix"])
        spans = {**targets_span, **{f"pca_top{k}:{pop}": r["pca"][:, :k]}}
        for i in range(k):
            v = V[:, i]
            for name, u in targets_1d.items():
                rows.append({"model": tag, "scale": scale, "matrix": mat, "pop": pop,
                             "primary": is_primary, "direction": i + 1, "target": name,
                             "measure": "abs_cos", "value": abs(float(v @ u))})
            for name, B in spans.items():
                Q = orthonormal(B)
                rows.append({"model": tag, "scale": scale, "matrix": mat, "pop": pop,
                             "primary": is_primary, "direction": i + 1, "target": name,
                             "measure": "norm_frac_in_span", "value":
                                 float(np.linalg.norm(Q.T @ v))})
        Vk = V[:, :k]
        for name, B in {**spans, **{n: u[:, None] for n, u in targets_1d.items()}}.items():
            pc = principal_cosines(Vk, B)
            rows.append({"model": tag, "scale": scale, "matrix": mat, "pop": pop,
                         "primary": is_primary, "direction": "span", "target": name,
                         "measure": "principal_cos", "value": " ".join(f"{x:.4f}" for x in pc)})
    pd.DataFrame(rows).to_csv(out / "alignment.csv", index=False, float_format="%.5g")


def add_pca(res):
    for r in res.values():
        lam, V = np.linalg.eigh(r["Sigma"])
        r["pca"] = V[:, ::-1]


def frozen_targets(arrays, frozen, cfg):
    """1-D targets (unit vectors) and span targets from the frozen discovery inputs."""
    t1 = {}
    for pop in CLASS_POPS:
        for prop in OBSERVABLES:
            c = arrays[f"{pop}__{prop}__z__particle_cross"].astype(np.float64)
            t1[f"pattern:{prop}:{pop}"] = c / np.linalg.norm(c)
    S = {p: arrays[f"{p}__cov"].astype(np.float64) for p in CLASS_POPS}

    def readout(P):        # row space of a rank-1 LEACE matrix = Σ⁻¹ × cross-covariance
        v = np.linalg.svd(P)[2][0]
        return v / np.linalg.norm(v)

    t1["leace_readout:P1:tau32:top"] = readout(leace_matrix(
        S["top"], arrays["top__tau32__z__particle_cross"]))
    rc = residual_cross(arrays, "top", "tau32", ["mass", "multiplicity"],
                        frozen["resid__top__corr"])
    t1["pattern:tau32|mass,multiplicity:top"] = rc / np.linalg.norm(rc)
    t1["leace_readout:P2:tau32|mass,multiplicity:top"] = readout(leace_matrix(S["top"], rc))
    for pop in CLASS_POPS:
        t1[f"leace_readout:P3:mass:{pop}"] = readout(leace_matrix(
            S[pop], arrays[f"{pop}__mass__z__particle_cross"]))
    for key in ("tau32__top", "mass__qcd"):
        r = frozen[f"ridge__{key}"]
        t1["ridge:" + key.replace("__", ":")] = r / np.linalg.norm(r)
    return t1, S


def fs4_spans(G: pd.DataFrame, W: np.ndarray) -> dict:
    from jetsae.groups import orth_basis

    return {f"fs4:{r.quantity}:{r.population}": orth_basis(W, [int(x) for x in r.latents.split()])
            for r in G.itertuples()}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--n-jets", type=int, default=None, help="CPU smoke: first N discovery jets")
    ap.add_argument("--max-controls", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "b2" / run_id
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32 = set_fp32_precision()
    cap = (lambda n: min(n, args.max_controls)) if args.max_controls else (lambda n: n)
    mc = cfg["matrices"]
    n_boot = args.n_boot if args.n_boot is not None else mc["n_boot"]
    n_boot_r = args.n_boot if args.n_boot is not None else mc["n_boot_random"]
    t0, timing = time.time(), []

    fi = cfg["frozen_inputs"]
    if sha256(fi["file"]) != fi["sha256"]:
        raise ValueError(f"{fi['file']}: sha256 mismatch")
    frozen = dict(np.load(fi["file"]))
    arrays = load_patterns("L4", config=cfg["inputs"])
    G4 = fs4_groups("L4", config=cfg["inputs"]).query("dictionary == 'sae'")
    model, part_info = load_part(cfg["part_run"], device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    W4 = None
    sae4 = None
    sae4, _ = load_sae(sae_run_dir("L4") / "sae.pt", device=device)
    sae4.eval()
    W4 = sae4.W_dec.detach().cpu().numpy().astype(np.float64)

    A = load_half("A", cfg["props"], n_jets=args.n_jets)
    B = load_half("B", cfg["props"], n_jets=args.n_jets)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    write_run_info(out, args.config, label="B2 (discovery)", split="discovery",
                   part=part_info, device=str(device), gpu=gpu, forward=fp32,
                   half_a=A.info, half_b=B.info, steps=args.steps, n_boot=n_boot,
                   max_controls=args.max_controls, smoke_n_jets=args.n_jets,
                   frozen_inputs={fi["file"]: fi["sha256"]})
    log(f"B2 on {gpu}: half A {A.info['n_jets']:,} jets (hash checked: "
        f"{A.info['half_a_hash_checked']}), half B {B.info['n_jets']:,} jets; steps {args.steps}")

    primary = mc["primary"]
    res = None
    if "grads" in args.steps or "erase" in args.steps or "regress" in args.steps:
        ta = time.time()
        dA = Tensors.from_arrays(A.jets, device)
        acc, _, md = gradient_pass(model, dA, cfg["batch_size"], n_boot, seed, device)
        del dA
        log(f"half-A gradients: head vs forward max |diff| {md:.2e}")
        if md > 1e-3:
            raise RuntimeError(f"head score differs from the forward score by {md}")
        res = analyse_matrices(acc, mc, mc["n_saved"], out, "part_seed0")
        add_pca(res)
        t1, _ = frozen_targets(arrays, frozen, cfg)
        alignment(res, t1, fs4_spans(G4, W4), out, "part_seed0", primary)
        ks = pd.DataFrame([{"scale": s, "matrix": m, "pop": p, "k": r["k"]}
                           for (s, m, p), r in res.items()])
        ks.to_csv(out / "k.csv", index=False)
        log("k (natural, Cp): " + ", ".join(f"{p} {res[('natural', 'Cp', p)]['k']}" for p in POPS))
        timing.append({"step": "grads", "seconds": time.time() - ta})
        del acc

    if ("erase" in args.steps or "regress" in args.steps) and res is not None:
        ta = time.time()
        dB = Tensors.from_arrays(B.jets, device)
        mu_p = arrays["pooled__mean"].astype(np.float64)
        h = Harness(cfg, model, dB, B.obs, {}, {"L4": mu_p}, {}, device,
                    np.random.default_rng([seed, 0]))
        log(f"half-B harness: head vs forward {h.max_head_diff:.1e}; baseline "
            + ", ".join(f"{k} {v:.3f}" for k, v in h.base_out.items() if k.startswith("rho")))
        prim = {c: res[(primary["scale"], primary["matrix"], c)] for c in CLASS_POPS}

        if "erase" in args.steps:
            ec = cfg["erasure"]
            runs = []
            rng = np.random.default_rng([seed, 2])

            def add(arm, rid, role, lg, size, **extra):
                runs.append({"arm": arm, "id": rid, "role": role, **extra,
                             **h.outcomes(lg, size)})

            def proj_delta(Bm, center="pooled"):
                P = Bm @ Bm.T
                if center == "pooled":
                    return affine_delta({None: (P, mu_p)}, device)
                Pt = torch.as_tensor(P, dtype=torch.float32, device=device)

                def f(X, cls, jet, nj):
                    s = torch.zeros(nj, X.shape[1], device=X.device).index_add_(0, jet, X)
                    n = torch.zeros(nj, device=X.device).index_add_(
                        0, jet, torch.ones(len(jet), device=X.device))
                    return -(X - (s / n[:, None])[jet]) @ Pt.T
                return f

            def run_target(arm, rid, Bm, n_ctrl, center="pooled", **extra):
                tgt = proj_delta(Bm, center)
                lg, size, _ = h.run_l4(tgt)
                add(arm, rid, "target", lg, size, rank=Bm.shape[1], center=center, **extra)
                for _ in range(n_ctrl):
                    R = (unit_sphere(128, rng)[:, None] if Bm.shape[1] == 1
                         else haar_basis(128, Bm.shape[1], rng))
                    lg, size, _ = h.run_l4(matched_delta(tgt, proj_delta(R, center)))
                    add(arm, rid, "control", lg, size, rank=Bm.shape[1], center=center)
                log(f"  {rid}: {n_ctrl} controls")
                pd.DataFrame(runs).to_csv(out / "runs.csv.gz", index=False, float_format="%.6g")

            for c in CLASS_POPS:
                r = prim[c]
                k = r["k"]
                for i in range(k):
                    run_target("direction", f"{c}-d{i + 1}", r["V"][:, i:i + 1],
                               cap(ec["n_controls"]), pop=c,
                               spread=share_of_spread(r["V"][:, i:i + 1], r["Sigma"]))
                Bk = orthonormal(r["V"][:, :k])
                if k > 1:
                    run_target("span", f"{c}-top{k}", Bk, cap(ec["n_controls"]), pop=c,
                               spread=share_of_spread(Bk, r["Sigma"]))
                run_target("span_perjet", f"{c}-top{k}-perjet", Bk, cap(ec["n_controls_perjet"]),
                           center="perjet", pop=c)
                raw = res[("raw", primary["matrix"], c)]
                run_target("raw", f"{c}-raw-d1", raw["V"][:, :1], cap(ec["n_controls_raw"]),
                           pop=c, spread=share_of_spread(raw["V"][:, :1], r["Sigma"]))
                for name, Bm in {f"{c}-pca{k}": r["pca"][:, :k],
                                 "pattern-tau32-top" if c == "top" else "pattern-mass-qcd":
                                     None}.items():
                    if Bm is None:
                        prop = "tau32" if c == "top" else "mass"
                        u = arrays[f"{c}__{prop}__z__particle_cross"].astype(np.float64)
                        Bm = (u / np.linalg.norm(u))[:, None]
                    run_target("reference", name, Bm, 0, pop=c)
            timing.append({"step": "erase", "seconds": time.time() - ta})

        if "regress" in args.steps:
            ta = time.time()
            Vs = {f"{c}-d{i + 1}": prim[c]["V"][:, i] for c in CLASS_POPS
                  for i in range(prim[c]["k"])}
            Vt = torch.as_tensor(np.stack(list(Vs.values()), 1), dtype=torch.float32,
                                 device=device)
            n = h.n
            pm = np.zeros((n, Vt.shape[1]))
            px = np.zeros((n, Vt.shape[1]))
            lat = np.zeros((n, sae4.W_dec.shape[1]), np.float32) if cfg["regression"][
                "leftover_latents"] else None
            with torch.no_grad():
                for bt in h.batches:
                    X = bt["act"][bt["mask"]]
                    pr = X @ Vt
                    nj = len(bt["idx"])
                    cnt = bt["counts"].float()[:, None]
                    s = torch.zeros(nj, Vt.shape[1], device=device).index_add_(0, bt["jet"], pr)
                    mx = torch.full((nj, Vt.shape[1]), -torch.inf, device=device).index_reduce_(
                        0, bt["jet"], pr, "amax")
                    rows = bt["idx"].cpu().numpy()
                    pm[rows] = (s / cnt).cpu().numpy()
                    px[rows] = mx.cpu().numpy()
                    if lat is not None:
                        z = sae4.encode(X)
                        lat[rows] = (torch.zeros(nj, z.shape[1], device=device).index_add_(
                            0, bt["jet"], z) / cnt).cpu().numpy()
            targets = {}
            for j, name in enumerate(Vs):
                targets[f"{name}:mean"] = pm[:, j]
                targets[f"{name}:max"] = px[:, j]
            extra = {"jet_pt": B.obs["jet_pt"].to_numpy(), "score": h.base.astype(np.float64)}
            for j, name in enumerate(Vs):
                extra[f"proj:{name}:mean"] = pm[:, j]
            if lat is not None:
                alive = np.flatnonzero(lat.std(0) > 0)
                for j in alive:
                    extra[f"L4#{j}"] = lat[:, j]
            tab = explain_by_observables(targets, B.obs, h.label, cfg["regression"]["seed"],
                                         extra=extra, n_top_leftover=6)
            keep = [c for c in tab.columns if not c.startswith("leftover_rho[L4#")]
            tab[keep].to_csv(out / "regress.csv", index=False, float_format="%.4g")
            timing.append({"step": "regress", "seconds": time.time() - ta})
            log(f"  regressions: {len(tab)} rows")
        del h, dB

    if "random" in args.steps:
        ta = time.time()
        try:
            rmodel, rinfo = load_part(cfg["random_part_run"], which=cfg["random_part_which"],
                                      device=device)
        except FileNotFoundError as e:
            if args.n_jets:
                log(f"random ParT not available locally ({e}); skipped in the smoke run")
                rmodel = None
            else:
                raise
        if rmodel is not None:
            for p in rmodel.parameters():
                p.requires_grad_(False)
            ro = out / "random_part"
            ro.mkdir(exist_ok=True)
            dA = Tensors.from_arrays(A.jets, device)
            lab = np.asarray(A.jets.label)
            pv = {}
            for prop in OBSERVABLES:
                v = A.obs[prop].to_numpy(np.float64)
                z = np.zeros_like(v)
                for c in (0, 1):
                    m = (lab == c) & np.isfinite(v)
                    z[m] = (v[m] - v[m].mean()) / v[m].std()
                pv[prop] = z
            racc, cross, md = gradient_pass(rmodel, dA, cfg["batch_size"], n_boot_r, seed + 1,
                                            device, prop_values=pv)
            rres = analyse_matrices(racc, mc, mc["n_saved"], ro, "part_random_s0")
            add_pca(rres)
            t1 = {f"pattern:{k}:{p}": v / np.linalg.norm(v) for p, d in cross.items()
                  for k, v in d.items() if np.linalg.norm(v) > 0}
            Gr = pd.read_csv(cfg["random_fs4"]).query(
                "part_run == 'part_random_s0' and site == 'L4' and dictionary == 'sae'")
            from jetsae.analysis_data import codes_root_of
            rs4, _ = load_sae(sae_run_dir("L4", codes_root_of(
                {"codes_subdir": "codes/control/part_random_s0"})) / "sae.pt")
            alignment(rres, t1, fs4_spans(Gr, rs4.W_dec.detach().numpy().astype(np.float64)),
                      ro, "part_random_s0", primary)
            pd.DataFrame([{"scale": s, "matrix": m, "pop": p, "k": r["k"]}
                          for (s, m, p), r in rres.items()]).to_csv(ro / "k.csv", index=False)
            write_run_info(ro, args.config, label="B2 random-weight ParT", part=rinfo,
                           head_vs_forward=md)
            log("random ParT: k (natural, Cp) " + ", ".join(
                f"{p} {rres[('natural', 'Cp', p)]['k']}" for p in POPS))
        timing.append({"step": "random", "seconds": time.time() - ta})

    pd.DataFrame(timing).to_csv(out / "timing.csv", index=False, float_format="%.1f")
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
