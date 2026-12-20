"""B3: energy-flow (EFP) search on what the 18 observables miss (discovery only).

Task B3 of docs/planning/guide-josh.md with its "Update, Dec 7". Following Faucett, Thaler &
Whiteson (arXiv 2010.11998): find pairs of jets that ParT orders differently from a surrogate
built on the 18 observables, add the EFP that orders most of those pairs like ParT, refit the
surrogate, and repeat.

Steps:
  efp     compute the EFP sets of the config for every discovery jet (raw particles, padding
          masked) and save them to $JETSAE_DATA/<efp.out> (not in git) with a catalogue
  search  greedy search per target (toptop = pairs of two top jets, main; topqcd = second)
          and seed; selection on half A (out-of-fold surrogates), every number on half B;
          controls (random EFP, all EFPs at once, a neural-network surrogate), the
          "is it new?" test, the heavy-QCD check and a bootstrap of half-B jets
  mlpcheck  the neural-network surrogate with the main search's EFPs against random EFP sets,
            over several seeds (reads the search's rounds.csv in the same run directory)

Usage: python scripts/b3_efp.py --config configs/bottomup/b3.yaml --steps efp,search
           [--run-id ID] [--n-jets N]
Outputs: results/bottomup/<part_run>/discovery/b3/<run-id>/ (small CSV/JSON tables).
"""

from __future__ import annotations

from jetsae.guard import check_analysis, declare_analysis

declare_analysis("B3")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jetsae import paths  # noqa: E402
from jetsae.analysis_data import load_analysis_jets, load_jet_observables  # noqa: E402
from jetsae.b1 import auc, fit_predict, make_model, predict  # noqa: E402
from jetsae.b3 import (  # noqa: E402
    agreement,
    candidate_scores,
    compute_efps,
    draw_pairs,
    efp_catalogue,
    log_floor,
    misordered,
    particles_epxpypz,
    poisson_weights,
    spec_from_cfg,
    weighted_r2,
)
from jetsae.bottomup import HALF_A_SHA256, OBSERVABLES, jet_hash  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402

TARGET_ID = {"toptop": 0, "topqcd": 1}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── step efp ───────────────────────────────────────────────────────────────────────────


def step_efp(cfg: dict, out: Path, n_jets: int | None) -> dict:
    check_analysis("B3", "discovery")
    t0 = time.time()
    jets = load_analysis_jets("discovery", n_jets=n_jets)
    log(f"loaded {len(jets)} discovery jets in {time.time() - t0:.0f} s")
    events = particles_epxpypz(jets.vectors, jets.mask)
    n_part = np.array([len(e) for e in events])
    frames, cats, timing = [pd.DataFrame({"jet_id": jets.jet_id.astype(np.int64),
                                          "label": jets.label.astype(np.int8)})], [], {}
    for d in cfg["efp"]["sets"]:
        spec = spec_from_cfg(d)
        t = time.time()
        frames.append(compute_efps(events, spec, cfg["efp"]["n_jobs"]))
        cats.append(efp_catalogue(spec))
        timing[spec.name] = round(time.time() - t, 1)
        log(f"EFP set {spec.name}: {frames[-1].shape[1]} EFPs in {timing[spec.name]} s")
    df = pd.concat(frames, axis=1)
    target = paths.data_root() / cfg["efp"]["out"]
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target, index=False)
    cat = pd.concat(cats, ignore_index=True)
    cat.to_csv(out / "efp_catalogue.csv", index=False)
    info = {"n_jets": len(df), "n_efp": int(len(cat)), "seconds": timing,
            "particles_per_jet": {"min": int(n_part.min()), "median": float(np.median(n_part)),
                                  "max": int(n_part.max())},
            "file": str(target), "sha256": sha256_file(target)}
    log(f"wrote {target}: {info}")
    return {"efp": info}


# ── step search ────────────────────────────────────────────────────────────────────────


class Data:
    """Discovery jets in B1's file order: observables, EFPs, ParT logit, B1's cross-fitted
    surrogate, half."""

    def __init__(self, cfg: dict):
        b1p = paths.data_root() / cfg["b1"]["path"]
        got = sha256_file(b1p)
        if got != cfg["b1"]["sha256"]:
            raise SystemExit(f"B1 scores file hash {got} != {cfg['b1']['sha256']}")
        b1 = pd.read_parquet(b1p).sort_values("jet_id").reset_index(drop=True)
        obs = load_jet_observables("discovery")[["jet_id", *OBSERVABLES]]
        efp = pd.read_parquet(paths.data_root() / cfg["efp"]["out"])
        n_disc = len(obs)
        df = b1.merge(obs, on="jet_id", how="left", validate="1:1")
        df = df.merge(efp.drop(columns="label"), on="jet_id", how="left", validate="1:1")
        self.cat = pd.concat([efp_catalogue(spec_from_cfg(d)) for d in cfg["efp"]["sets"]],
                             ignore_index=True)
        self.efp_names = self.cat["efp"].tolist()
        lab_efp = efp.set_index("jet_id").loc[df.jet_id, "label"].to_numpy()
        missing = sorted(set(obs.jet_id) - set(b1.jet_id))
        self.checks = {
            "b1_sha256": got, "n_jets_b1": len(df), "n_discovery_obs": n_disc,
            "n_discovery_raw": len(efp), "missing_from_b1": [int(x) for x in missing],
            "obs_nan": int(df[OBSERVABLES].isna().any(axis=1).sum()),
            "efp_nan": int(df[self.efp_names].isna().any(axis=1).sum()),
            "label_raw_equals_b1": bool((lab_efp == df.label.to_numpy()).all()),
        }
        exp = cfg["b1"]["expect"]
        A = df.half.to_numpy() == 0
        self.checks["n_half_a"] = int(A.sum())
        self.checks["half_a_hash_ok"] = jet_hash(np.sort(df.jet_id[A].to_numpy())) == HALF_A_SHA256
        ok = (len(df) == exp["n_jets"] and A.sum() == exp["n_half_a"]
              and len(missing) == exp["n_missing"] and self.checks["half_a_hash_ok"]
              and self.checks["obs_nan"] == 0 and self.checks["efp_nan"] == 0
              and self.checks["label_raw_equals_b1"])
        if not ok:
            raise SystemExit(f"input checks failed: {self.checks}")
        self.df = df
        self.A, self.B = A, ~A
        self.y = df.label.to_numpy().astype(int)
        self.part = df.part_logit.to_numpy().astype(np.float64)
        self.b1_sur = df.surrogate_score.to_numpy().astype(np.float64)
        self.Xobs = df[OBSERVABLES].to_numpy()
        self.E = df[self.efp_names].to_numpy(np.float64)
        self.mass = df["mass"].to_numpy()


def features(d: Data, chosen: list[int]) -> np.ndarray:
    return np.column_stack([d.Xobs, d.E[:, chosen]]) if chosen else d.Xobs


def oof_predict(X: np.ndarray, y: np.ndarray, rows: np.ndarray, n_folds: int, seed: int,
                rng: np.random.Generator, kind: str, params: dict) -> np.ndarray:
    """Out-of-fold surrogate predictions for ``rows`` (indices), folds drawn with ``rng``."""
    fold = rng.permutation(len(rows)) % n_folds
    pred = np.empty(len(rows))
    for f in range(n_folds):
        fit = np.zeros(len(y), bool)
        fit[rows[fold != f]] = True
        m = make_model(kind, "score", seed, params)
        m.fit(X[fit], y[fit])
        pred[fold == f] = predict(m, X[rows[fold == f]], "score")
    return pred


def heavy_cut(d: Data, grid: list[float]) -> dict:
    """Mass cut for heavy QCD jets, chosen on half A from B1's cross-fitted disagreement."""
    q = d.A & (d.y == 0)
    dis2 = (d.part - d.b1_sur) ** 2
    base = float(dis2[q].mean())
    rows = []
    for c in grid:
        m = q & (d.mass >= c)
        rows.append({"cut": c, "n_half_a": int(m.sum()), "msd": float(dis2[m].mean()),
                     "ratio": float(dis2[m].mean() / base)})
    chosen = next((r["cut"] for r in rows if r["ratio"] >= 2.0), grid[-1])
    return {"cut": chosen, "msd_all_qcd_half_a": base, "grid": rows}


class Evaluator:
    """Half-B metrics of a surrogate prediction, on fixed half-B pairs."""

    def __init__(self, d: Data, cfg: dict, cut: float, seed: int):
        rng = np.random.default_rng([seed, 99])
        self.d = d
        self.Bi = np.flatnonzero(d.B)
        yB = d.y[self.Bi]
        n = cfg["evaluate"]["n_pairs_b"]
        self.pairs = {k: draw_pairs(k, yB, n, rng) for k in ("toptop", "topqcd", "qcdqcd")}
        self.top = yB == 1
        self.qcd = yB == 0
        self.heavy = self.qcd & (d.mass[self.Bi] >= cut)
        self.partB = d.part[self.Bi]

    def metrics(self, sB: np.ndarray, w: np.ndarray | None = None, n_pairs: int | None = None
                ) -> dict:
        """With bootstrap weights ``w`` (per half-B jet), pairs are weighted w_i·w_j and only
        the first ``n_pairs`` of each kind are used."""
        p, yB = self.partB, self.d.y[self.Bi]
        out = {}
        for k, pr in self.pairs.items():
            if n_pairs is not None:
                pr = (pr[0][:n_pairs], pr[1][:n_pairs])
            pw = None if w is None else w[pr[0]] * w[pr[1]]
            out[f"agree_{k}"] = agreement(p, sB, pr, pw)
        if w is None:
            out["auc"] = auc(sB, yB)
        for name, m in (("top", self.top), ("qcd", self.qcd), ("heavy_qcd", self.heavy)):
            ww = None if w is None else w[m]
            out[f"r2_{name}"] = weighted_r2(p[m], sB[m], ww)
            if w is None:
                out[f"msd_{name}"] = float(((p[m] - sB[m]) ** 2).mean())
        return out


def fit_eval(d: Data, ev: Evaluator, chosen: list[int], seed: int, kind: str = "gbm",
             params: dict | None = None) -> tuple[dict, np.ndarray]:
    X = features(d, chosen)
    pred, _ = fit_predict(kind, "score", X, d.part, d.A, seed, params or {})
    sB = pred[ev.Bi]
    return ev.metrics(sB), sB


def greedy(d: Data, cfg: dict, target: str, seed: int) -> tuple[list[dict], list[dict]]:
    """One greedy search. Returns (rounds, top candidates per round), all on half A."""
    sc = cfg["search"]
    kind, params = cfg["surrogate"]["kind"], cfg["surrogate"]["params"]
    rng = np.random.default_rng([cfg["seed"], seed, TARGET_ID[target]])
    Ai = np.flatnonzero(d.A)
    yA, partA, EA = d.y[Ai], d.part[Ai], d.E[Ai]
    chosen, rounds, cands = [], [], []
    for r in range(1, sc["rounds"] + 1):
        t = time.time()
        oof = oof_predict(features(d, chosen), d.part, Ai, sc["n_folds_a"], seed, rng, kind, params)
        pairs = draw_pairs(target, yA, sc["n_pairs_a"], rng)
        agree_a = agreement(partA, oof, pairs)
        bad = misordered(partA, oof, pairs)
        pool = np.array([j for j in range(EA.shape[1]) if j not in chosen])
        score, sign = candidate_scores(EA[:, pool], partA, bad)
        order = np.argsort(-score)
        best = int(pool[order[0]])
        for rank, o in enumerate(order[:5]):
            cands.append({"target": target, "seed": seed, "round": r, "rank": rank + 1,
                          "efp": d.efp_names[pool[o]], "score_on_misordered": float(score[o]),
                          "sign": int(sign[o])})
        rounds.append({"target": target, "seed": seed, "round": r,
                       "efp": d.efp_names[best], "sign": int(sign[order[0]]),
                       "score_on_misordered": float(score[order[0]]),
                       "runner_up_gap": float(score[order[0]] - score[order[1]]),
                       "agree_half_a_oof_before": agree_a, "n_misordered": len(bad[0]),
                       "seconds": round(time.time() - t, 1)})
        chosen.append(best)
        log(f"{target} seed {seed} round {r}: + {d.efp_names[best]} "
            f"(orders {score[order[0]]:.3f} of {len(bad[0])} misordered pairs; "
            f"half-A OOF agreement before {agree_a:.4f})")
    return rounds, cands


def is_new(d: Data, names: list[str], seed: int) -> pd.DataFrame:
    """For each EFP: R² (half B) of a GBM predicting log(EFP) from the 18 observables, fit on
    half A; overall, in top jets and in QCD jets; its strongest single-observable rank
    correlation; and its rank correlation with B1's disagreement in half-B top jets."""
    from scipy.stats import spearmanr
    rows = []
    B, top = d.B, d.y == 1
    dis = d.part - d.b1_sur
    for nm in names:
        j = d.efp_names.index(nm)
        z = log_floor(d.E[:, j])
        pred, _ = fit_predict("gbm", "score", d.Xobs, z, d.A, seed, {})
        rho = [abs(spearmanr(d.Xobs[B, k], z[B]).statistic) for k in range(len(OBSERVABLES))]
        kb = int(np.argmax(rho))
        rows.append({"efp": nm, "r2_from_obs_all": weighted_r2(z[B], pred[B]),
                     "r2_from_obs_top": weighted_r2(z[B & top], pred[B & top]),
                     "r2_from_obs_qcd": weighted_r2(z[B & ~top], pred[B & ~top]),
                     "nearest_observable": OBSERVABLES[kb], "nearest_abs_rho": float(rho[kb]),
                     "rho_disagreement_top": float(spearmanr(z[B & top], dis[B & top]).statistic),
                     "rho_part_top": float(spearmanr(z[B & top], d.part[B & top]).statistic)})
    return pd.DataFrame(rows)


def step_search(cfg: dict, out: Path) -> dict:
    d = Data(cfg)
    log(f"input checks passed: {d.checks}")
    hc = heavy_cut(d, cfg["evaluate"]["heavy_qcd"]["mass_grid"])
    log(f"heavy-QCD cut (half A): mass >= {hc['cut']} GeV")
    ev = Evaluator(d, cfg, hc["cut"], cfg["seed"])
    hc["n_half_b"] = int(ev.heavy.sum())
    kind, params = cfg["surrogate"]["kind"], cfg["surrogate"]["params"]

    # reference: B1's own half-B surrogate, and the refit with no EFP (must match it for seed 0)
    ref_b1 = ev.metrics(d.b1_sur[ev.Bi])
    rows, cand_rows, preds = [], [], {}
    for target in cfg["search"]["targets"]:
        for seed in cfg["search"]["seeds"]:
            m0, s0 = fit_eval(d, ev, [], seed, kind, params)
            if seed == 0:
                d.checks["refit_vs_b1_max_abs_diff"] = float(np.abs(s0 - d.b1_sur[ev.Bi]).max())
            rows.append({"target": target, "seed": seed, "round": 0, "efp": "(18 observables)",
                         **m0})
            preds[(target, seed, 0)] = s0
            rounds, cands = greedy(d, cfg, target, seed)
            cand_rows += cands
            chosen = []
            for r in rounds:
                chosen.append(d.efp_names.index(r["efp"]))
                m, s = fit_eval(d, ev, chosen, seed, kind, params)
                preds[(target, seed, r["round"])] = s
                rows.append({**r, **m})
                log(f"  half B after round {r['round']}: toptop {m['agree_toptop']:.4f}, "
                    f"r2_top {m['r2_top']:.4f}, ADO {m['agree_topqcd']:.5f}, "
                    f"heavy-QCD msd {m['msd_heavy_qcd']:.4f}")
    rounds_df = pd.DataFrame(rows)
    rounds_df.to_csv(out / "rounds.csv", index=False)
    pd.DataFrame(cand_rows).to_csv(out / "candidates.csv", index=False)

    # bootstrap of half-B jets (nothing refitted): gain of each round over round 0
    rng = np.random.default_rng([cfg["seed"], 7])
    W = poisson_weights(len(ev.Bi), cfg["evaluate"]["n_boot"], rng)
    nb = cfg["evaluate"]["n_pairs_boot"]
    brows = []
    for target in cfg["search"]["targets"]:
        seed = cfg["search"]["seeds"][0]
        base = [ev.metrics(preds[(target, seed, 0)], w, nb) for w in W]
        for r in range(1, cfg["search"]["rounds"] + 1):
            s = preds[(target, seed, r)]
            for b, w in enumerate(W):
                m1, m0 = ev.metrics(s, w, nb), base[b]
                brows.append({"target": target, "seed": seed, "round": r, "boot": b,
                          **{f"gain_{k}": m1[k] - m0[k] for k in m1}})
    boot = pd.DataFrame(brows)
    q = (boot.drop(columns="boot").groupby(["target", "seed", "round"])
         .quantile([0.025, 0.975]).unstack())
    q.columns = [f"{a}_q{b}" for a, b in q.columns]
    q.reset_index().to_csv(out / "boot_gains.csv", index=False)
    log("bootstrap done")

    # controls
    ctrl = [{"control": "B1 file (cross-fitted, seed 0)", **ref_b1}]
    rng = np.random.default_rng([cfg["seed"], 11])
    n_rand = cfg["evaluate"]["n_random_efp"]
    for j in rng.choice(len(d.efp_names), n_rand, replace=False):
        m, _ = fit_eval(d, ev, [int(j)], 0, kind, params)
        ctrl.append({"control": "random single EFP", "efp": d.efp_names[j], **m})
    noise = np.random.default_rng([cfg["seed"], 12]).normal(size=len(d.y))
    pred, _ = fit_predict(kind, "score", np.column_stack([d.Xobs, noise]), d.part, d.A, 0, params)
    ctrl.append({"control": "pure-noise column", **ev.metrics(pred[ev.Bi])})
    all_idx = list(range(len(d.efp_names)))
    safe_idx = [j for j in all_idx if bool(d.cat.irc_safe.iloc[j])]
    for name, idx in (("18 obs + all EFPs", all_idx), ("18 obs + IRC-safe EFPs", safe_idx)):
        m, _ = fit_eval(d, ev, idx, 0, kind, params)
        ctrl.append({"control": name, "n_efp": len(idx), **m})
        log(f"control {name}: {m}")
    pred, _ = fit_predict(kind, "score", d.E, d.part, d.A, 0, params)
    ctrl.append({"control": "all EFPs alone (no observables)", **ev.metrics(pred[ev.Bi])})
    rd = rounds_df
    main = rd[(rd.target == "toptop") & (rd.seed == 0) & (rd["round"] > 0)]
    main_idx = [d.efp_names.index(e) for e in main.efp]
    for label, idx in (("mlp 3x256: 18 obs", []),
                       ("mlp 3x256: 18 obs + toptop seed-0 EFPs", main_idx)):
        m, _ = fit_eval(d, ev, idx, 0, "mlp", {})
        ctrl.append({"control": label, **m})
        log(f"control {label}: {m}")
    pd.DataFrame(ctrl).to_csv(out / "controls.csv", index=False)

    # is it new?
    sel = sorted(set(rounds_df.loc[rounds_df["round"] > 0, "efp"]))
    new = is_new(d, sel, 0).merge(d.cat, on="efp")
    new.to_csv(out / "selected_efps.csv", index=False)
    log("is-new test done:\n" + new[["efp", "edges", "kappa", "beta", "r2_from_obs_all",
                                     "r2_from_obs_top", "nearest_observable"]].to_string())
    (out / "heavy_qcd.json").write_text(json.dumps(hc, indent=2) + "\n")
    (out / "checks.json").write_text(json.dumps(d.checks, indent=2) + "\n")
    return {"checks": d.checks, "heavy_qcd_cut": hc["cut"]}


def step_mlpcheck(cfg: dict, out: Path, run_dir: Path) -> dict:
    """Is the neural-network surrogate's gain from the selected EFPs real? MLP 3×256 with the
    18 observables alone, + the main search's EFPs (toptop, first seed), and + the same number
    of EFPs drawn at random, for the MLP seeds of the config."""
    d = Data(cfg)
    hc = json.loads((run_dir / "heavy_qcd.json").read_text())
    ev = Evaluator(d, cfg, hc["cut"], cfg["seed"])
    rd = pd.read_csv(run_dir / "rounds.csv")
    sel = rd[(rd.target == "toptop") & (rd.seed == cfg["search"]["seeds"][0]) & (rd["round"] > 0)]
    sel_idx = [d.efp_names.index(e) for e in sel.efp]
    rng = np.random.default_rng([cfg["seed"], 13])
    sets = {"18 obs": [], "18 obs + selected (toptop)": sel_idx}
    for k in range(cfg["mlpcheck"]["n_random_sets"]):
        sets[f"18 obs + random set {k + 1}"] = [int(j) for j in rng.choice(
            len(d.efp_names), len(sel_idx), replace=False)]
    rows = []
    for seed in cfg["mlpcheck"]["seeds"]:
        for name, idx in sets.items():
            m, _ = fit_eval(d, ev, idx, seed, "mlp", {})
            rows.append({"set": name, "seed": seed,
                         "efps": " ".join(d.efp_names[j] for j in idx), **m})
            log(f"mlp seed {seed} {name}: toptop {m['agree_toptop']:.4f} r2_top {m['r2_top']:.4f}")
    pd.DataFrame(rows).to_csv(out / "mlp_check.csv", index=False)
    return {"mlpcheck_rows": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", default="efp,search")
    ap.add_argument("--run-id", default=time.strftime("local-%Y%m%d-%H%M%S"))
    ap.add_argument("--n-jets", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "b3" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    for step in args.steps.split(","):
        t = time.time()
        if step == "efp":
            summary.update(step_efp(cfg, out, args.n_jets))
        elif step == "search":
            summary.update(step_search(cfg, out))
        elif step == "mlpcheck":
            summary.update(step_mlpcheck(cfg, out, out))
        else:
            raise SystemExit(f"unknown step {step!r}")
        summary[f"seconds_{step}"] = round(time.time() - t, 1)
    write_run_info(out, args.config, steps=args.steps, n_jets=args.n_jets, summary=summary)


if __name__ == "__main__":
    main()
