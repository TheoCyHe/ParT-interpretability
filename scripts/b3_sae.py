"""B3-SAE: is ParT's disagreement with B1's surrogate packaged in a few SAE latents, more than
in a few random ones? Discovery only (Theo's plan of Dec 9, 2026; rule D2 of docs/ATLAS.md).

Target: a jet's *disagreement* = ParT's logit − B1's cross-fitted score surrogate
(``surrogate_scores.parquet``, B1.md section 2.6), in top jets (main) and QCD jets (second
population). Reference targets with no bar: ParT's logit (top, QCD) and τ₃₂ (top). Each target is
turned into normal scores within each half × population.

For each site (L3, L4) and target: k-sparse probes (k = 1..8, part B's greedy forward selection,
then least squares) chosen and fitted on discovery half A and scored on half B, on
- the SAE's per-jet summaries (1,024 latents × mean, max, p_T-weighted mean),
- each of 3 random TopK dictionaries (seeds 1-3, as in the atlas),
- the raw activation coordinates (128 coordinates × the same three summaries);
plus the dense ridge (α = 1) on each jet's mean activation and the ridge on all SAE summaries
with α chosen by 3-fold CV on half A. Spread: 1,000 bootstrap resamples of half-B jets, nothing
refitted. Rule D2: margin = max over k ≤ 4 of SAE R² − best random R² at the same k; it passes at
≥ 0.05.

Usage: python scripts/b3_sae.py --config configs/bottomup/b3_sae.yaml [--run-id ID]
           [--sites L2] [--n-jets N] [--b1-scores PATH]
Outputs: results/bottomup/<part_run>/discovery/b3sae/<run-id>/
  probe.csv     R² (point, bootstrap 2.5/97.5%) per site × target × feature set × k
  verdict.csv   rule D2 per site × target, with margin and its bootstrap interval
  chosen.csv    the chosen (latent or coordinate, summary) per k, with flags
  checks.json   jet counts, hashes, matching checks
  curves.png    k-curves
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B3")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from jetsae import paths  # noqa: E402
from jetsae.analysis_data import (  # noqa: E402
    CodeSet,
    codes_root_of,
    load_code_tables,
    load_jet_observables,
    load_qualifying,
    open_codes,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import encode_codes, jet_summaries, random_topk_sae  # noqa: E402
from jetsae.bottomup import HALF_A_SHA256, half_a_rows, jet_hash  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402
from jetsae.sparse_probe import (  # noqa: E402
    boot_r2,
    d2_margin,
    dense_summaries,
    ksparse_predict,
    normal_scores,
    r2,
    ridge_cv_alpha,
    ridge_predict,
)

POP = {"top": 1, "qcd": 0}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stack(S: dict, summaries) -> np.ndarray:
    """[n_jets, n_cols · n_summaries], columns ordered summary-major (col = s · n_cols + j)."""
    return np.concatenate([S[s] for s in summaries], axis=1)


def load_inputs(cfg: dict, b1_path: Path, n_jets: int | None) -> tuple:
    """Jets of the analysis in the export's discovery order, their halves and targets, after
    the matching checks. Returns (rows into the export order, half [n] 0/1, label, targets
    {name: [n]}, checks dict)."""
    root = codes_root_of(cfg)
    _, jets = load_code_tables("discovery", root)
    obs = load_jet_observables("discovery", columns=["jet_id", "label", "tau32"])
    if not np.array_equal(jets["jet_id"].to_numpy(), obs["jet_id"].to_numpy()):
        raise RuntimeError("export jets table and observables are not in the same jet order")
    got_sha = sha256_file(b1_path)
    if got_sha != cfg["b1"]["sha256"]:
        raise RuntimeError(f"{b1_path}: SHA-256 {got_sha} != {cfg['b1']['sha256']}")
    b1 = pd.read_parquet(b1_path)
    checks = {"b1_path": str(b1_path), "b1_sha256": got_sha, "n_b1": len(b1),
              "n_b1_half_a": int((b1["half"] == 0).sum()),
              "n_b1_half_b": int((b1["half"] == 1).sum()),
              "b1_seeds": sorted(b1["seed"].unique().tolist()),
              "n_discovery_jets": len(jets)}
    label_all = jets["label"].to_numpy()
    jid_all = jets["jet_id"].to_numpy()
    pos = pd.Series(np.arange(len(jets)), index=jid_all)
    if not b1["jet_id"].isin(pos.index).all():
        raise RuntimeError("B1 has jet_ids that are not discovery jets of the export")
    missing = np.setdiff1d(jid_all, b1["jet_id"].to_numpy())
    checks["discovery_jets_not_in_b1"] = missing.tolist()
    if n_jets is None:
        exp = cfg["b1"]["expect"]
        if (len(b1), checks["n_b1_half_a"]) != (exp["n_jets"], exp["n_half_a"]):
            raise RuntimeError(f"B1 counts {len(b1)} / {checks['n_b1_half_a']} != {exp}")
        if len(missing) != exp["n_missing"]:
            raise RuntimeError(f"{len(missing)} discovery jets missing from B1, expected "
                               f"{exp['n_missing']}")
        rows_a = half_a_rows(label_all)
        h = jet_hash(jid_all[rows_a])
        if h != HALF_A_SHA256:
            raise RuntimeError(f"half A hash {h} != {HALF_A_SHA256}")
        b1_a = np.sort(b1.loc[b1["half"] == 0, "jet_id"].to_numpy())
        if not np.array_equal(b1_a, np.sort(jid_all[rows_a])):
            raise RuntimeError("B1's half A is not jetsae.bottomup's half A")
        checks["half_a_sha256"] = h
        checks["half_a_matches_bottomup"] = True
    b1 = b1.assign(row=pos.loc[b1["jet_id"]].to_numpy()).sort_values("row")
    if n_jets is not None:
        b1 = b1[b1["row"] < n_jets]
    rows = b1["row"].to_numpy()
    if not np.array_equal(b1["label"].to_numpy(), label_all[rows]):
        raise RuntimeError("B1 and the export disagree on labels")
    dlogit = np.abs(b1["part_logit"].to_numpy(np.float64)
                    - jets["logit"].to_numpy(np.float64)[rows])
    checks["max_abs_logit_diff_b1_vs_export"] = float(dlogit.max())
    if dlogit.max() > 1e-5:
        raise RuntimeError(f"B1's part_logit differs from the export's logit by {dlogit.max()}")
    tau32 = obs["tau32"].to_numpy(np.float64)[rows]
    if not np.isfinite(tau32).all():
        raise RuntimeError("tau32 undefined on a B1 jet")
    targets = {"disagreement": (b1["part_logit"].to_numpy(np.float64)
                                - b1["surrogate_score"].to_numpy(np.float64)),
               "score": b1["part_logit"].to_numpy(np.float64),
               "tau32": tau32}
    half = b1["half"].to_numpy()
    lab = label_all[rows]
    checks |= {"n_jets_used": len(rows), "n_half_a": int((half == 0).sum()),
               "n_half_b": int((half == 1).sum()),
               **{f"n_{h}_{p}": int(((half == hi) & (lab == c)).sum())
                  for h, hi in (("a", 0), ("b", 1)) for p, c in POP.items()},
               "jet_ids_sha256": jet_hash(jid_all[rows])}
    return rows, half, lab, targets, checks, jid_all


def flag_table(cfg: dict, site: str, root: Path) -> dict[int, str]:
    """{latent: '; '-joined notes} from the hand list, fs4 groups and B4's top-20 lists."""
    fc = cfg["flags"]
    notes: dict[int, list[str]] = {}

    def add(lat, note):
        notes.setdefault(int(lat), [])
        if note not in notes[int(lat)]:
            notes[int(lat)].append(note)

    for lat, note in (fc["hand"].get(site) or {}).items():
        add(lat, note)
    g = fc["fs4_groups"].get(site)
    if g and Path(g).exists():
        G = pd.read_csv(g)
        for r in G[G["dictionary"] == "sae"].itertuples():
            for lat in str(r.latents).split():
                add(lat, f"fs4 {r.quantity}/{r.population}")
    t = fc.get("b4_top_latents")
    if t and Path(t).exists():
        T = pd.read_csv(t)
        T = T[(T["model"] == cfg["part_run"]) & (T["key"] == site)
              & (T["ranking"] == "mean_abs_attr")]
        for r in T.to_dict("records"):
            add(r["latent"], f"B4 top-20 attribution {r['class']} #{r['rank']}")
    return {k: "; ".join(v) for k, v in notes.items()}


def run_site(cfg, site, rows, half, lab, targets, n_jets, rng_boot, out,
             split: str = "discovery"):
    """Probes of one site. ``rows`` index the export's jets of ``split``; ``half`` [n]:
    0 = choose and fit, 1 = score (here discovery halves A and B; Freeze 2c's runner passes
    its own split of the tested jets)."""
    pc = cfg["probe"]
    summ, kmax = pc["summaries"], pc["k_max"]
    root = codes_root_of(cfg)
    t0 = time.time()
    codes = open_codes(site, split, root).head(n_jets)
    tokens, _ = load_code_tables(split, root)
    pt = tokens["pt"].to_numpy()[:codes.n_tokens]
    S_all = jet_summaries(codes, pt)
    n_lat = codes.n_latents
    qual = (load_qualifying(site, root).set_index("latent").reindex(range(n_lat))["qualifies"]
            .fillna(False).to_numpy(bool))
    log(f"{site}: {codes.n_jets:,} jets, {codes.n_tokens:,} tokens; SAE summaries "
        f"({time.time() - t0:.0f} s)")
    view = open_site_acts(site, split, cfg["part_run"])
    if not np.array_equal(view.offsets[:codes.n_jets + 1], codes.offsets):
        raise RuntimeError("activation cache and codes disagree on tokens per jet")
    acts = view.acts[:codes.n_tokens]
    t1 = time.time()
    R_all = dense_summaries(acts, codes.offsets, pt)
    log(f"{site}: raw-coordinate summaries ({time.time() - t1:.0f} s)")
    sae, _ = load_sae(sae_run_dir(site, root) / "sae.pt")
    feats = {"sae": stack(S_all, summ)[rows]}
    for seed in cfg["random_dict_seeds"]:
        t1 = time.time()
        idx, val = encode_codes(random_topk_sae(sae, seed), acts)
        rc = CodeSet(site, split, f"random_s{seed}", Path("."), idx, val, codes.offsets,
                     {"n_latents": n_lat})
        feats[f"random_s{seed}"] = stack(jet_summaries(rc, pt), summ)[rows]
        log(f"{site}: random dictionary seed {seed} ({time.time() - t1:.0f} s)")
    feats["raw"] = stack(R_all, summ)[rows]
    dense = R_all["mean"][rows]
    del S_all, R_all
    d = dense.shape[1]
    flags = flag_table(cfg, site, root)
    rand_sets = [f"random_s{s}" for s in cfg["random_dict_seeds"]]

    probe_rows, verdict_rows, chosen_rows = [], [], []
    for tg in cfg["targets"]:
        t1 = time.time()
        name, pop = tg["target"], tg["population"]
        ia = np.flatnonzero((half == 0) & (lab == POP[pop]))
        ib = np.flatnonzero((half == 1) & (lab == POP[pop]))
        ya, yb = normal_scores(targets[name][ia]), normal_scores(targets[name][ib])
        preds, keys = [], []
        for fs, X in feats.items():
            P, ch = ksparse_predict(X[ia], ya, X[ib], kmax)
            preds += list(P)
            keys += [(fs, k) for k in range(1, kmax + 1)]
            if fs in ("sae", "raw"):
                ncol = n_lat if fs == "sae" else d
                for i, c in enumerate(ch):
                    j, s = c % ncol, summ[c // ncol]
                    chosen_rows.append({
                        "site": site, "target": name, "population": pop, "feature_set": fs,
                        "order": i + 1, "latent_or_coordinate": int(j), "summary": s,
                        "qualifies": bool(qual[j]) if fs == "sae" else None,
                        "known": flags.get(int(j), "") if fs == "sae" else ""})
        preds.append(ridge_predict(dense[ia], ya, dense[ib], pc["alpha"]))
        keys.append(("dense_ridge", d))
        a_cv = ridge_cv_alpha(feats["sae"][ia], ya)
        preds.append(ridge_predict(feats["sae"][ia], ya, feats["sae"][ib], a_cv))
        keys.append(("sae_all_ridge", feats["sae"].shape[1]))
        P = np.array(preds)
        point = np.array([r2(yb, p) for p in P])
        B = boot_r2(yb, P, pc["n_boot"], rng_boot)
        lo, hi = np.nanquantile(B, [0.025, 0.975], axis=0)
        base = {"site": site, "target": name, "population": pop, "main": bool(tg.get("main")),
                "n_train": len(ia), "n_test": len(ib)}
        for i, (fs, k) in enumerate(keys):
            probe_rows.append({**base, "feature_set": fs, "k": k, "r2": point[i],
                               "boot_lo": lo[i], "boot_hi": hi[i],
                               "alpha": a_cv if fs == "sae_all_ridge" else
                               (pc["alpha"] if fs == "dense_ridge" else None)})
        col = {kk: i for i, kk in enumerate(keys)}
        M = np.vstack([point, B])                  # row 0 = point value, rows 1.. = bootstrap
        cur = {fs: M[:, [col[(fs, k)] for k in range(1, kmax + 1)]]
               for fs in ["sae", "raw", *rand_sets]}                # [1 + n_boot, k_max]
        rnd = np.stack([cur[r] for r in rand_sets], axis=1)          # [1 + n_boot, 3, k_max]
        kd = cfg["d2"]["k_max"]
        m_all, k_all = d2_margin(cur["sae"], rnd, kd)
        raw_all, _ = d2_margin(cur["raw"], rnd, kd)
        m_pt, m_bt, k_pt = float(m_all[0]), m_all[1:], int(k_all[0])
        at_k = cur["sae"][1:, k_pt - 1] - rnd[1:, :, k_pt - 1].max(axis=1)
        best_r = int(np.argmax(rnd[0, :, k_pt - 1]))
        sae_pt = cur["sae"][0]
        dense_r2 = point[col[("dense_ridge", d)]]

        def q(x, p):
            return float(np.quantile(x, p))

        verdict_rows.append({
            **base, "best_k": k_pt, "sae_r2": sae_pt[k_pt - 1],
            "best_random_r2": rnd[0, best_r, k_pt - 1], "best_random": rand_sets[best_r],
            "margin": m_pt, "margin_lo": q(m_bt, 0.025), "margin_hi": q(m_bt, 0.975),
            "margin_at_best_k_lo": q(at_k, 0.025), "margin_at_best_k_hi": q(at_k, 0.975),
            "boot_share_margin_ge_bar": float(np.mean(m_bt >= cfg["d2"]["margin"])),
            "d2_pass": bool(m_pt >= cfg["d2"]["margin"]) if tg.get("bar", True) else None,
            "raw_r2_at_best_k": cur["raw"][0, k_pt - 1],
            "raw_margin_over_random": float(raw_all[0]),
            "raw_margin_lo": q(raw_all[1:], 0.025), "raw_margin_hi": q(raw_all[1:], 0.975),
            "dense_r2": dense_r2,
            "sae_all_ridge_r2": point[col[("sae_all_ridge", feats["sae"].shape[1])]],
            "sae_over_dense_at_best_k": sae_pt[k_pt - 1] / dense_r2,
            "sae_over_dense_at_k8": sae_pt[kmax - 1] / dense_r2})
        v = verdict_rows[-1]
        log(f"{site} {name:12s} {pop:4s} nA {len(ia)} nB {len(ib)}: SAE k{k_pt} "
            f"{v['sae_r2']:.3f} vs random {v['best_random_r2']:.3f}, margin {m_pt:+.3f} "
            f"[{v['margin_lo']:+.3f}, {v['margin_hi']:+.3f}]; dense {dense_r2:.3f} "
            f"({time.time() - t1:.0f} s)")
    return probe_rows, verdict_rows, chosen_rows


def plot(P: pd.DataFrame, path: Path) -> None:
    from jetsae.plotting import GRID, INK_2, SERIES, plt, style

    style()
    combos = P[["target", "population"]].drop_duplicates().values.tolist()
    sites = sorted(P.site.unique())
    fig, axes = plt.subplots(len(sites), len(combos), figsize=(3.0 * len(combos),
                             2.6 * len(sites)), squeeze=False, sharex=True)
    for r, site in enumerate(sites):
        for c, (tg, pop) in enumerate(combos):
            ax = axes[r, c]
            g = P[(P.site == site) & (P.target == tg) & (P.population == pop)]
            sp = g[~g.feature_set.isin(["dense_ridge", "sae_all_ridge"])].pivot(
                index="k", columns="feature_set", values="r2")
            rnd = sp[[c_ for c_ in sp.columns if c_.startswith("random")]]
            ax.fill_between(sp.index, rnd.min(axis=1), rnd.max(axis=1), color=GRID,
                            label="random (3)")
            ax.plot(sp.index, sp["sae"], color=SERIES[2], marker="o", markersize=3, label="SAE")
            ax.plot(sp.index, sp["raw"], color=SERIES[6], marker="s", markersize=3,
                    linewidth=1.2, label="raw coordinates")
            ax.axhline(float(g[g.feature_set == "dense_ridge"].r2.iloc[0]), color=INK_2,
                       linestyle="--", linewidth=1, label="dense (mean act.)")
            ax.axhline(float(g[g.feature_set == "sae_all_ridge"].r2.iloc[0]), color=SERIES[3],
                       linestyle=":", linewidth=1.2, label="ridge, all SAE summaries")
            if r == 0:
                ax.set_title(f"{tg}, {pop} jets", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{site}: held-out R²")
    axes[0, 0].legend(fontsize=5)
    fig.supxlabel("k (number of (latent or coordinate, summary) columns the probe may use)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None, help="default: job<SLURM_JOB_ID> or local time")
    ap.add_argument("--sites", default=None, help="comma list; overrides the config (smoke)")
    ap.add_argument("--n-jets", type=int, default=None, help="first N discovery jets (smoke)")
    ap.add_argument("--b1-scores", default=None,
                    help="B1's surrogate_scores.parquet (default: $JETSAE_DATA/<b1.path>)")
    ap.add_argument("--n-boot", type=int, default=None, help="override (smoke)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.n_boot:
        cfg["probe"]["n_boot"] = args.n_boot
    sites = args.sites.split(",") if args.sites else cfg["sites"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "b3sae" / run_id
    write_run_info(out, args.config, sites=sites, n_jets=args.n_jets,
                   n_boot=cfg["probe"]["n_boot"])
    torch.manual_seed(cfg["seed"])
    rng_boot = np.random.default_rng([cfg["seed"], 3])
    b1_path = Path(args.b1_scores) if args.b1_scores else paths.data_root() / cfg["b1"]["path"]
    t0 = time.time()
    rows, half, lab, targets, checks, _ = load_inputs(cfg, b1_path, args.n_jets)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    log(f"inputs: {json.dumps({k: v for k, v in checks.items() if k.startswith('n_')})}")
    P, V, C = [], [], []
    for site in sites:
        p, v, c = run_site(cfg, site, rows, half, lab, targets, args.n_jets, rng_boot, out)
        P += p
        V += v
        C += c
        pd.DataFrame(P).to_csv(out / "probe.csv", index=False, float_format="%.5f")
        pd.DataFrame(V).to_csv(out / "verdict.csv", index=False, float_format="%.5f")
        pd.DataFrame(C).to_csv(out / "chosen.csv", index=False)
    plot(pd.DataFrame(P), out / "curves.png")
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
