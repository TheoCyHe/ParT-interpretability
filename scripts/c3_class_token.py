"""C3: the class token's curve, its within-class drivers, the link to B1, and the off-curve part.
Discovery only; declared as C3, so claims belong to freeze-2c. Everything that is fit (principal
components, curve nodes, the score curve E[x | score], regressions, classifiers) is fit on half A;
every reported number is on half B (src/jetsae/bottomup.py; the halves come from B1's
surrogate_scores.parquet, whose half-A draw B1 checked against the Freeze 3 hash).

Steps (docs/planning/guide-daniel.md, C3, update of Dec 7):
  curve      (step 1) position along the curve from geometry alone vs the score, per class, at
             Cls0 and Cls1; the first principal component for comparison; curve-seed check
  drivers    (step 2) within-class Spearman of curve position with the 18 observables (+ jet p_T)
             at each block; whether the second class block reorders jets in a way the
             observables predict (Cls1 position given Cls0 position)
  link       (step 3) curve position vs B1's held-out surrogate score
  offcurve   (step 4) off-curve part R = x − E[x | score] (cubic spline in the score):
             a. structure: can the observables predict its size and main directions?
             b. label: within narrow score bins, does R separate top from QCD jets?
             c. QCD lead: off-curve size vs |ParT − surrogate| with mass (and more) held fixed
             d. blocks: how R changes from Cls0 to Cls1

Usage: python scripts/c3_class_token.py --config configs/bottomup/c3.yaml [--run-id ID]
Outputs: results/bottomup/<part_run>/discovery/c3/<run-id>/
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("C3")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import SplineTransformer, StandardScaler  # noqa: E402

from jetsae.analysis_data import (  # noqa: E402
    codes_dir,
    load_class_tokens,
    load_code_tables,
    load_jet_observables,
)
from jetsae.b1 import r2  # noqa: E402
from jetsae.bottomup import OBSERVABLES  # noqa: E402
from jetsae.clscurve import (  # noqa: E402
    ScoreCurve,
    binned_auc,
    fit_curve,
    project_curve,
    rank_partial,
)
from jetsae.provenance import load_config, write_run_info  # noqa: E402

CLASSES = (("top", 1), ("qcd", 0))
DRIVERS = OBSERVABLES + ["jet_pt"]


def rho(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def gbm(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=20,
                                         random_state=seed)


def score_basis(s_fit: np.ndarray, n_knots: int) -> SplineTransformer:
    return SplineTransformer(n_knots=n_knots, degree=3, knots="quantile",
                             extrapolation="linear").fit(s_fit[:, None])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_id = args.run_id or time.strftime("local-%Y%m%d-%H%M%S")
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "c3" / run_id
    out.mkdir(parents=True, exist_ok=True)
    root = codes_dir(cfg["codes_freeze"], cfg["part_run"])
    seed = int(cfg["seed"])
    seeds = [int(x) for x in cfg["seeds"]]

    # ── data: export order; observables and B1's halves / held-out surrogate joined by jet_id ──
    _, jets = load_code_tables("discovery", root=root)
    obs = load_jet_observables("discovery")
    if not np.array_equal(jets["jet_id"].to_numpy(), obs["jet_id"].to_numpy()):
        raise RuntimeError("export jets and observables are not in the same order")
    sur = pd.read_parquet(cfg["b1_surrogate_scores"],
                          columns=["jet_id", "half", "part_logit", "surrogate_score"])
    d = jets[["jet_id", "label", "logit"]].merge(obs.drop(columns="label"), on="jet_id",
                                                 validate="one_to_one")
    d = d.merge(sur, on="jet_id", how="left", validate="one_to_one")
    if not np.array_equal(d["jet_id"].to_numpy(), jets["jet_id"].to_numpy()):
        raise RuntimeError("row order changed while merging")
    keep = (d["surrogate_score"].notna()
            & np.isfinite(d[DRIVERS + ["logit"]].to_numpy()).all(1)).to_numpy()
    d = d[keep].reset_index(drop=True)
    if not np.allclose(d["logit"], d["part_logit"], atol=1e-3):
        raise RuntimeError("B1 parquet logits disagree with the export")
    y = d["label"].to_numpy()
    s = d["logit"].to_numpy(np.float64)
    A = (d["half"] == 0).to_numpy()
    B = ~A
    dis = s - d["surrogate_score"].to_numpy(np.float64)    # half B: surrogate fit on half A
    Obs = d[DRIVERS].to_numpy(np.float64)
    log(f"{len(d)} jets (half A {A.sum()}, half B {B.sum()}; {int((~keep).sum())} dropped)")
    summary: dict = {"n_jets": int(len(d)), "n_half_a": int(A.sum()), "n_half_b": int(B.sum()),
                     "n_dropped": int((~keep).sum())}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from jetsae.plotting import style
    style()

    sites = cfg["sites"]
    X, pos, P, nodes, R, Q, offd = {}, {}, {}, {}, {}, {}, {}
    curve_rows, seed_rows, share_rows = [], [], []
    rng = np.random.default_rng(seed)
    for site in sites:
        x = load_class_tokens(site, "discovery", root=root).astype(np.float64)[keep]
        X[site] = x
        mu = x[A].mean(0)
        _, sv, Vt = np.linalg.svd(x[A] - mu, full_matrices=False)
        p = (x - mu) @ Vt[:cfg["n_pcs"]].T
        if rho(p[A, 0], s[A]) < 0:
            p[:, 0] *= -1
        P[site] = p
        # step 1: the curve, fit on half A, every jet projected
        for cs in seeds:
            nd = fit_curve(p[A], cfg["arc_nodes"], cs)
            ps, _ = project_curve(p, nd)
            if rho(ps[A], s[A]) < 0:
                ps = ps.max() - ps
            if cs == seed:
                pos[site], nodes[site] = ps, nd
            for cname, c in CLASSES:
                m = B & (y == c)
                seed_rows.append({"site": site, "curve_seed": cs, "class": cname,
                                  "rho_position_score": rho(ps[m], s[m])})
        bins = pd.qcut(s[A], 100, labels=False, duplicates="drop")
        prof = pd.DataFrame({"b": bins, "s": s[A], "pc1": p[A, 0]}).groupby("b").mean()
        fold = float(prof["s"].iloc[int(np.argmax(prof["pc1"].to_numpy()))])
        for cname, c in CLASSES:
            m = B & (y == c)
            curve_rows.append({
                "site": site, "class": cname, "n_half_b": int(m.sum()),
                "pc1_share": float(sv[0] ** 2 / (sv ** 2).sum()),
                "pc2_share": float(sv[1] ** 2 / (sv ** 2).sum()),
                "pc3_share": float(sv[2] ** 2 / (sv ** 2).sum()),
                "fold_score": fold, "frac_past_fold": float((s[m] > fold).mean()),
                "rho_pc1_score": rho(p[m, 0], s[m]),
                "rho_position_score": rho(pos[site][m], s[m]),
                "rho_position_surrogate": rho(pos[site][m], d["surrogate_score"].to_numpy()[m]),
                "rho_score_surrogate": rho(s[m], d["surrogate_score"].to_numpy()[m]),
            })
        # step 4: off-curve part, x − E[x | score], spline fit on half A
        sc = ScoreCurve(cfg["score_knots"]).fit(x[A], s[A])
        r = sc.residual(x, s)
        R[site] = r
        offd[site] = np.linalg.norm(r, axis=1)
        _, svr, Vr = np.linalg.svd(r[A] - r[A].mean(0), full_matrices=False)
        Q[site] = (r - r[A].mean(0)) @ Vr[:cfg["off_pcs"]].T
        xb = x[B] - x[B].mean(0)
        rb = r[B] - r[B].mean(0)
        # reference: the discovery report's definition (minus the mean in 100 equal-count bins)
        edges = np.quantile(s[A], np.linspace(0, 1, 101)[1:-1])
        bb = np.searchsorted(edges, s)
        bm = np.stack([x[A & (bb == i)].mean(0) for i in range(100)])
        rbin = x[B] - bm[bb[B]]
        share_rows.append({
            "site": site,
            "offcurve_share_spline": float((rb ** 2).sum() / (xb ** 2).sum()),
            "offcurve_share_100bins": float(((rbin - rbin.mean(0)) ** 2).sum() / (xb ** 2).sum()),
            **{f"offcurve_pc{k + 1}_share": float(svr[k] ** 2 / (svr ** 2).sum())
               for k in range(cfg["off_pcs"])},
            "rho_offdist_spline_vs_100bins_top": rho(offd[site][B & (y == 1)],
                                                     np.linalg.norm(rbin, axis=1)[y[B] == 1]),
            "rho_offdist_spline_vs_100bins_qcd": rho(offd[site][B & (y == 0)],
                                                     np.linalg.norm(rbin, axis=1)[y[B] == 0]),
        })
        log(f"{site}: curve and off-curve part done")
    cur = pd.DataFrame(curve_rows)
    cur.to_csv(out / "curve.csv", index=False, float_format="%.5f")
    seedt = pd.DataFrame(seed_rows)
    seedt.to_csv(out / "curve_seeds.csv", index=False, float_format="%.6f")
    shares = pd.DataFrame(share_rows)
    shares.to_csv(out / "offcurve_share.csv", index=False, float_format="%.6g")
    summary.update(curve=curve_rows, curve_seeds_min=seedt.groupby(["site", "class"])
                   ["rho_position_score"].min().reset_index().to_dict(orient="records"),
                   offcurve_share=share_rows)
    print(cur.round(4).to_string())
    print(shares.round(6).to_string())

    # ── step 2: drivers of curve position, per class and block ──
    drows = []
    for site in sites:
        for cname, c in CLASSES:
            m = B & (y == c)
            for j, o in enumerate(DRIVERS):
                drows.append({"site": site, "class": cname, "observable": o,
                              "rho_position": rho(pos[site][m], Obs[m, j])})
    drv = pd.DataFrame(drows)
    drv.to_csv(out / "drivers.csv", index=False, float_format="%.4f")
    wide = drv.pivot_table(index="observable", columns=["class", "site"], values="rho_position")
    wide = wide.loc[DRIVERS]
    summary["drivers_top5"] = {
        f"{site}_{cname}": drv[(drv.site == site) & (drv["class"] == cname)]
        .assign(a=lambda t: t.rho_position.abs()).nlargest(5, "a")[["observable", "rho_position"]]
        .to_dict(orient="records") for site in sites for cname, _ in CLASSES}
    # does block 2 reorder jets beyond a smooth map of the Cls0 position? (within class)
    brows = []
    if len(sites) >= 2:
        s0, s1 = sites[0], sites[1]
        for cname, c in CLASSES:
            mA, mB = A & (y == c), B & (y == c)
            spl = score_basis(pos[s0][mA], cfg["score_knots"])
            lin = Ridge(alpha=1e-6).fit(spl.transform(pos[s0][mA][:, None]), pos[s1][mA])
            res = pos[s1] - lin.predict(spl.transform(pos[s0][:, None]))
            sh = float(res[mB].var() / pos[s1][mB].var())
            r2s = []
            for g in seeds:
                mdl = gbm(g).fit(Obs[mA], res[mA])
                r2s.append(r2(res[mB], mdl.predict(Obs[mB])))
            # same question for the score: does Cls0 position already fix the final score?
            lin2 = Ridge(alpha=1e-6).fit(spl.transform(pos[s0][mA][:, None]), s[mA])
            res2 = s - lin2.predict(spl.transform(pos[s0][:, None]))
            best = sorted(((o, rho(res[mB], Obs[mB, j])) for j, o in enumerate(DRIVERS)),
                          key=lambda t: -abs(t[1]))[:4]
            brows.append({"class": cname,
                          "rho_position_cls0_cls1": rho(pos[s0][mB], pos[s1][mB]),
                          "reorder_share_of_cls1_position_var": sh,
                          "score_var_share_not_fixed_by_cls0": float(res2[mB].var() / s[mB].var()),
                          "r2_reorder_from_observables_mean": float(np.mean(r2s)),
                          "r2_reorder_from_observables_sd": float(np.std(r2s)),
                          "reorder_strongest": "; ".join(f"{o} {v:+.3f}" for o, v in best)})
        pd.DataFrame(brows).to_csv(out / "block_change.csv", index=False, float_format="%.5g")
        print(pd.DataFrame(brows).to_string())
    summary["block_change"] = brows

    # ── step 4a: structure of the off-curve part ──
    srows = []
    for site in sites:
        targets = {"log_offcurve_size": np.log(offd[site])}
        targets.update({f"offcurve_pc{k + 1}": Q[site][:, k] for k in range(3)})
        for cname, c in CLASSES:
            mA, mB = A & (y == c), B & (y == c)
            for tname, t in targets.items():
                row = {"site": site, "class": cname, "target": tname}
                for fname, F in (("score", s[:, None]),
                                 ("observables", Obs),
                                 ("observables+score", np.c_[Obs, s])):
                    vals = [r2(t[mB], gbm(g).fit(F[mA], t[mA]).predict(F[mB])) for g in seeds]
                    row[f"r2_{fname}_mean"] = float(np.mean(vals))
                    row[f"r2_{fname}_sd"] = float(np.std(vals))
                best = sorted(((o, rho(t[mB], Obs[mB, j])) for j, o in enumerate(DRIVERS)),
                              key=lambda q: -abs(q[1]))[:4]
                row["strongest_observables"] = "; ".join(f"{o} {v:+.3f}" for o, v in best)
                srows.append(row)
        log(f"{site}: off-curve structure done")
    st = pd.DataFrame(srows)
    st.to_csv(out / "offcurve_structure.csv", index=False, float_format="%.4f")
    print(st.drop(columns="strongest_observables").round(3).to_string())
    summary["offcurve_structure"] = srows

    # ── step 4b: label information beyond the score ──
    edges = np.quantile(s[A], np.linspace(0, 1, cfg["label_bins"] + 1)[1:-1])
    sbin = np.searchsorted(edges, s)
    basis = score_basis(s[A], cfg["score_knots"])
    S = basis.transform(s[:, None])
    lrows, binrows = [], []
    boot_rng = np.random.default_rng(seed)
    nB = int(B.sum())
    boot_idx = [boot_rng.integers(0, nB, nB) for _ in range(cfg["n_boot"])]
    yB, binB = y[B], sbin[B]

    def wmean_bin_auc(f: np.ndarray, idx: np.ndarray | None = None) -> float:
        ff, yy, bb = (f, yB, binB) if idx is None else (f[idx], yB[idx], binB[idx])
        _, a, n = binned_auc(ff, yy, bb, cfg["min_per_class"])
        return float((a * n).sum() / n.sum())

    for site in sites:
        zs = StandardScaler().fit(R[site][A])
        feats = {"score": S,
                 f"score+offcurve_pcs{cfg['off_pcs']}": np.c_[S, Q[site]],
                 "score+offcurve_full": np.c_[S, zs.transform(R[site])]}
        outs = {}
        for fname, F in feats.items():
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            outs[fname] = clf.fit(F[A], y[A]).decision_function(F[B])
        # control: labels shuffled inside each score bin of half A (keeps the score's own
        # information, removes any link between the off-curve part and the label)
        yperm = y.copy()
        prng = np.random.default_rng(seed + 1)
        for b in np.unique(sbin[A]):
            ii = np.flatnonzero(A & (sbin == b))
            yperm[ii] = y[prng.permutation(ii)]
        F = feats["score+offcurve_full"]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        outs["control_shuffled_in_bins"] = clf.fit(F[A], yperm[A]).decision_function(F[B])
        base = outs["score"]
        for fname, f in outs.items():
            ids, a, n = binned_auc(f, yB, binB, cfg["min_per_class"])
            row = {"site": site, "model": fname, "auc_half_b": float(roc_auc_score(yB, f)),
                   "within_bin_auc_weighted": float((a * n).sum() / n.sum()),
                   "n_bins_used": int(len(ids)), "jets_in_bins_used": int(n.sum())}
            if fname != "score":
                diffs = [wmean_bin_auc(f, i) - wmean_bin_auc(base, i) for i in boot_idx]
                row["gain_within_bin_vs_score"] = row["within_bin_auc_weighted"] - \
                    wmean_bin_auc(base)
                row["gain_ci_lo"], row["gain_ci_hi"] = (float(np.quantile(diffs, 0.025)),
                                                        float(np.quantile(diffs, 0.975)))
            lrows.append(row)
            for b_, a_, n_ in zip(ids, a, n, strict=True):
                sel = binB == b_
                binrows.append({"site": site, "model": fname, "bin": int(b_),
                                "score_median": float(np.median(s[B][sel])),
                                "frac_top": float(yB[sel].mean()), "n": int(n_),
                                "auc": float(a_)})
        log(f"{site}: label test done")
    lab = pd.DataFrame(lrows)
    lab.to_csv(out / "offcurve_label.csv", index=False, float_format="%.5f")
    labb = pd.DataFrame(binrows)
    labb.to_csv(out / "offcurve_label_bins.csv", index=False, float_format="%.5f")
    print(lab.round(4).to_string())
    summary["offcurve_label"] = lrows

    # ── step 4c: the QCD lead, off-curve size vs |ParT − surrogate| with mass held fixed ──
    qrows = []
    mi = DRIVERS.index("mass")
    for site in sites:
        for cname, c in CLASSES:
            m = B & (y == c)
            od, ad, mass = offd[site][m], np.abs(dis[m]), Obs[m, mi]
            row = {"site": site, "class": cname,
                   "rho_plain": rank_partial(od, ad, None),
                   "rho_mass_fixed": rank_partial(od, ad, mass),
                   "rho_mass_score_fixed": rank_partial(od, ad, np.c_[mass, s[m]]),
                   "rho_all18_fixed": rank_partial(od, ad, Obs[m][:, :len(OBSERVABLES)]),
                   "rho_signed_mass_fixed": rank_partial(od, dis[m], mass),
                   "rho_offsize_mass": rho(od, mass), "rho_absdis_mass": rho(ad, mass)}
            dec = pd.qcut(mass, 10, labels=False, duplicates="drop")
            row["rho_within_mass_deciles_mean"] = float(np.mean(
                [rho(od[dec == k], ad[dec == k]) for k in np.unique(dec)]))
            terc = pd.qcut(mass, 3, labels=False)
            for k, tname in enumerate(("light", "middle", "heavy")):
                t = terc == k
                row[f"rho_{tname}_mass_third"] = rank_partial(od[t], ad[t], None)
                row[f"rho_{tname}_mass_third_score_fixed"] = rank_partial(od[t], ad[t], s[m][t])
            bo = np.random.default_rng(seed + 2)
            n = int(m.sum())
            bs = []
            for _ in range(cfg["n_boot"]):
                i = bo.integers(0, n, n)
                bs.append(rank_partial(od[i], ad[i], mass[i]))
            row["rho_mass_fixed_ci_lo"] = float(np.quantile(bs, 0.025))
            row["rho_mass_fixed_ci_hi"] = float(np.quantile(bs, 0.975))
            qrows.append(row)
    qt = pd.DataFrame(qrows)
    qt.to_csv(out / "qcd_lead.csv", index=False, float_format="%.4f")
    print(qt.round(3).to_string())
    summary["qcd_lead"] = qrows

    # ── step 4d: Cls0 vs Cls1 off-curve part ──
    blk = []
    if len(sites) >= 2:
        s0, s1 = sites[0], sites[1]
        k = cfg["off_pcs"]
        U0 = np.linalg.svd(R[s0][A] - R[s0][A].mean(0), full_matrices=False)[2][:k]
        U1 = np.linalg.svd(R[s1][A] - R[s1][A].mean(0), full_matrices=False)[2][:k]
        cosines = np.linalg.svd(U0 @ U1.T, compute_uv=False)
        lin = Ridge(alpha=1e-3).fit(R[s0][A], R[s1][A])
        pred = lin.predict(R[s0][B])
        tot = float(((R[s1][B] - R[s1][B].mean(0)) ** 2).sum())
        r2_lin = 1 - float(((R[s1][B] - pred) ** 2).sum()) / tot
        for cname, c in CLASSES:
            m = B & (y == c)
            blk.append({"class": cname,
                        "rho_offsize_cls0_cls1": rho(offd[s0][m], offd[s1][m]),
                        "median_offsize_cls0": float(np.median(offd[s0][m])),
                        "median_offsize_cls1": float(np.median(offd[s1][m])),
                        "median_tokennorm_cls0": float(np.median(np.linalg.norm(X[s0][m], axis=1))),
                        "median_tokennorm_cls1": float(np.median(np.linalg.norm(X[s1][m], axis=1))),
                        "r2_cls1_offcurve_from_cls0_linear_pooled": r2_lin,
                        "subspace_cosines_top_pcs": " ".join(f"{v:.3f}" for v in cosines)})
        pd.DataFrame(blk).to_csv(out / "offcurve_blocks.csv", index=False, float_format="%.5g")
        print(pd.DataFrame(blk).to_string())
    summary["offcurve_blocks"] = blk

    # ── sensitivity: the off-curve numbers under a coarser and a finer score curve ──
    sens = []
    for knots in [cfg["score_knots"], *cfg["sensitivity_knots"]]:
        for site in sites:
            r_ = ScoreCurve(knots).fit(X[site][A], s[A]).residual(X[site], s)
            od_ = np.linalg.norm(r_, axis=1)
            xb = X[site][B] - X[site][B].mean(0)
            row = {"score_knots": knots, "site": site,
                   "offcurve_share": float(((r_[B] - r_[B].mean(0)) ** 2).sum() / (xb ** 2).sum())}
            m = B & (y == 0)
            row["qcd_rho_mass_fixed"] = rank_partial(od_[m], np.abs(dis[m]), Obs[m, mi])
            Sk = score_basis(s[A], knots).transform(s[:, None])
            zs = StandardScaler().fit(r_[A])
            outs_ = {}
            for fname, F in (("score", Sk), ("full", np.c_[Sk, zs.transform(r_)])):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
                outs_[fname] = clf.fit(F[A], y[A]).decision_function(F[B])
            row["label_gain_within_bin"] = wmean_bin_auc(outs_["full"]) - wmean_bin_auc(
                outs_["score"])
            sens.append(row)
    pd.DataFrame(sens).to_csv(out / "sensitivity_knots.csv", index=False, float_format="%.6g")
    print(pd.DataFrame(sens).to_string())
    summary["sensitivity_knots"] = sens

    # ── figures ──
    show = np.flatnonzero(B)
    show = rng.choice(show, min(15000, len(show)), replace=False)
    fig, axes = plt.subplots(1, len(sites), figsize=(5.6 * len(sites), 4.6), squeeze=False)
    for i, site in enumerate(sites):
        ax = axes[0, i]
        sc_ = ax.scatter(P[site][show, 0], P[site][show, 1], c=np.clip(s[show], -10, 10), s=2,
                         cmap="coolwarm", rasterized=True)
        ax.plot(nodes[site][:, 0], nodes[site][:, 1], "k-", lw=1, label="curve (half A)")
        r_ = cur[(cur.site == site)].set_index("class")["rho_position_score"]
        ax.set(xlabel="PC1", ylabel="PC2",
               title=f"{site}: position vs score ρ {r_['top']:.3f} (top), {r_['qcd']:.3f} (QCD)")
        ax.legend(loc="lower left", fontsize=7)
        fig.colorbar(sc_, ax=ax, label="ParT score (logit, clipped at ±10)")
    fig.tight_layout()
    fig.savefig(out / "fig_curve.png")
    plt.close(fig)

    cols = [(cn, st_) for cn, _ in CLASSES for st_ in sites]
    M = wide[cols].to_numpy()
    fig, ax = plt.subplots(figsize=(5.2, 0.3 * len(DRIVERS) + 1.4))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(DRIVERS)), DRIVERS, fontsize=7)
    ax.set_xticks(range(len(cols)), [f"{'top' if cn == 'top' else 'QCD'}\n{st_}"
                                     for cn, st_ in cols], fontsize=7)
    ax.grid(False)
    for (rr, cc), v in np.ndenumerate(M):
        ax.text(cc, rr, f"{v:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="Spearman ρ with curve position (half B)")
    ax.set_title("What sets position along the curve, by class and block")
    fig.tight_layout()
    fig.savefig(out / "fig_drivers.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, len(sites), figsize=(5.6 * len(sites), 8), squeeze=False)
    for i, site in enumerate(sites):
        ax = axes[0, i]
        for fname, sty in (("score", "-"), ("score+offcurve_full", "-"),
                           ("control_shuffled_in_bins", ":")):
            t = labb[(labb.site == site) & (labb.model == fname)]
            ax.plot(t.score_median, t.auc, sty, marker="o", ms=3, label=fname)
        ax.axhline(0.5, color="grey", lw=0.8)
        ax.set(xlabel="ParT score (median in bin)", ylabel="top-vs-QCD AUC inside the bin",
               title=f"{site}: label information inside narrow score bins (half B)")
        ax.legend(fontsize=7)
        ax = axes[1, i]
        m = B & (y == 0)
        mass = Obs[m, mi]
        terc = pd.qcut(mass, 3, labels=["light", "middle", "heavy"])
        ad = np.abs(dis[m])
        for tname in ("light", "middle", "heavy"):
            sel = np.asarray(terc == tname)
            q = pd.qcut(ad[sel], 10, labels=False, duplicates="drop")
            g = pd.DataFrame({"q": q, "ad": ad[sel], "od": offd[site][m][sel]}).groupby("q")
            ax.plot(g.ad.median(), g.od.median(), marker="o", ms=3, label=f"{tname} third of mass")
        ax.set(xscale="log", xlabel="|ParT − surrogate| (deciles, half B QCD jets)",
               ylabel="median off-curve size",
               title=f"{site}: QCD off-curve size vs disagreement, mass held in thirds")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_offcurve.png")
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    write_run_info(out, args.config, b1_surrogate_scores=cfg["b1_surrogate_scores"])
    log(f"done → {out}")


if __name__ == "__main__":
    main()
