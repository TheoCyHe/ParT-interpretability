"""Tables for B4.md from the attribution run and the half-B effects runs.

Usage: python scripts/b4_report.py --attr <b4_attr run> --effects <b4_effects run (trained)>
           [--random <b4_effects run (random)>] [--sweep <b4_effects run (sweep)>]
           [--half-a-scans results/rq3/part_seed0/discovery/job35399959] --out <dir>
Writes CSV tables to --out and prints markdown-ready summaries.
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B4")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from jetsae.analysis_data import codes_dir  # noqa: E402
from jetsae.rq3 import percentile_of  # noqa: E402
from jetsae.rq3_freeze3 import p_value, two_sided_pool  # noqa: E402

CLASSES = ("top", "qcd")
LINK = {"top": "shrink_tau32_top", "qcd": "shrink_mass_qcd"}


def fs4_members(site: str = "L4") -> set[int]:
    f = pd.read_csv("results/atlas/part_seed0/discovery/structure_fs4_groups.csv")
    f = f[(f.site == site) & (f.part_run == "part_seed0") & (f.dictionary == "sae")]
    return {int(x) for s in f.latents for x in s.split()}


def spot_check(attr: pd.DataFrame, scan: pd.DataFrame, half: str) -> tuple[list, list]:
    rows, misses = [], []
    for site, sg in scan.groupby("site"):
        for c in CLASSES:
            a = attr[(attr.key == site) & (attr["class"] == c)].set_index("latent")
            s = sg.set_index("latent")
            j = s.index.intersection(a.index)
            pred, real = -a.loc[j, "mean_attr"], s.loc[j, f"dmean_{c}"]
            rows.append({"half": half, "site": site, "class": c, "n_latents": len(j),
                         "spearman_signed": float(spearmanr(pred, real).statistic),
                         "spearman_abs": float(spearmanr(a.loc[j, "mean_abs_attr"],
                                                         s.loc[j, f"dabs_{c}"]).statistic),
                         "pearson_signed": float(np.corrcoef(pred, real)[0, 1]),
                         "slope_real_on_pred": float(np.polyfit(pred, real, 1)[0])})
            ra = a.loc[j, "mean_abs_attr"].rank(ascending=False)
            rr = s.loc[j, f"dabs_{c}"].rank(ascending=False)
            for lat in j[((ra <= 20) & (rr > 100)) | ((rr <= 20) & (ra > 100))]:
                misses.append({"half": half, "site": site, "class": c, "latent": int(lat),
                               "attr_rank": int(ra[lat]), "real_rank": int(rr[lat]),
                               "pred_dmean": float(pred[lat]),
                               "real_dmean": float(real[lat]),
                               "real_dabs": float(s.loc[lat, f"dabs_{c}"])})
    return rows, misses


def pool_table(top: pd.DataFrame, scan: pd.DataFrame, rates: pd.DataFrame, n_pool: int,
               fs4: dict, qual: dict) -> pd.DataFrame:
    rows = []
    for r in top.to_dict("records"):
        site, c, j = r["site"], r["class"], int(r["latent"])
        sg = scan[scan.site == site].set_index("latent")
        rate = rates[(rates.site == site) & (rates["class"] == c)].set_index("latent").rate
        rate = rate.reindex(range(rate.index.max() + 1)).fillna(0).to_numpy()
        pool, info = two_sided_pool(rate, j, n_pool)
        pool = [p for p in pool if p in sg.index]
        out = {"site": site, "class": c, "rank_attr": r["rank"], "latent": j,
               "mean_attr_A": r["mean_attr"], "mean_abs_attr_A": r["mean_abs_attr"],
               "attr_per_firing_A": r["attr_per_firing"], "rate_B": rate[j],
               "fs4_member": j in fs4.get(site, set()),
               "qualifies": qual.get(site, {}).get(j), **info}
        for m in (f"dmean_{c}", f"dabs_{c}", f"dabs_per_size_{c}", LINK[c]):
            v = sg.loc[j, m]
            ctrl = sg.loc[pool, m].to_numpy()
            if m.startswith("dmean"):
                v, ctrl = abs(v), np.abs(ctrl)
            allv = sg[m].abs() if m.startswith("dmean") else sg[m]
            out[m] = sg.loc[j, m]
            out[f"{m}:pool_pct"] = percentile_of(v, ctrl)
            out[f"{m}:site_rank"] = int((allv > v).sum() + 1)
        rows.append(out)
    return pd.DataFrame(rows)


def seven_of_ten(scan4: pd.DataFrame, rates: pd.DataFrame, fs4: set, rng, n_sets=10000,
                 k=20, n_pool=50) -> pd.DataFrame:
    """Count fs4 members among the top 10 L4 latents (pilot statistic: mean |Δscore| averaged
    over classes), against random sets matched member by member on firing rate (both classes'
    tokens), for three rankings."""
    from jetsae.bottomup import matched_groups_sequential

    s = scan4.set_index("latent")
    r = rates[rates.site == "L4"].pivot(index="latent", columns="class", values="rate")
    rate = r.reindex(range(int(r.index.max()) + 1)).fillna(0).mean(axis=1).to_numpy()
    raw = (s.dabs_top + s.dabs_qcd) / 2
    per_size = (s.dabs_per_size_top.fillna(0) + s.dabs_per_size_qcd.fillna(0)) / 2
    adj = {}
    for j in s.index:
        pool, _ = two_sided_pool(rate, int(j), n_pool)
        pool = [p for p in pool if p in s.index]
        adj[j] = np.log(raw[j] + 1e-12) - np.median(np.log(raw[pool] + 1e-12))
    adj = pd.Series(adj)
    rows = []
    for name, score in (("raw mean |Δscore|", raw), ("per unit of edit size", per_size),
                        ("relative to its firing-rate pool", adj)):
        top10 = [int(x) for x in score.sort_values(ascending=False).index[:10]]
        n_fs4 = sum(j in fs4 for j in top10)
        G = matched_groups_sequential(rate, top10, n_sets, k, rng)
        null = np.array([sum(int(x) in fs4 for x in g) for g in G])
        rows.append({"ranking": name, "top10": " ".join(map(str, top10)), "n_fs4": n_fs4,
                     "null_mean": null.mean(), "null_q95": np.percentile(null, 95),
                     "null_max": null.max(), "p": p_value(n_fs4, null)})
    return pd.DataFrame(rows)


def vs_controls(runs: pd.DataFrame, by: list[str], outcomes: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in runs.groupby(by, sort=False):
        t = g[g.role == "target"]
        if t.empty:
            continue
        t = t.iloc[0]
        c = g[g.role == "control"]
        r = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        r["n_controls"] = len(c)
        for o in outcomes:
            r[o] = t[o]
            if len(c):
                ctrl = c[o].to_numpy()
                v, cc = (abs(t[o]), np.abs(ctrl)) if o.startswith("dmean") else (t[o], ctrl)
                r[f"{o}:ctrl_median"] = float(np.median(ctrl))
                r[f"{o}:ctrl_q95"] = float(np.percentile(ctrl, 95))
                r[f"{o}:pct"] = percentile_of(v, cc)
                r[f"{o}:p"] = p_value(v, cc)
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--attr", required=True)
    ap.add_argument("--effects", default=None)
    ap.add_argument("--random", default=None)
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--half-a-scans", default="results/rq3/part_seed0/discovery/job35399959")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pool", type=int, default=50)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 70)
    rng = np.random.default_rng(42)
    A = Path(args.attr)
    lat = pd.read_csv(A / "attr_latents.csv.gz")
    terms = pd.read_csv(A / "attr_terms.csv")
    tops = pd.read_csv(A / "top_latents.csv")
    fs4 = {s: fs4_members(s) for s in ("L3", "L4")}
    qual = {}
    for s in ("L0", "L1", "L2", "L3", "L4"):
        q = codes_dir() / "qualifying" / f"{s}.csv"
        if q.exists():
            qual[s] = pd.read_csv(q).set_index("latent").qualifies.to_dict()

    print("## attribution terms (mean per jet)")
    print(terms.to_string(index=False))
    terms.to_csv(out / "terms.csv", index=False)

    # ranking stability across halves
    rows = []
    tr = lat[lat.model == "part_seed0"]
    for (key, c), g in tr[tr.key.isin(["L0", "L1", "L2", "L3", "L4"])].groupby(["key", "class"]):
        a = g[g.half == "A"].set_index("latent").mean_abs_attr
        b = g[g.half == "B"].set_index("latent").mean_abs_attr
        ta, tb = set(a.nlargest(10).index), set(b.nlargest(10).index)
        rows.append({"site": key, "class": c, "spearman_A_B": float(spearmanr(a, b).statistic),
                     "top10_overlap": len(ta & tb),
                     "top1_share_of_abs": float(a.max() / a.sum())})
    stab = pd.DataFrame(rows)
    stab.to_csv(out / "ranking_halves.csv", index=False, float_format="%.4g")
    print("\n## ranking: half A vs half B\n" + stab.to_string(index=False))

    # top latents with cross-seed partners
    t0 = tops[(tops.model == "part_seed0") & (tops.ranking == "mean_abs_attr")
              & tops.key.isin(["L0", "L1", "L2", "L3", "L4"])]
    t0 = t0[t0["rank"] <= 10].copy()
    t0["fs4_member"] = [j in fs4.get(s, set()) for s, j in zip(t0.site, t0.latent, strict=True)]
    t0["qualifies"] = [qual.get(s, {}).get(j) for s, j in zip(t0.site, t0.latent, strict=True)]
    part = []
    for s in ("L3", "L4"):
        q = codes_dir() / "qualifying" / f"{s}.csv"
        if not q.exists():
            continue
        qq = pd.read_csv(q).set_index("latent")
        for k in (1, 2):
            sk = lat[(lat.model == "part_seed0") & (lat.half == "A") & (lat.key == f"{s}/s{k}")]
            for c in CLASSES:
                rk = sk[sk["class"] == c].set_index("latent").mean_abs_attr.rank(ascending=False)
                for r in t0[(t0.site == s) & (t0["class"] == c)].itertuples():
                    pn = int(qq.loc[r.latent, f"partner_s{k}"])
                    part.append({"site": s, "class": c, "latent": r.latent, "seed": k,
                                 "partner": pn, "dec_cos": qq.loc[r.latent, f"dec_cos_s{k}"],
                                 "act_corr": qq.loc[r.latent, f"act_corr_s{k}"],
                                 "partner_attr_rank": int(rk[pn]) if pn >= 0 else None})
    part = pd.DataFrame(part)
    part.to_csv(out / "partners.csv", index=False, float_format="%.4g")
    t0.to_csv(out / "top_latents.csv", index=False, float_format="%.5g")
    print("\n## top 10 by mean |attribution| (half A)")
    print(t0[["site", "class", "rank", "latent", "mean_attr", "mean_abs_attr", "attr_per_firing",
              "rate", "fs4_member", "qualifies"]].to_string(index=False))
    if len(part):
        print("\n## cross-seed partners\n" + part.to_string(index=False))

    # spot check on half A (existing scans) and half B
    sa = pd.concat([pd.read_csv(Path(args.half_a_scans) / f"scan_{s}.csv") for s in ("L3", "L4")])
    rows, misses = spot_check(tr[tr.half == "A"], sa, "A")
    if args.effects:
        E = Path(args.effects)
        sb = pd.concat([pd.read_csv(E / f"scan_{s}.csv") for s in ("L3", "L4")
                        if (E / f"scan_{s}.csv").exists()])
        r2, m2 = spot_check(tr[tr.half == "B"], sb, "B")
        rows += r2
        misses += m2
    pd.DataFrame(rows).to_csv(out / "spot_check.csv", index=False, float_format="%.4g")
    pd.DataFrame(misses).to_csv(out / "spot_check_misses.csv", index=False, float_format="%.4g")
    print("\n## spot check: attribution vs real switch-off\n" + pd.DataFrame(rows).to_string(
        index=False))
    print(f"large misses: {len(misses)}")
    if misses:
        print(pd.DataFrame(misses).to_string(index=False))

    if args.effects:
        E = Path(args.effects)
        rates = pd.read_csv(E / "rates.csv")
        t34 = t0[t0.site.isin(["L3", "L4"])]
        pt = pool_table(t34, sb, rates, args.n_pool, fs4, qual)
        pt.to_csv(out / "pools.csv", index=False, float_format="%.5g")
        print("\n## top latents on half B vs firing-rate pools")
        show = ["site", "class", "rank_attr", "latent", "rate_B", "fs4_member", "qualifies",
                "n_above", "n_below"]
        for c in ("dmean", "dabs_per_size"):
            show += [x for x in pt.columns if x.startswith(c)]
        print(pt[show].to_string(index=False))
        s7 = seven_of_ten(sb[sb.site == "L4"], rates, fs4["L4"], rng)
        s7.to_csv(out / "seven_of_ten.csv", index=False, float_format="%.4g")
        print("\n## '7 of 10' test (half B)\n" + s7.to_string(index=False))
        runs = pd.read_csv(E / "runs.csv.gz")
        cu = runs[runs.step == "curves"]
        if len(cu):
            outs = ["dmean_top", "dabs_top", "dmean_qcd", "dabs_qcd", "shrink_tau32_top",
                    "shrink_mass_qcd", "d_auc"]
            cv = vs_controls(cu, ["site", "cls", "n"], outs)
            cv.to_csv(out / "curves.csv", index=False, float_format="%.5g")
            print("\n## cumulative switch-off curves")
            for c in CLASSES:
                cols = ["site", "cls", "n", "n_controls", f"dmean_{c}", f"dmean_{c}:ctrl_median",
                        f"dmean_{c}:pct", f"dabs_{c}", f"dabs_{c}:pct", LINK[c],
                        f"{LINK[c]}:ctrl_q95", f"{LINK[c]}:pct", "d_auc", "d_auc:pct"]
                print(cv[cv.cls == c][cols].to_string(index=False))
        fa = runs[runs.step == "faithful"]
        if len(fa):
            rows = []
            for site in fa.site.unique():
                none = fa[(fa.site == site) & (fa.role == "none")].iloc[0]
                for c in CLASSES:
                    for n in sorted(fa[(fa.site == site) & (fa.cls == c)].n.dropna().unique()):
                        k = fa[(fa.site == site) & (fa.cls == c) & (fa.n == n)
                               & (fa.role == "keep_only")].iloc[0]
                        a = fa[(fa.site == site) & (fa.cls == c) & (fa.n == n)
                               & (fa.role == "mean_ablated")].iloc[0]
                        m0 = none[f"dmean_{c}"]
                        rows.append({"site": site, "class": c, "n": int(n),
                                     "none_dmean": m0, "none_d_auc": none.d_auc,
                                     "faithfulness_mean": (k[f"dmean_{c}"] - m0) / (0 - m0),
                                     "completeness_mean": (0 - a[f"dmean_{c}"]) / (0 - m0),
                                     "faithfulness_auc": (k.d_auc - none.d_auc) / (0 - none.d_auc),
                                     "completeness_auc": (0 - a.d_auc) / (0 - none.d_auc),
                                     "keep_dabs": k[f"dabs_{c}"], "ablate_dabs": a[f"dabs_{c}"]})
            ft = pd.DataFrame(rows)
            ft.to_csv(out / "faithfulness.csv", index=False, float_format="%.4g")
            print("\n## faithfulness / completeness (mean ablation)\n" + ft.to_string(index=False))
        gr = runs[runs.step == "group"]
        if len(gr):
            gcols = ["id", "role", "dmean_top", "dabs_top", "size_top", "shrink_tau32_top",
                     "dmean_qcd", "shrink_mass_qcd", "d_auc"]
            gr[gcols].to_csv(out / "group_parts.csv", index=False, float_format="%.5g")
            print("\n## #565 group: parts of the span removal (half B)\n"
                  + gr[gcols].to_string(index=False))
            pj = pd.read_csv(E / "group_perjet.csv")
            print(pj.T.to_string())
        if (E / "regress.csv").exists():
            rg = pd.read_csv(E / "regress.csv")
            rg[["target", "class", "r2_observables", "leftover_top"]].to_csv(
                out / "regress.csv", index=False, float_format="%.4g")
            print("\n## regressions\n" + rg[["target", "class", "r2_observables",
                                              "leftover_top"]].to_string(index=False))

    if args.random:
        R = Path(args.random)
        rt = tops[(tops.model == "part_random_s0") & (tops.ranking == "mean_abs_attr")
                  & tops.key.isin(["L3", "L4"]) & (tops["rank"] <= 10)]
        rs = pd.concat([pd.read_csv(R / f"scan_{s}.csv") for s in ("L3", "L4")])
        rp = pool_table(rt, rs, pd.read_csv(R / "rates.csv"), args.n_pool, {}, {})
        rp.to_csv(out / "random_pools.csv", index=False, float_format="%.5g")
        print("\n## random-weight ParT: top latents vs pools")
        pc = [c for c in rp.columns if c.endswith(":pool_pct") or c.endswith(":site_rank")]
        print(rp[["site", "class", "rank_attr", "latent", "mean_abs_attr_A", "rate_B", *pc]]
              .to_string(index=False))
        rterm = terms[terms.model == "part_random_s0"]
        rl = lat[(lat.model == "part_random_s0") & lat.key.isin(["L3", "L4"])]
        conc = rl.groupby(["key", "class"]).mean_abs_attr.apply(
            lambda v: v.nlargest(10).sum() / v.sum()).rename("top10_share").reset_index()
        tl = tr[(tr.half == "A") & tr.key.isin(["L3", "L4"])].groupby(["key", "class"]) \
            .mean_abs_attr.apply(lambda v: v.nlargest(10).sum() / v.sum()) \
            .rename("top10_share_trained").reset_index()
        print(conc.merge(tl, on=["key", "class"]).to_string(index=False))
        print(rterm.to_string(index=False))

    if args.sweep:
        S = Path(args.sweep)
        sw = pd.read_csv(S / "runs.csv.gz")
        sw = sw[sw.step == "sweep"]
        done = sw[sw.role != "skipped"]
        outs = ["dmean_top", "dabs_top", "dabs_per_size_top", "dmean_qcd", "dabs_qcd",
                "dabs_per_size_qcd", "shrink_tau32_top", "shrink_mass_qcd"]
        sv = vs_controls(done, ["site", "seed_latent", "cls", "threshold", "group_size"], outs)
        sv.to_csv(out / "sweep.csv", index=False, float_format="%.5g")
        sk = sw[sw.role == "skipped"][["site", "seed_latent", "cls", "threshold", "group_size",
                                       "group_size_abs"]]
        sk.to_csv(out / "sweep_skipped.csv", index=False)
        print("\n## decoder-similarity sweep")
        for c in CLASSES:
            cols = ["site", "seed_latent", "threshold", "group_size", "n_controls",
                    f"dmean_{c}", f"dmean_{c}:pct", f"dabs_per_size_{c}",
                    f"dabs_per_size_{c}:pct", LINK[c], f"{LINK[c]}:pct"]
            print(sv[sv.cls == c][cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
