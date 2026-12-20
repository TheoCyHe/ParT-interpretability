"""C1: where the exception latents fire, what they follow, and how particle-specific / on-off they
are, each against 50 SAE latents of the same site with the nearest firing rate. Discovery only.

Targets (configs/bottomup/c1.yaml): L3 #64 (leading-particle share), L3 #60 (τ₃₂, contrast),
the L1 leading-share group #503, #645, #995, and Josh's Dec 5 addition L4 #377 and #982 (QCD-jet
mass in B4; provisional). Definitions are in ``jetsae.c1``.

Usage: python scripts/c1_exceptions.py --config configs/bottomup/c1.yaml [--n-jets N]
           [--out DIR]

Outputs (default results/atlas/part_seed0/discovery/c1/):
  metrics.csv        one row per (latent, class): targets and their pools
  tuning.csv         targets: Spearman ρ of every summary with every observable, per class
  summary.csv        targets: main numbers with pool median / q95 / percentile and bootstrap CIs
  cofiring.csv       token-level co-firing between targets (across sites), per class
  jet_corr.csv       jet-level correlation between targets' best summaries, per class
  partials.csv       targets' best summary vs y given z (config cross_partials), per class
  tuning_curves.csv  targets and pool: standardized best summary in deciles of the target
  fig_where.png, fig_discrete.png, fig_tuning.png; run_info.json, config copy
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jetsae.analysis_data import (  # noqa: E402
    INACTIVE,
    load_code_tables,
    load_jet_observables,
    load_token_observables,
    open_codes,
)
from jetsae.c1 import (  # noqa: E402
    SUMMARIES,
    binned_share,
    jet_tables,
    latent_entries,
    partial_spearman_cols,
    percentile_in_pool,
    rate_pool,
    spearman_cols,
    top1_share,
)
from jetsae.guard import declare_analysis  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402

CLASSES = {"top": 1, "qcd": 0}
ONE = ("lead", "max")          # single-particle summaries
GRADED = ("mean", "ptw")       # whole-jet graded summaries
ONOFF = ("count", "frac_on")   # on/off-only summaries


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_inputs(cfg: dict, n_jets: int | None):
    split = cfg["split"]
    tokens, jets = load_code_tables(split)
    obs = load_jet_observables(split)
    tobs = load_token_observables(split)
    if n_jets is not None:
        jets, obs = jets.iloc[:n_jets], obs.iloc[:n_jets]
        keep = tokens["jet_id"].isin(jets["jet_id"]).to_numpy()
        tokens, tobs = tokens[keep], tobs[keep]
    if not (np.array_equal(jets.jet_id, obs.jet_id)
            and np.array_equal(tokens.jet_id.to_numpy(), tobs.jet_id.to_numpy())
            and np.array_equal(tokens["rank"].to_numpy(), tobs["rank"].to_numpy())):
        raise RuntimeError("export tables and observables are not in the same order")
    return tokens.reset_index(drop=True), jets.reset_index(drop=True), obs, \
        tobs.reset_index(drop=True)


def best_of(rhos: dict[str, float], names) -> float:
    return max(abs(rhos[s]) for s in names)


def latent_jet_stats(jt: dict, c: int, sel: np.ndarray, y: np.ndarray, z: np.ndarray | None
                     ) -> dict[str, float]:
    """Spearman ρ of each summary of column c with target y on jets ``sel``, the three
    best-of groups, their ratios, and the partial ρ of the best summary given z."""
    X = np.stack([jt[s][sel, c] for s in SUMMARIES], 1)
    r = dict(zip(SUMMARIES, spearman_cols(X, y[sel]), strict=True))
    out = {f"rho_{s}": float(r[s]) for s in SUMMARIES}
    r_one, r_gr, r_oo = best_of(r, ONE), best_of(r, GRADED), best_of(r, ONOFF)
    best = max(SUMMARIES, key=lambda s: abs(r[s]))
    out.update(best_summary=best, rho_best=float(abs(r[best])), r_one=r_one, r_graded=r_gr,
               r_onoff=r_oo,
               one_vs_graded=r_one / r_gr if r_gr > 0 else np.nan,
               onoff_vs_best=r_oo / max(r_one, r_gr) if max(r_one, r_gr) > 0 else np.nan)
    if z is not None:
        out["partial_best"] = float(abs(partial_spearman_cols(
            jt[best][sel, c][:, None], y[sel], z[sel])[0]))
    return out


def run_site(site, items, cfg, ctx, rng):
    """All rows for one site: targets and their pools."""
    t0 = time.time()
    codes = open_codes(site, cfg["split"]).head(ctx["n_jets"])
    if codes.n_tokens != len(ctx["rank"]):
        raise RuntimeError(f"{site}: codes and token table disagree on token count")
    idx = np.asarray(codes.idx)
    flat = idx.reshape(-1)
    live = flat != INACTIVE
    freq = np.bincount(flat[live].astype(np.int64), minlength=codes.n_latents) / codes.n_tokens
    tgt_ids = {it["latent"] for it in items}
    pools = {it["latent"]: rate_pool(freq, it["latent"], tgt_ids, cfg["pool_size"])
             for it in items}
    lat = np.array(sorted(tgt_ids | {int(j) for p in pools.values() for j in p}))
    col_of = {int(j): i for i, j in enumerate(lat)}
    tok, col, v = latent_entries(idx, codes.val, lat)
    del idx, flat, live
    log(f"{site}: {len(lat)} latents, {len(tok):,} firings ({time.time() - t0:.0f} s)")

    tj, rank, ptw = ctx["token_jet"], ctx["rank"], ctx["ptw"]
    jt = jet_tables(tok, col, v, tj, rank, ptw, ctx["n_jets"], len(lat), ctx["mult"])
    t1 = top1_share(jt)
    tok_lab = ctx["label"][tj]
    rows, on_tok = [], {}
    for cname, cl in CLASSES.items():
        jsel = ctx["jet_ok"] & (ctx["label"] == cl)
        tmask = tok_lab == cl
        n_tok_c = int(tmask.sum())
        n_r0_c = int((tmask & (rank == 0)).sum())
        ec = tok_lab[tok] == cl
        tk, cc, vv = tok[ec], col[ec], v[ec]
        sh_rank = binned_share(tk, cc, vv, rank, cfg["rank_edges"], len(lat))
        sh_pt = binned_share(tk, cc, vv, ctx["pt_frac"], cfg["ptfrac_edges"], len(lat))
        sh_dr = binned_share(tk, cc, vv, ctx["dr"], cfg["dr_edges"], len(lat))
        sh_sj = binned_share(tk, cc, vv, ctx["subjet3"].astype(float), [-1, 0, 1, 2], len(lat))
        n_on = np.bincount(cc, minlength=len(lat))
        n_on_r0 = np.bincount(cc[rank[tk] == 0], minlength=len(lat))
        # token-level correlations on a fixed subset of jets of this class (all their particles)
        tsub = ctx["tok_sub"][cname]
        pos = np.full(len(rank), -1, np.int64)
        pos[tsub] = np.arange(len(tsub))
        es = pos[tk] >= 0
        A = np.zeros((len(tsub), len(lat)), np.float32)
        A[pos[tk[es]], cc[es]] = vv[es]
        rho_ptf = spearman_cols(A, ctx["pt_frac"][tsub])
        rho_lead = spearman_cols(A, ctx["lead_frac_tok"][tsub])
        del A
        for it in items:
            tgt, target = it["latent"], it["target"]
            y = ctx["obs"][target].to_numpy(float)
            zname = cfg["partial_controls"].get(target)
            z = ctx["obs"][zname].to_numpy(float) if zname else None
            for role, members in (("target", [tgt]), ("pool", list(pools[tgt]))):
                for j in members:
                    c = col_of[int(j)]
                    fired = jt["count"][jsel, c] > 0
                    row = dict(site=site, latent=int(j), role=role, of=tgt, target=target,
                               cls=cname, freq_all=freq[j], tok_rate=n_on[c] / n_tok_c,
                               jet_rate=float(fired.mean()),
                               count_when_on=float(jt["count"][jsel, c][fired].mean())
                               if fired.any() else np.nan,
                               single_particle_jets=float((jt["count"][jsel, c][fired] == 1)
                                                          .mean()) if fired.any() else np.nan,
                               rank0_on_rate=n_on_r0[c] / n_r0_c,
                               rank0_share=sh_rank[c, 0],
                               top1_share_median=float(np.nanmedian(t1[jsel, c]))
                               if fired.any() else np.nan,
                               top1_share_mean=float(np.nanmean(t1[jsel, c]))
                               if fired.any() else np.nan,
                               tok_rho_ptfrac=rho_ptf[c], tok_rho_leadfrac=rho_lead[c])
                    for b, e in enumerate(cfg["rank_edges"]):
                        row[f"rank_{e}"] = sh_rank[c, b]
                    for b, e in enumerate(cfg["ptfrac_edges"]):
                        row[f"ptfrac_{e}"] = sh_pt[c, b]
                    for b, e in enumerate(cfg["dr_edges"]):
                        row[f"dr_{e}"] = sh_dr[c, b]
                    for b, nm in enumerate(["none", "sj1", "sj2", "sj3"]):
                        row[f"subjet_{nm}"] = sh_sj[c, b]
                    row.update(latent_jet_stats(jt, c, jsel, y, z))
                    rows.append(row)
        for it in items:
            c = col_of[it["latent"]]
            m = np.zeros(len(rank), bool)
            m[tok[col == c]] = True
            on_tok[(site, it["latent"])] = m
    log(f"{site}: done ({time.time() - t0:.0f} s)")
    return rows, jt, col_of, on_tok


def tuning_rows(site, items, jt, col_of, ctx, cols):
    out = []
    for it in items:
        c = col_of[it["latent"]]
        for cname, cl in CLASSES.items():
            sel = ctx["jet_ok"] & (ctx["label"] == cl)
            X = np.stack([jt[s][sel, c] for s in SUMMARIES], 1)
            for o in cols:
                y = ctx["obs"][o].to_numpy(float)[sel] if o != "score" else ctx["logit"][sel]
                r = spearman_cols(X, y)
                rho = {f"rho_{s}": float(x) for s, x in zip(SUMMARIES, r, strict=True)}
                out.append(dict(site=site, latent=it["latent"], cls=cname, observable=o, **rho))
    return out


def curves(site, items, jt, col_of, ctx, pools_rows, n_bins):
    """Decile means of each latent's best summary (standardized within class) against its
    target, for targets and pool members."""
    out = []
    for it in items:
        tgt, target = it["latent"], it["target"]
        for cname, cl in CLASSES.items():
            sel = ctx["jet_ok"] & (ctx["label"] == cl)
            y = ctx["obs"][target].to_numpy(float)[sel]
            b = np.minimum((np.argsort(np.argsort(y, kind="stable")) * n_bins) // len(y),
                           n_bins - 1)
            pr = pools_rows[(pools_rows.of == tgt) & (pools_rows.cls == cname)
                            & (pools_rows.site == site)]
            for _, r in pr.iterrows():
                x = jt[r.best_summary][sel, col_of[int(r.latent)]]
                sd = x.std()
                xs = (x - x.mean()) / sd if sd > 0 else x * 0
                m = np.bincount(b, weights=xs, minlength=n_bins) / np.bincount(b, minlength=n_bins)
                out += [dict(site=site, of=tgt, latent=int(r.latent), role=r.role, cls=cname,
                             target=target, summary=r.best_summary, bin=k, value=m[k])
                        for k in range(n_bins)]
    return out


def bootstrap(site, items, jt, col_of, ctx, metrics, n_boot, rng):
    """Bootstrap over jets (resampling) for each target's top-1 share median, rank-0 share of
    activation, r_one, r_graded, r_onoff: rows with 2.5 / 97.5 percentiles."""
    out = []
    for it in items:
        c, target = col_of[it["latent"]], it["target"]
        y_all = ctx["obs"][target].to_numpy(float)
        for cname, cl in CLASSES.items():
            sel = np.flatnonzero(ctx["jet_ok"] & (ctx["label"] == cl))
            t1 = jt["max"][sel, c] / np.where(jt["sum"][sel, c] > 0, jt["sum"][sel, c], np.nan)
            lead, tot = jt["lead"][sel, c], jt["sum"][sel, c]
            X = np.stack([jt[s][sel, c] for s in SUMMARIES], 1)
            y = y_all[sel]
            res = {k: [] for k in ("top1_share_median", "rank0_share", "r_one", "r_graded",
                                   "r_onoff")}
            for _ in range(n_boot):
                i = rng.integers(0, len(sel), len(sel))
                res["top1_share_median"].append(np.nanmedian(t1[i]))
                res["rank0_share"].append(lead[i].sum() / tot[i].sum())
                r = dict(zip(SUMMARIES, spearman_cols(X[i], y[i]), strict=True))
                res["r_one"].append(best_of(r, ONE))
                res["r_graded"].append(best_of(r, GRADED))
                res["r_onoff"].append(best_of(r, ONOFF))
            for k, vals in res.items():
                lo, hi = np.nanpercentile(vals, [2.5, 97.5])
                out.append(dict(site=site, latent=it["latent"], cls=cname, metric=k,
                                ci_lo=lo, ci_hi=hi))
    return out


SUMMARY_METRICS = ("tok_rate", "jet_rate", "count_when_on", "single_particle_jets",
                   "rank0_share", "top1_share_median", "tok_rho_ptfrac", "tok_rho_leadfrac",
                   "rho_best", "partial_best", "r_one", "r_graded", "r_onoff", "one_vs_graded",
                   "onoff_vs_best")


def summarize(metrics: pd.DataFrame, boot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (site, tgt, cls), g in metrics.groupby(["site", "of", "cls"]):
        t = g[g.role == "target"].iloc[0]
        p = g[g.role == "pool"]
        for m in SUMMARY_METRICS:
            pv = p[m].to_numpy(float)
            b = boot[(boot.site == site) & (boot.latent == tgt) & (boot.cls == cls)
                     & (boot.metric == m)]
            rows.append(dict(site=site, latent=tgt, target=t.target, cls=cls, metric=m,
                             value=t[m], pool_median=np.nanmedian(pv),
                             pool_q95=np.nanpercentile(pv, 95) if np.isfinite(pv).any()
                             else np.nan,
                             pool_max=np.nanmax(pv) if np.isfinite(pv).any() else np.nan,
                             pctile_in_pool=percentile_in_pool(float(t[m]), pv),
                             ci_lo=b.ci_lo.iloc[0] if len(b) else np.nan,
                             ci_hi=b.ci_hi.iloc[0] if len(b) else np.nan))
    return pd.DataFrame(rows)


def cofiring(on_tok: dict, ctx) -> pd.DataFrame:
    rows = []
    keys = list(on_tok)
    for cname, cl in CLASSES.items():
        tm = ctx["label"][ctx["token_jet"]] == cl
        n = tm.sum()
        for a in keys:
            for b in keys:
                if a == b:
                    continue
                A, B = on_tok[a] & tm, on_tok[b] & tm
                pa, pb, pab = A.sum() / n, B.sum() / n, (A & B).sum() / n
                npmi = (np.log(pab / (pa * pb)) / -np.log(pab)) if pab > 0 else -1.0
                rows.append(dict(cls=cname, a=f"{a[0]} #{a[1]}", b=f"{b[0]} #{b[1]}",
                                 p_b_given_a=pab / pa if pa > 0 else np.nan, npmi=npmi))
    return pd.DataFrame(rows)


def figures(metrics, summary, curv, cfg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tg = metrics[metrics.role == "target"]
    order = list(dict.fromkeys(f"{r.site} #{r.latent}" for r in tg.itertuples()))
    colors = dict(zip(order, plt.get_cmap("tab10").colors, strict=False))
    groups = {}
    for it in cfg["targets"]:
        groups.setdefault(it["target"], []).append(f"{it['site']} #{it['latent']}")

    def rows_of(nm, cname):
        site, lat = nm.split(" #")
        return metrics[(metrics.site == site) & (metrics.of == int(lat)) & (metrics.cls == cname)]

    # Figure 1: where the activation sits, by p_T rank; one panel per target observable
    edges = cfg["rank_edges"]
    labels = ["0", "1-2", "3-5", "6-10", "11-20", "21-40", "41+"]
    rk = [f"rank_{e}" for e in edges]
    fig, axes = plt.subplots(2, len(groups), figsize=(4.5 * len(groups), 7), sharey=True,
                             squeeze=False)
    x = np.arange(len(edges))
    for i, cname in enumerate(CLASSES):
        for j, (tname, names) in enumerate(groups.items()):
            ax = axes[i, j]
            pool = pd.concat([rows_of(nm, cname) for nm in names])
            p = pool[pool.role == "pool"].drop_duplicates("latent")[rk].to_numpy()
            ax.fill_between(x, np.nanpercentile(p, 5, 0), np.nanpercentile(p, 95, 0),
                            color="0.88", label="pool 5-95%")
            ax.plot(x, np.nanmedian(p, 0), "--", color="0.5", label="pool median")
            for nm in names:
                g = rows_of(nm, cname)
                ax.plot(x, g[g.role == "target"][rk].to_numpy()[0], "o-", color=colors[nm],
                        label=nm)
            ax.set_xticks(x, labels)
            ax.set_title(f"{tname} latents, {cname} jets", fontsize=10)
            if i == 1:
                ax.set_xlabel("particle p_T rank (0 = leading)")
            if j == 0:
                ax.set_ylabel("share of the latent's activation")
            if i == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Where each latent's activation sits, by particle p_T rank "
                 "(grey: its rate-matched SAE latents)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_where.png", dpi=150)
    plt.close(fig)

    # Figure 2: concentration (vs pool) and the three readouts of the target observable
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5))
    rng = np.random.default_rng(0)
    for i, cname in enumerate(CLASSES):
        for k, (m, title) in enumerate([("top1_share_median",
                                         "top-1 share (median jet; 1 = one particle)"),
                                        ("rank0_share", "share of activation on the leading "
                                         "particle")]):
            ax = axes[i, k]
            for y, nm in enumerate(order):
                g = rows_of(nm, cname)
                p = g[g.role == "pool"][m].to_numpy(float)
                ax.scatter(p, y + rng.uniform(-0.15, 0.15, len(p)), s=5, color="0.7")
                ax.scatter(g[g.role == "target"][m], [y], s=45, color=colors[nm], zorder=3)
            ax.set_yticks(range(len(order)), order if k == 0 else [""] * len(order))
            ax.set_title(f"{title} ({cname})", fontsize=9)
        ax = axes[i, 2]
        for y, nm in enumerate(order):
            t = rows_of(nm, cname)
            t = t[t.role == "target"].iloc[0]
            for dy, (m, mk, lab) in enumerate([("r_one", "s", "one particle (lead/max)"),
                                               ("r_graded", "o", "whole jet (mean/ptw)"),
                                               ("r_onoff", "x", "on/off only (count/frac)")]):
                ax.scatter(t[m], y + (dy - 1) * 0.2, marker=mk, color=colors[nm], s=35)
                if y == 0:
                    ax.scatter([], [], marker=mk, color="k", s=35, label=lab)
        ax.set_yticks(range(len(order)), [""] * len(order))
        ax.set_xlim(0, 1)
        ax.set_title(f"|rank corr.| with its observable, by readout ({cname})", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Is each latent one-particle / on-off? (colored: latent; grey: its 50 "
                 "rate-matched SAE latents)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_discrete.png", dpi=150)
    plt.close(fig)

    # Figure 3: tuning curves of the main targets against their target observable
    show = [("L3", 64), ("L4", 377), ("L4", 982), ("L3", 60)]
    fig, axes = plt.subplots(2, len(show), figsize=(4 * len(show), 6.5), sharex=True)
    for j, (site, lat) in enumerate(show):
        for i, cname in enumerate(CLASSES):
            ax = axes[i, j]
            g = curv[(curv.site == site) & (curv.of == lat) & (curv.cls == cname)]
            if g.empty:
                continue
            t = g[g.role == "target"].sort_values("bin")
            sgn = np.sign(t.value.iloc[-1] - t.value.iloc[0]) or 1.0
            P = g[g.role == "pool"].pivot(index="latent", columns="bin", values="value")
            # pool curves turned to run the same way as the target, so the band shows how
            # strongly an ordinary latent of similar firing rate follows the observable
            P = P.mul(sgn * np.sign(P.iloc[:, -1] - P.iloc[:, 0]).replace(0, 1), axis=0)
            xb = np.arange(P.shape[1])
            ax.fill_between(xb, P.quantile(0.05), P.quantile(0.95), color="0.85")
            nm = f"{site} #{lat}"
            ax.plot(xb, t.value, "o-", color=colors.get(nm, "k"))
            ax.set_title(f"{nm} vs {t.target.iloc[0]} ({cname}; {t.summary.iloc[0]})",
                         fontsize=9)
            if i == 1:
                ax.set_xlabel("decile of the observable (low to high)")
        axes[0, 0].set_ylabel("latent summary (standardized)")
    fig.suptitle("Tuning curves (grey: 5-95% of 50 rate-matched SAE latents, turned to run "
                 "the same way)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_tuning.png", dpi=150)
    plt.close(fig)


def build_context(cfg: dict, n_jets_max: int | None, rng: np.random.Generator) -> dict:
    """Load the split's tables (guarded) and the per-token / per-jet arrays every C1
    measure uses; draws the token-level jet subsets from rng (first use of the seed)."""
    tokens, jets, obs, tobs = load_inputs(cfg, n_jets_max)
    n_jets = len(jets)
    jid = tokens.jet_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(jid)) + 1]
    if len(starts) != n_jets or not np.array_equal(jid[starts], jets.jet_id.to_numpy()):
        raise RuntimeError("token table is not grouped by jet in the jets' order")
    mult = np.diff(np.r_[starts, len(jid)]).astype(float)
    token_jet = np.repeat(np.arange(n_jets), mult.astype(int))
    pt = tokens.pt.to_numpy(float)
    pt_frac = pt / np.bincount(token_jet, weights=pt)[token_jet]
    rank = tokens["rank"].to_numpy()
    label = obs.label.to_numpy()
    cols = cfg["observables"]
    jet_ok = np.isfinite(obs[cols].to_numpy(float)).all(1)
    tok_sub = {}
    for cname, cl in CLASSES.items():
        cand = np.flatnonzero(jet_ok & (label == cl))
        pick = np.sort(rng.choice(cand, min(cfg["token_jets_per_class"], len(cand)),
                                  replace=False))
        tok_sub[cname] = np.flatnonzero(np.isin(token_jet, pick))
    ctx = dict(n_jets=n_jets, token_jet=token_jet, rank=rank, ptw=pt_frac, pt_frac=pt_frac,
               dr=np.hypot(tokens.deta.to_numpy(float), tokens.dphi.to_numpy(float)),
               subjet3=tobs.subjet3.to_numpy(), mult=mult, label=label, jet_ok=jet_ok,
               obs=obs, logit=jets.logit.to_numpy(float), tok_sub=tok_sub,
               lead_frac_tok=obs.lead_pt_frac.to_numpy(float)[token_jet])
    log(f"inputs: {n_jets:,} jets, {len(rank):,} particles; "
        f"top {int((label == 1).sum()):,}, QCD {int((label == 0).sum()):,}")

    return ctx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    declare_analysis("C1")
    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg["seed"])
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out) if args.out else (root / "results/atlas" / cfg["part_run"]
                                           / cfg["split"] / "c1")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ctx = build_context(cfg, args.n_jets, rng)
    n_jets, token_jet, rank, pt_frac = ctx["n_jets"], ctx["token_jet"], ctx["rank"], ctx["ptw"]
    mult, label, jet_ok, obs = ctx["mult"], ctx["label"], ctx["jet_ok"], ctx["obs"]
    cols = cfg["observables"]

    by_site: dict[str, list] = {}
    for it in cfg["targets"]:
        by_site.setdefault(it["site"], []).append(it)
    all_rows, tun, curv, boot, on_tok = [], [], [], [], {}
    tcols = cols + cfg.get("extra_jet_columns", []) + ["score"]
    for site, items in by_site.items():
        rows, jt, col_of, on = run_site(site, items, cfg, ctx, rng)
        all_rows += rows
        on_tok.update(on)
        mdf = pd.DataFrame(rows)
        tun += tuning_rows(site, items, jt, col_of, ctx, tcols)
        curv += curves(site, items, jt, col_of, ctx, mdf, cfg["tuning_bins"])
        boot += bootstrap(site, items, jt, col_of, ctx, mdf, cfg["n_boot"], rng)
        del jt
        log(f"{site}: tuning, curves, bootstrap done ({time.time() - t0:.0f} s)")

    metrics = pd.DataFrame(all_rows)
    curv = pd.DataFrame(curv)
    summary = summarize(metrics, pd.DataFrame(boot))
    metrics.to_csv(out / "metrics.csv", index=False, float_format="%.5g")
    pd.DataFrame(tun).to_csv(out / "tuning.csv", index=False, float_format="%.4f")
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    curv.to_csv(out / "tuning_curves.csv", index=False, float_format="%.4f")
    cofiring(on_tok, ctx).to_csv(out / "cofiring.csv", index=False, float_format="%.4f")

    # jet-level correlation between the targets' best summaries (for their target), per class
    jc = []
    best = metrics[metrics.role == "target"].set_index(["site", "latent", "cls"]).best_summary
    for cname in CLASSES:
        keys = [k for k in on_tok]
        vecs = {}
        for site, lat in keys:
            vecs[f"{site} #{lat}"] = (site, lat, best[(site, lat, cname)])
        jc.append((cname, vecs))
    # (values need the jet tables; recompute compactly per site)
    sums = {}
    for site, items in by_site.items():
        codes = open_codes(site, cfg["split"]).head(n_jets)
        lat = np.array([it["latent"] for it in items])
        tok, col, v = latent_entries(np.asarray(codes.idx), codes.val, lat)
        jt = jet_tables(tok, col, v, token_jet, rank, pt_frac, n_jets, len(lat), mult)
        for i, it in enumerate(items):
            for cname in CLASSES:
                sums[(f"{site} #{it['latent']}", cname)] = jt[best[(site, it["latent"],
                                                                     cname)]][:, i]
    rows = []
    for cname, vecs in jc:
        sel = jet_ok & (label == CLASSES[cname])
        names = list(vecs)
        X = np.stack([sums[(n, cname)][sel] for n in names], 1)
        for a, n in enumerate(names):
            r = spearman_cols(X, X[:, a])
            rows += [dict(cls=cname, a=n, b=m, rho=float(r[b])) for b, m in enumerate(names)]
    pd.DataFrame(rows).to_csv(out / "jet_corr.csv", index=False, float_format="%.4f")

    # partial rank correlations of each target's best summary with y given z, per class
    rows = []
    for cname, vecs in jc:
        sel = jet_ok & (label == CLASSES[cname])
        for n in vecs:
            x = sums[(n, cname)][sel][:, None]
            for yname, zname in cfg.get("cross_partials", []):
                y, z = obs[yname].to_numpy(float)[sel], obs[zname].to_numpy(float)[sel]
                rows.append(dict(cls=cname, latent=n, summary=vecs[n][2], y=yname, given=zname,
                                 rho=float(spearman_cols(x, y)[0]),
                                 partial=float(partial_spearman_cols(x, y, z)[0]),
                                 rho_y_z=float(spearman_cols(z[:, None], y)[0])))
    pd.DataFrame(rows).to_csv(out / "partials.csv", index=False, float_format="%.4f")

    figures(metrics, summary, curv, cfg, out)
    write_run_info(out, args.config, n_jets=n_jets, seconds=round(time.time() - t0))
    log(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
