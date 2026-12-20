"""Freeze 3 decisions and tables from one or more runner folders (scripts/rq3_freeze3.py).

Usage: python scripts/rq3_freeze3_report.py --config configs/rq3/freeze3.yaml
           --runs results/rq3/part_seed0/<split>/job<A> [job<B> ...] --out <folder>

Every folder must come from the same split and jets (run_info jet_ids_sha256) and the same
config; arms may be spread over several jobs. Writes into --out:
  primary.csv    one row per primary arm (P1-P5): the shrink of the outcome link, its
                 percentile and p-value against the arm's controls, Holm's threshold and
                 rejection, the manipulation check (P1-P3), and `holds`, which decides the arm
  secondary.csv  latent arms (vs two-sided pools and the rank among all latents of the site),
                 the #565 group (vs rate-matched groups), the per-class τ₃₂ eraser, the
                 expected-null arms; effect sizes and percentiles, no corrected claim
  checks.csv     probe R² before and after each edit, per class and property
  summary.md
Reported with P1-P3 and the per-class τ₃₂ eraser, not deciding: the jet-mean linear probe's R²
(jet-level leftover) and the network probe's R² (the limit of the claim).
Primary statistic: shrink = |ρ_base| − |ρ_edited| of the arm's outcome link (within-class
Spearman of the score with the property). p = (1 + #controls with shrink ≥ target)/(n + 1).
Holm over the primary arms at alpha. An arm holds if Holm rejects its null, its shrink is
positive, and (P1-P3) the linear particle probe's R² for the erased property in the outcome
class is below the manipulation-check bar.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.provenance import load_config, write_run_info
from jetsae.rq3 import percentile_of
from jetsae.rq3_freeze3 import holm, p_value


def read_runs(folders: list[Path]):
    infos = [json.loads((f / "run_info.json").read_text(encoding="utf-8")) for f in folders]
    keys = {(i.get("split"), i.get("jet_ids_sha256")) for i in infos}
    if len(keys) != 1:
        raise ValueError(f"runs differ in split or jets: {keys}")
    cat = {}
    for name in ("runs", "checks", "pools"):
        parts = [pd.read_csv(g) for f in folders for g in (f / f"{name}.csv", f / f"{name}.csv.gz")
                 if g.exists()]
        cat[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    scans = {}
    for f in folders:
        for s in f.glob("scan_*.csv"):
            scans[s.stem.removeprefix("scan_")] = pd.read_csv(s)
    R = cat["runs"]
    base = R[R.role == "baseline"].drop_duplicates("id")
    return infos[0], R[R.role != "baseline"], base.iloc[0], cat["checks"], cat["pools"], scans


def check_value(C: pd.DataFrame, arm_id: str, role: str, prop: str, cname: str, col: str):
    m = (C.id == arm_id) & (C.role == role) & (C.property == prop) & (C["class"] == cname)
    return float(C.loc[m, col].iloc[0]) if m.any() and col in C else float("nan")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dec = cfg["decision"]
    info, R, base, C, P, scans = read_runs([Path(f) for f in args.runs])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_run_info(out, args.config, runs=args.runs, split=info.get("split"),
                   label=info.get("label"), jet_ids_sha256=info.get("jet_ids_sha256"))
    bar = dec["manipulation_check"]["max_r2"]
    probe = dec["manipulation_check"]["probe"]

    # ── primary arms ──
    prim = []
    for a in dec["primary"]:
        prop, cname = a["link"]
        col = f"shrink_{prop}_{cname}"
        g = R[R.id == a["id"]]
        t = g[g.role == "target"].iloc[0]
        ctrl = g[g.role == "control"][col].to_numpy()
        row = {"id": a["id"], "link": f"{prop} ({cname})", "rho_base": base[f"rho_{prop}_{cname}"],
               "rho_after": t[f"rho_{prop}_{cname}"], "shrink": t[col], "n_controls": len(ctrl),
               "control_mean": float(np.mean(ctrl)) if len(ctrl) else np.nan,
               "control_q95": float(np.quantile(ctrl, 0.95)) if len(ctrl) else np.nan,
               "control_max": float(np.max(ctrl)) if len(ctrl) else np.nan,
               "percentile": percentile_of(t[col], ctrl), "p": p_value(t[col], ctrl),
               f"dmean_{cname}": t[f"dmean_{cname}"], f"dabs_{cname}": t[f"dabs_{cname}"],
               "d_auc": t["d_auc"]}
        if "check" in a:
            ck = a["check"]
            row["check_r2"] = check_value(C, a["id"], "target", ck["property"], ck["class"], probe)
            # reported, not deciding: the jet-level leftover and the network probe (the limit)
            row["jetmean_r2"] = check_value(C, a["id"], "target", ck["property"], ck["class"],
                                            "linear_jetmean")
            row["mlp_r2"] = check_value(C, a["id"], "target", ck["property"], ck["class"],
                                        "mlp_jetmean_max")
            row["check_pass"] = bool(row["check_r2"] < bar)
        else:
            ref = g[g.role == "reference"]
            row["reference_pca_shrink"] = float(ref[col].iloc[0]) if len(ref) else np.nan
            row["check_r2"], row["check_pass"] = np.nan, True
            row["jetmean_r2"] = row["mlp_r2"] = np.nan
        prim.append(row)
    Pdf = pd.DataFrame(prim)
    rej, thr = holm(Pdf.p.to_numpy(), dec["alpha"])
    Pdf["holm_threshold"], Pdf["holm_rejects"] = thr, rej
    Pdf["holds"] = Pdf.holm_rejects & (Pdf.shrink > 0) & Pdf.check_pass
    Pdf.to_csv(out / "primary.csv", index=False, float_format="%.5g")

    # ── secondary ──
    sec = []

    def metrics(cname, links):
        ms = [f"dmean_{cname}", f"dabs_{cname}", f"absdmean_per_size_{cname}",
              f"dabs_per_size_{cname}"]
        return ms + [f"shrink_{p}_{c}" for p, c in links]

    def mname(m):
        return "abs_" + m if m.startswith("dmean_") else m

    def value(row, m):
        v = row[m]
        return abs(v) if m.startswith("dmean_") else v

    for t in cfg["latents"]["targets"]:
        g = R[R.id == t["id"]]
        if g.empty:
            continue
        tr = g[g.role == "target"].iloc[0]
        scan = scans.get(t["site"])
        for cname in t["classes"]:
            pool = g[(g.role == "control") & g.family.str.contains(cname, na=False)]
            for m in metrics(cname, t["links"]):
                tv = value(tr, m)
                pv = np.array([value(r, m) for _, r in pool.iterrows()])
                row = {"id": t["id"], "class": cname, "metric": mname(m),
                       "value": tr[m], "pool_n": len(pv), "pool_median": float(np.median(pv)),
                       "pool_q95": float(np.quantile(pv, 0.95)),
                       "pool_percentile": percentile_of(tv, pv)}
                if scan is not None:
                    sv = scan[m].to_numpy()
                    sv = np.abs(sv) if m.startswith("dmean_") else sv
                    other = sv[scan.latent.to_numpy() != t["latent"]]
                    other = other[np.isfinite(other)]
                    row["rank_in_site"] = int(1 + (other > tv).sum())
                    row["n_site"] = int(len(other) + 1)
                sec.append(row)
    gc = cfg["group"]
    g = R[R.id == gc["id"]]
    if not g.empty:
        tr = g[g.role == "target"].iloc[0]
        ctrl = g[g.role == "control"]
        for m in metrics(gc["class"], gc["links"]):
            tv, cv = value(tr, m), np.array([value(r, m) for _, r in ctrl.iterrows()])
            sec.append({"id": gc["id"], "class": gc["class"],
                        "metric": mname(m), "value": tr[m],
                        "pool_n": len(cv), "pool_median": float(np.median(cv)),
                        "pool_q95": float(np.quantile(cv, 0.95)),
                        "pool_percentile": percentile_of(tv, cv)})
    for arm_id, metric_list in [("S-tau32-perclass", ["shrink_tau32_top", "dmean_top",
                                                      "dmean_qcd", "d_auc"])] + [
            (n["id"], [f"shrink_{n['link'][0]}_{n['link'][1]}", f"dabs_{n['class']}"])
            for n in dec["expected_null"]] + [
            (n["id"] + "-pattern", [f"shrink_{n['link'][0]}_{n['link'][1]}", f"dabs_{n['class']}"])
            for n in dec["expected_null"]]:
        g = R[R.id == arm_id]
        if g.empty:
            continue
        tr = g[g.role == "target"].iloc[0]
        ctrl = g[g.role == "control"]
        for m in metric_list:
            tv, cv = value(tr, m), np.array([value(r, m) for _, r in ctrl.iterrows()])
            row = {"id": arm_id, "class": "", "metric": mname(m),
                   "value": tr[m], "pool_n": len(cv)}
            if len(cv):
                row |= {"pool_median": float(np.median(cv)),
                        "pool_q95": float(np.quantile(cv, 0.95)),
                        "pool_percentile": percentile_of(tv, cv)}
            if arm_id.startswith("N-") and not arm_id.endswith("-pattern"):
                row["expected_null_holds"] = bool(row.get("pool_percentile", 0) < 95)
            sec.append(row)
    for arm_id, prop, cname in [("S-tau32-perclass", "tau32", "top")]:
        for col, name in [(probe, "check_r2_particles"), ("linear_jetmean", "jetmean_r2"),
                          ("mlp_jetmean_max", "mlp_r2")]:
            v = check_value(C, arm_id, "target", prop, cname, col)
            if np.isfinite(v):
                sec.append({"id": arm_id, "class": cname, "metric": f"{name}_{prop}", "value": v})
    Sdf = pd.DataFrame(sec)
    Sdf.to_csv(out / "secondary.csv", index=False, float_format="%.5g")

    # ── manipulation checks ──
    rows = []
    for (arm_id, role), g in C[C.role.isin(["target", "reference"])].groupby(["id", "role"]):
        for _, r in g.iterrows():
            b = C[(C.id == "baseline") & (C.property == r.property) & (C["class"] == r["class"])]
            ctl = C[(C.id == arm_id) & C.role.str.startswith("control")
                    & (C.property == r.property) & (C["class"] == r["class"])]
            row = {"id": arm_id, "role": role, "class": r["class"], "property": r.property,
                   "erased": r.erased}
            for col in ("linear_particle", "linear_jetmean", "mlp_jetmean_max", "mlp_jetmean"):
                if col in r and np.isfinite(r[col]):
                    row[f"{col}_before"] = float(b[col].iloc[0]) if len(b) else np.nan
                    row[f"{col}_after"] = float(r[col])
                    if len(ctl) and col in ctl and ctl[col].notna().any():
                        row[f"{col}_controls_mean"] = float(ctl[col].mean())
            rows.append(row)
    Cdf = pd.DataFrame(rows)
    Cdf.to_csv(out / "checks.csv", index=False, float_format="%.4g")
    if not P.empty:
        P.to_csv(out / "pools.csv", index=False, float_format="%.5g")

    # ── summary ──
    lab = info.get("label", "")
    lines = [f"# Freeze 3 arms: {lab} on `{info.get('split')}`", "",
             f"From `scripts/rq3_freeze3_report.py` over {', '.join(args.runs)}. "
             f"{info.get('n_jets', '?'):,} jets.", "",
             "## Primary arms (Holm over the five)", "",
             "| arm | link | ρ before → after | shrink | controls: mean / 95th / max | "
             "percentile | p | Holm threshold | linear check R² (particles) | holds | "
             "jet-mean R² (reported) | network R² (reported) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in Pdf.itertuples():
        ck = "" if np.isnan(r.check_r2) else f"{r.check_r2:.4f}"
        jm = "" if np.isnan(r.jetmean_r2) else f"{r.jetmean_r2:.4f}"
        nn = "" if np.isnan(r.mlp_r2) else f"{r.mlp_r2:.4f}"
        lines.append(f"| {r.id} | {r.link} | {r.rho_base:.3f} → {r.rho_after:.3f} | "
                     f"{r.shrink:.3f} | {r.control_mean:.4f} / {r.control_q95:.4f} / "
                     f"{r.control_max:.4f} | {r.percentile:.2f} | {r.p:.4f} | "
                     f"{r.holm_threshold:.4f} | {ck} | {'yes' if r.holds else 'no'} | {jm} | "
                     f"{nn} |")
    lines += ["", "Secondary rows: `secondary.csv`; manipulation checks: `checks.csv`; pools: "
              "`pools.csv`.", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
