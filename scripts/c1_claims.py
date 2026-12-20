"""Freeze 2c, C1 claims: compute the C1 measures on one split and decide each claim.

Usage: python scripts/c1_claims.py --claims configs/validation/freeze2c_c1.yaml
           --split {discovery,validation} [--out DIR]

The measures and their settings are those of scripts/c1_exceptions.py with the claim file's
``c1_config`` (pools, bins, token subsets, seed), on the split given here. ``validation`` opens
only after the ``freeze-2c`` tag (jetsae.guard, declare_analysis("C1")).

Output (default results/validation/<part_run>/<split>/job<SLURM_JOB_ID or "local">/c1/):
claims.csv (one row per claim and class: value, bar, pass; and one "all" row per claim with
the claim's verdict in ``holds``), metrics.csv (the targets and their pools), run_info.json and
copies of both configs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from c1_exceptions import CLASSES, build_context, log, run_site  # noqa: E402

from jetsae.c1 import partial_spearman_cols  # noqa: E402
from jetsae.guard import declare_analysis  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402

DERIVED = {
    "r_graded_minus_r_onoff": lambda d: d["r_graded"] - d["r_onoff"],
    "rank21plus_share": lambda d: d["rank_21"] + d["rank_41"],
}


def metric_column(metrics: pd.DataFrame, name: str) -> pd.Series:
    return DERIVED[name](metrics) if name in DERIVED else metrics[name]


def decide(claim: dict, metrics: pd.DataFrame) -> list[dict]:
    """Rows of claims.csv for one claim: one per class, then the verdict row."""
    rows = []
    vals = metric_column(metrics, claim["metric"])
    for cls in claim["classes"]:
        g = (metrics.site == claim["site"]) & (metrics.of == claim["latent"]) & (metrics.cls == cls)
        t = vals[g & (metrics.role == "target")]
        if len(t) != 1:
            raise RuntimeError(f"{claim['id']}: no single target row for class {cls}")
        v = float(t.iloc[0])
        pool = vals[g & (metrics.role == "pool")].to_numpy(float)
        test = claim["test"]
        if test == "above_pool_max":
            bar = float(np.nanmax(pool))
            ok = v > bar
        elif test == "above_pool_q95_plus":
            bar = float(np.nanpercentile(pool, 95)) + claim["margin"]
            ok = v * claim.get("sign", 1) > 0 and abs(v) >= bar
        elif test == "at_least":
            bar = claim["threshold"]
            ok = v >= bar
        elif test == "below":
            bar = claim["threshold"]
            ok = v < bar
        else:
            raise ValueError(f"unknown test {test!r}")
        rows.append(dict(id=claim["id"], cls=cls, site=claim["site"], latent=claim["latent"],
                         metric=claim["metric"], test=test, value=v, bar=bar, passes=bool(ok),
                         pool_n=len(pool), expect=claim.get(f"expect_{cls}"),
                         provisional=bool(claim.get("provisional", False))))
    rows.append(dict(id=claim["id"], cls="all", site=claim["site"], latent=claim["latent"],
                     metric=claim["metric"], test=claim["test"],
                     holds=all(r["passes"] for r in rows),
                     provisional=bool(claim.get("provisional", False))))
    return rows


def decide_partial(claim: dict, tables: dict, ctx: dict) -> list[dict]:
    """Partial-correlation claims: for each latent, Spearman ρ of its per-jet summary (fixed on
    discovery) with ``observable`` given ``control`` (jetsae.c1.partial_spearman_cols), on the
    class's jets with every observable defined; passes if ρ ≤ ``at_most`` (a negative bar)."""
    rows = []
    jt, col_of = tables[claim["site"]]
    obs = ctx["obs"]
    for lat, summ in zip(claim["latents"], claim["summaries"], strict=True):
        for cls in claim["classes"]:
            sel = ctx["jet_ok"] & (ctx["label"] == CLASSES[cls])
            x = jt[summ][sel, col_of[lat]][:, None]
            v = float(partial_spearman_cols(x, obs[claim["observable"]].to_numpy(float)[sel],
                                            obs[claim["control"]].to_numpy(float)[sel])[0])
            ok = v <= claim["at_most"]
            rows.append(dict(id=claim["id"], cls=cls, site=claim["site"], latent=lat,
                             metric=f"partial_{summ}", test="partial_at_most", value=v,
                             bar=claim["at_most"], passes=bool(ok), pool_n=0,
                             expect=claim.get(f"expect_{lat}_{cls}"),
                             provisional=bool(claim.get("provisional", False))))
    rows.append(dict(id=claim["id"], cls="all", site=claim["site"], latent=-1,
                     metric="partial", test="partial_at_most",
                     holds=all(r["passes"] for r in rows),
                     provisional=bool(claim.get("provisional", False))))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    declare_analysis("C1")
    spec = load_config(args.claims)
    cfg = load_config(spec["c1_config"])
    cfg = {**cfg, "split": args.split}
    rng = np.random.default_rng(cfg["seed"])
    root = Path(__file__).resolve().parents[1]
    job = os.environ.get("SLURM_JOB_ID", "local")
    out = Path(args.out) if args.out else (root / "results/validation" / cfg["part_run"]
                                           / args.split / f"job{job}" / "c1")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ctx = build_context(cfg, None, rng)
    sites = list(dict.fromkeys(c["site"] for c in spec["claims"]))
    rows, tables = [], {}
    for site in sites:
        items = [it for it in cfg["targets"] if it["site"] == site]
        r, jt, col_of, _ = run_site(site, items, cfg, ctx, rng)
        rows += r
        tables[site] = (jt, col_of)
    metrics = pd.DataFrame(rows)
    claims = pd.DataFrame([row for c in spec["claims"]
                           for row in (decide_partial(c, tables, ctx) if c["test"] == "partial"
                                       else decide(c, metrics))])
    metrics.to_csv(out / "metrics.csv", index=False, float_format="%.5g")
    claims.to_csv(out / "claims.csv", index=False, float_format="%.4f")
    shutil.copy2(spec["c1_config"], out / Path(spec["c1_config"]).name)
    write_run_info(out, args.claims, split=args.split, n_jets=ctx["n_jets"],
                   seconds=round(time.time() - t0))
    for r in claims[claims.cls == "all"].itertuples():
        log(f"{r.id}: {'holds' if r.holds else 'fails'}"
            f"{' (provisional)' if r.provisional else ''}")
    log(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
