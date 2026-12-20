"""C1 follow-up check: is a target's spread over many particles just what latents that fire as
often *within the class* look like? Discovery only.

c1_exceptions.py matches pools on the firing rate over all particles. In QCD jets L4 #377 and
#982 (and L3 #64) fire far more often than in top jets, so this check matches on the rate inside
each class instead, and lists every latent of the site that fires on more than ``hi_rate`` of
the class's particles, with its median top-1 share (jetsae.c1).

Usage: python scripts/c1_class_rate_check.py --config configs/bottomup/c1.yaml [--out DIR]
Output: class_rate_check.csv (one row per latent and class: rate, median top-1 share, and for
targets the class-rate-matched pool's median rate, median / 5th percentile top-1 share and the
target's percentile).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jetsae.analysis_data import load_code_tables, load_jet_observables, open_codes  # noqa: E402
from jetsae.c1 import jet_tables, latent_entries, top1_share  # noqa: E402
from jetsae.guard import declare_analysis  # noqa: E402
from jetsae.provenance import load_config  # noqa: E402

HI_RATE = 0.12
CHUNK = 128


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    declare_analysis("C1")
    cfg = load_config(args.config)
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out) if args.out else (root / "results/atlas" / cfg["part_run"]
                                           / cfg["split"] / "c1")
    out.mkdir(parents=True, exist_ok=True)
    tok, _ = load_code_tables(cfg["split"])
    obs = load_jet_observables(cfg["split"])
    jid = tok.jet_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(jid)) + 1]
    if not np.array_equal(jid[starts], obs.jet_id.to_numpy()):
        raise RuntimeError("token table and observables are not in the same jet order")
    mult = np.diff(np.r_[starts, len(jid)]).astype(float)
    n = len(starts)
    tj = np.repeat(np.arange(n), mult.astype(int))
    pt = tok.pt.to_numpy(float)
    ptw = pt / np.bincount(tj, weights=pt)[tj]
    rank = tok["rank"].to_numpy()
    lab = obs.label.to_numpy()
    targets: dict[str, list[int]] = {}
    for it in cfg["targets"]:
        targets.setdefault(it["site"], []).append(it["latent"])
    rows = []
    for site, tg in targets.items():
        c = open_codes(site, cfg["split"])
        n_lat = c.n_latents
        t, col, v = latent_entries(np.asarray(c.idx), c.val, np.arange(n_lat))
        for cname, cl in (("top", 1), ("qcd", 0)):
            ec = lab[tj[t]] == cl
            rate = np.bincount(col[ec], minlength=n_lat) / (lab[tj] == cl).sum()
            sel = lab == cl
            t1 = np.full(n_lat, np.nan)
            for a in range(0, n_lat, CHUNK):
                m = (col >= a) & (col < a + CHUNK)
                jt = jet_tables(t[m], col[m] - a, v[m], tj, rank, ptw, n, CHUNK, mult)
                s = top1_share(jt)[sel]
                with np.errstate(all="ignore"):
                    fired = np.isfinite(s).any(0)
                    t1[a:a + CHUNK][fired] = np.nanmedian(s[:, fired], axis=0)
            for j in np.flatnonzero(rate > 0):
                is_t = int(j) in tg
                if not is_t and rate[j] <= HI_RATE:
                    continue
                row = dict(site=site, latent=int(j), cls=cname, target=is_t, rate=rate[j],
                           top1_share_median=t1[j])
                if is_t:
                    ok = np.flatnonzero((rate > 0) & (np.arange(n_lat) != j))
                    near = ok[np.argsort(np.abs(np.log10(rate[ok]) - np.log10(rate[j])),
                                         kind="stable")[:cfg["pool_size"]]]
                    row.update(pool_rate_median=np.median(rate[near]),
                               pool_top1_median=np.nanmedian(t1[near]),
                               pool_top1_q05=np.nanpercentile(t1[near], 5),
                               pctile_in_pool=100 * np.mean(t1[near] < t1[j]))
                rows.append(row)
    pd.DataFrame(rows).to_csv(out / "class_rate_check.csv", index=False, float_format="%.4f")
    print(f"wrote {out / 'class_rate_check.csv'}")


if __name__ == "__main__":
    main()
