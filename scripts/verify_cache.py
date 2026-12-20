"""Verify activation caches against the data and fresh forward passes.

Usage: python scripts/verify_cache.py --config configs/acts/seed0.yaml [--n-jets N]
           [--splits ...] [--sites ...] [--root DIR] [--self-test]

Default mode checks every site/split cache (src/jetsae/verify_acts.py) and exits 1 if any
check fails. --self-test builds a mini cache from real data in a job-unique directory, checks
that it passes, then breaks copies of it five ways (shuffled tokens, off-by-one jet, leaked
padding, wrong site, truncated precision) and exits 1 unless every broken copy fails.
Results go to results/acts/<part_run>/<job>/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from jetsae import paths
from jetsae.acts import write_cache
from jetsae.forward import load_part
from jetsae.provenance import load_config, write_run_info
from jetsae.verify_acts import (
    CORRUPTIONS,
    CacheVerificationError,
    corrupt_cache,
    padding_row,
    verify,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_acts import job_dir, load_split_with_axes  # noqa: E402

# (site, corruption, other site for wrong_site) cases run by --self-test
SELF_TEST_CASES = [
    *[("L2", k, "L3") for k in CORRUPTIONS],
    ("L0", "leaked_padding", None),
    ("L4", "leaked_padding", None),
    *[("Cls0", k, "Cls1") for k in CORRUPTIONS if k != "leaked_padding"],
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits-config", default="configs/splits.yaml")
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--results-dir", default="results/acts")
    args = ap.parse_args()
    cfg = load_config(args.config)
    vcfg = cfg["verify"]
    splits_cfg = load_config(args.splits_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_part(cfg["part_run"], cfg["checkpoint"], device)
    # own subfolder, so this run_info.json does not replace the cache step's
    out = job_dir(args.results_dir, cfg["part_run"]) / ("self_test" if args.self_test
                                                         else "verify")
    write_run_info(out, args.config, mode="self-test" if args.self_test else "verify",
                   checkpoint=ckpt)
    sites = args.sites or cfg["sites"]

    if args.self_test:
        split = vcfg["self_test_split"]
        base = paths.scratch_root() / "acts_selftest" / out.name
        clean, broken = base / "clean", base / "broken"
        arrays, eta, phi = load_split_with_axes(splits_cfg[split], vcfg["self_test_n_jets"],
                                                cfg["max_particles"])
        write_cache(model, arrays, clean, split, sites, eta, phi, batch_size=cfg["batch_size"],
                    dtype=cfg["dtype"], provenance={"checkpoint": ckpt}, device=device)
        rows, ok = [], True
        for site in sites:
            r = verify(clean, site, split, model, arrays, cfg["dtype"], ckpt["sha256"],
                       n_sample=vcfg["n_sample"], rel_tol=vcfg["rel_tol"], device=device)
            rows.append({"site": site, "corruption": "none", "expected": "pass",
                         "result": "pass", "check": "", "message": f"max rel err "
                         f"{r['max_rel_err']:.2e}"})
        for i, (site, kind, other) in enumerate(SELF_TEST_CASES):
            pad = padding_row(model, arrays, site, device) if kind == "leaked_padding" else None
            dst = broken / f"case{i:02d}_{kind}"
            corrupt_cache(clean, dst, site, split, kind, other_site=other, pad_row=pad)
            try:
                verify(dst, site, split, model, arrays, cfg["dtype"], ckpt["sha256"],
                       n_sample=vcfg["n_sample"], rel_tol=vcfg["rel_tol"], device=device)
                res, check, msg = "pass", "", "NOT DETECTED"
                ok = False
            except CacheVerificationError as e:
                res, check, msg = "fail", e.check, str(e)
            rows.append({"site": site, "corruption": kind, "expected": "fail", "result": res,
                         "check": check, "message": msg})
            print(f"{site:5s} {kind:20s} -> {res.upper():4s} {msg}")
        df = pd.DataFrame(rows)
        df.to_csv(out / "self_test.csv", index=False)
        print(df[["site", "corruption", "expected", "result", "check"]].to_string(index=False))
        print(f"mini caches (regenerable, purged with scratch): {base}")
        print("SELF-TEST", "PASSED" if ok else "FAILED: a broken cache was not detected")
        return 0 if ok else 1

    root = Path(args.root) if args.root else paths.scratch_root() / "acts" / cfg["part_run"]
    rows, ok = [], True
    for split in args.splits or cfg["splits"]:
        t0 = time.time()
        arrays, _, _ = load_split_with_axes(splits_cfg[split], args.n_jets,
                                            cfg["max_particles"])
        for site in sites:
            try:
                r = verify(root, site, split, model, arrays, cfg["dtype"], ckpt["sha256"],
                           n_sample=vcfg["n_sample"], rel_tol=vcfg["rel_tol"],
                           seed=cfg["seed"], device=device)
                rows.append({**r, "check": "", "message": ""})
                print(f"{split:10s} {site:5s} PASS  rows {r['n_rows']:,}  max rel err "
                      f"{r['max_rel_err']:.2e}  rel rmse {r['rel_rmse']:.2e}")
            except (CacheVerificationError, FileNotFoundError) as e:
                ok = False
                rows.append({"site": site, "split": split, "passed": False,
                             "check": getattr(e, "check", "missing"), "message": str(e)})
                print(f"{split:10s} {site:5s} FAIL  {e}")
        print(f"{split}: verified in {time.time() - t0:.0f} s")
    pd.DataFrame(rows).to_csv(out / "verify.csv", index=False)
    print("VERIFY", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
