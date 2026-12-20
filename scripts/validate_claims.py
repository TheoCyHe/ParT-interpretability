"""Evaluate a claim list (YAML) on one split (DECISIONS.md, Nov 27, item 3; jetsae.validate).

The split guard refuses `validation` until the `freeze-2` tag is in the checked-out history
and `causal` until `freeze-3` (jetsae.guard); there is no override.

Usage: python scripts/validate_claims.py --claims configs/validation/dummy_discovery.yaml
           --split discovery [--run-id ID] [--only ID,ID] [--n-jets N]

Outputs in results/validation/<part_run>/<split>/<run-id>/: claims.csv (one row per claim:
values, bars, holds, and differences from any expect_* values), details_<id>.csv for claims
with several cases (span reproducibility, basis comparison, training contrast), the claim file,
run_info.json, summary.md.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from jetsae.guard import check_association_split
from jetsae.provenance import load_config, write_run_info
from jetsae.validate import SplitData, evaluate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--claims", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--only", default=None, help="comma-separated claim ids")
    ap.add_argument("--n-jets", type=int, default=None, help="first N jets only (dev runs)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    check_association_split(args.split)              # refuse locked splits before anything
    spec = load_config(args.claims)
    jet_cfg = load_config(spec["atlas_config"])["jet"]
    claims = spec["claims"]
    if args.only:
        keep = set(args.only.split(","))
        claims = [c for c in claims if c["id"] in keep]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/validation") / spec["part_run"] / args.split / run_id
    write_run_info(out, args.claims, split=args.split, only=args.only, n_jets=args.n_jets)
    shutil.copy2(spec["atlas_config"], out / Path(spec["atlas_config"]).name)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)

    data = SplitData(args.split, spec["part_run"], spec["random_dict_seeds"],
                     spec.get("drop_jets_undefined_in"), args.n_jets)
    R = evaluate(data, claims, jet_cfg, spec.get("seed", 0), log)
    if "latent" in R:
        R["latent"] = R["latent"].astype("Int64")
    R.to_csv(out / "claims.csv", index=False, float_format="%.5f")
    for cid, T in R.attrs.get("details", {}).items():    # per-case tables (F2-5, F2-6, F2-7)
        T.to_csv(out / f"details_{cid}.csv", index=False, float_format="%.5f")
    md = [f"# Claims on `{args.split}`\n",
          f"Claim file `{args.claims}`; {len(R)} claims, {int(R.holds.sum())} hold.\n",
          "| id | kind | holds | key numbers |", "|---|---|---|---|"]
    for r in R.to_dict("records"):
        nums = ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                         for k, v in r.items()
                         if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
                         and (k.endswith(("score", "bar", "margin", "value", "_r2", "r2",
                                          "gap", "ratio"))
                              or k.startswith(("n_", "ratio_"))
                              or k.startswith("diff_")))
        md.append(f"| {r['id']} | {r['kind']} | {r['holds']} | {nums} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
