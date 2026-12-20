"""Freeze 3 inputs fit on `discovery` and frozen by hash (DECISIONS.md, Dec 1 "Freeze 3
controls"): the ridge-probe weight directions for the declared null arm, and the
standardization and betas of the τ₃₂ residual for arm P2. The pattern statistics and fs4 groups
already exist (configs/rq3/inputs.yaml).

Usage: python scripts/rq3_freeze3_inputs.py --config configs/rq3/freeze3_inputs.yaml

Reads the L4 activation cache and the observables of `discovery` (all jets; jets with an
undefined value of a used property are dropped). Writes, in
results/rq3/<part_run>/discovery/<run-id>/:
  freeze3_inputs_L4.npz   arrays
    ridge__<prop>__<class>     [d] unit direction in raw activation space of part B's dense
                               ridge probe (standardized jet-mean L4 activations, penalty
                               alpha, normal-score target), fit on all discovery jets of the class
    resid__<class>__corr       [3, 3] correlation of (prop, *given) within the class
    resid__<class>__beta       [2] betas of prop on given (standardized)
    resid__<class>__mean, __sd [3] means and SDs (ddof 0) used to standardize
  manifest.csv            SHA-256 of each array's float bytes
  freeze3_inputs_L4.sha256  the file's SHA-256 (named in configs/rq3/freeze3.yaml)
  run_info.json
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae.analysis_data import load_jet_observables, open_site_acts
from jetsae.provenance import load_config, write_run_info
from jetsae.rq3 import normal_scores, ridge_direction

CLS = {"top": 1, "qcd": 0}


def jet_means(acts: np.ndarray, offsets: np.ndarray, chunk: int = 5000) -> np.ndarray:
    """Mean activation per jet [n_jets, d] float64 from token rows laid out by offsets."""
    n = len(offsets) - 1
    out = np.empty((n, acts.shape[1]), np.float64)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        a = np.asarray(acts[offsets[i]:offsets[j]], np.float64)
        starts = offsets[i:j] - offsets[i]
        out[i:j] = np.add.reduceat(a, starts, axis=0) / np.diff(offsets[i:j + 1])[:, None]
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if cfg["split"] != "discovery":
        raise ValueError("Freeze 3 inputs are fit on discovery only")
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/rq3") / cfg["part_run"] / "discovery" / run_id
    out.mkdir(parents=True, exist_ok=True)
    write_run_info(out, args.config)

    c = open_site_acts(cfg["site"], "discovery", part_run=cfg["part_run"])
    jid = c.meta.jet_id.to_numpy()[c.offsets[:-1]]
    X = jet_means(c.acts, c.offsets)
    obs = load_jet_observables("discovery").set_index("jet_id").loc[jid].reset_index()
    used = sorted({*(t["prop"] for t in cfg["ridge"]), cfg["residual"]["prop"],
                   *cfg["residual"]["given"]})
    ok = obs[used].notna().all(axis=1).to_numpy()
    print(f"{len(jid):,} discovery jets; {int((~ok).sum())} dropped (undefined {used})")
    arrays = {}
    for t in cfg["ridge"]:
        m = ok & (obs.label.to_numpy() == CLS[t["class"]])
        y = normal_scores(obs[t["prop"]].to_numpy()[m])
        arrays[f"ridge__{t['prop']}__{t['class']}"] = ridge_direction(X[m], y, cfg["alpha"])
        print(f"ridge {t['prop']} ({t['class']}): {int(m.sum()):,} jets")
    cols = [cfg["residual"]["prop"], *cfg["residual"]["given"]]
    for cname, cl in CLS.items():
        a = obs.loc[ok & (obs.label.to_numpy() == cl), cols]
        R = a.corr().to_numpy()
        arrays[f"resid__{cname}__corr"] = R
        arrays[f"resid__{cname}__beta"] = np.linalg.solve(R[1:, 1:], R[1:, 0])
        arrays[f"resid__{cname}__mean"] = a.mean().to_numpy()
        arrays[f"resid__{cname}__sd"] = a.std(ddof=0).to_numpy()
        print(f"residual {cols} ({cname}): beta {arrays[f'resid__{cname}__beta'].round(4)}")
    arrays = {k: np.asarray(v, np.float64) for k, v in arrays.items()}
    f = out / f"freeze3_inputs_{cfg['site']}.npz"
    np.savez(f, **arrays)
    pd.DataFrame([{"array": k, "shape": "x".join(map(str, v.shape)),
                   "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()}
                  for k, v in arrays.items()]).to_csv(out / "manifest.csv", index=False)
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / f"{f.stem}.sha256").write_text(f"{digest}  {f.name}\n")
    print(f"wrote {f} sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
