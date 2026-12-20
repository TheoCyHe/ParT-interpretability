"""Summarize ParT seeds from the committed small results (results/part/).

Usage: python scripts/summarize_part.py --runs part_seed0 part_seed1 ... [--out results/part]

For each run, reads metrics.json (best-val checkpoint; final-epoch values when present) from
results/part/<run>/ or its newest job*/ subfolder, and final-epoch values from an eval.json
when metrics.json lacks them (seed 0). Writes seeds_summary.csv and seeds_summary.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def newest(paths: list[Path]) -> Path | None:
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def run_row(root: Path, run: str) -> dict:
    d = root / run
    m = newest(list(d.glob("metrics.json")) + list(d.glob("job*/metrics.json")))
    if m is None:
        raise FileNotFoundError(f"no metrics.json for {run} under {d}")
    met = json.loads(m.read_text())
    row = {"run": run, "seed": met["seed"], "best_epoch": met["best_epoch"],
           "test_auc": met["test_auc"], "test_rej30": met["test_rej30"],
           "test_rej50": met["test_rej50"], "source": str(m.relative_to(root))}
    if "test_auc_last" in met:
        row.update(test_auc_last=met["test_auc_last"], test_rej30_last=met["test_rej30_last"],
                   test_rej50_last=met["test_rej50_last"])
    else:
        e = newest(list(d.glob("job*/eval.json")))
        if e is not None and isinstance(json.loads(e.read_text()).get("last"), dict):
            last = json.loads(e.read_text())["last"]
            row.update(test_auc_last=last["auc"], test_rej30_last=last["rej30"],
                       test_rej50_last=last["rej50"])
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--root", default="results/part")
    args = ap.parse_args()
    root = Path(args.root)
    df = pd.DataFrame([run_row(root, r) for r in args.runs])
    df.to_csv(root / "seeds_summary.csv", index=False)
    cols = ["test_auc", "test_rej30", "test_rej50", "test_auc_last", "test_rej30_last",
            "test_rej50_last"]
    stats = df[cols].agg(["mean", "std"])  # std with ddof=1 (sample)
    lines = [
        "# ParT seeds: test metrics", "",
        "Best = checkpoint with the best validation AUC; last = epoch 30. 1/ε_B is background",
        "rejection at 30% and 50% signal efficiency. Test set: part_test (50k jets, not",
        "deduplicated). Std is the sample standard deviation over seeds.", "",
        "| seed | best epoch | AUC (best) | 1/ε_B 30% | 1/ε_B 50% "
        "| AUC (last) | 1/ε_B 30% | 1/ε_B 50% |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        lines.append(f"| {r.seed} | {r.best_epoch} | {r.test_auc:.5f} | {r.test_rej30:.0f} | "
                     f"{r.test_rej50:.0f} | {r.test_auc_last:.5f} | {r.test_rej30_last:.0f} | "
                     f"{r.test_rej50_last:.0f} |")
    mu, sd = stats.loc["mean"], stats.loc["std"]
    lines.append(
        f"| mean ± std | | {mu.test_auc:.5f} ± {sd.test_auc:.5f} | {mu.test_rej30:.0f} ± "
        f"{sd.test_rej30:.0f} | {mu.test_rej50:.0f} ± {sd.test_rej50:.0f} | "
        f"{mu.test_auc_last:.5f} ± {sd.test_auc_last:.5f} | {mu.test_rej30_last:.0f} ± "
        f"{sd.test_rej30_last:.0f} | {mu.test_rej50_last:.0f} ± {sd.test_rej50_last:.0f} |")
    (root / "seeds_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
