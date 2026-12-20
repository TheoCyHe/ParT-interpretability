"""Data locations, read from environment variables so no path is hardcoded.

JETSAE_DATA     raw data, observables, run outputs (default: ./data)
JETSAE_SCRATCH  large regenerable files, e.g. per-token caches (default: $JETSAE_DATA/scratch)
"""

from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("JETSAE_DATA", "data")).expanduser().resolve()


def scratch_root() -> Path:
    env = os.environ.get("JETSAE_SCRATCH")
    return Path(env).expanduser().resolve() if env else data_root() / "scratch"


def raw_root() -> Path:
    """Downloaded originals; read-only once verified (CLAUDE.md, Data contracts)."""
    return data_root() / "raw"


def raw_dir() -> Path:
    return raw_root() / "TopLandscape"


def observables_path(split: str) -> Path:
    return data_root() / "observables" / f"{split}.parquet"


def part_run_dir(run_name: str) -> Path:
    return data_root() / "runs" / "part" / run_name


def acts_dir(part_run: str, site: str, split: str) -> Path:
    return scratch_root() / "acts" / part_run / site / split


def sae_run_dir(part_run: str, site: str, sae_run: str) -> Path:
    return data_root() / "sae" / part_run / site / sae_run


FILE_CODES = {"train": 0, "val": 1, "test": 2}


def jet_id(file: str, row: int) -> int:
    """Global jet identifier: file_code * 10_000_000 + row."""
    return FILE_CODES[file] * 10_000_000 + int(row)
