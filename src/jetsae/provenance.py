"""Run provenance: git state and config copies written next to every output (CLAUDE.md rule 5)."""

from __future__ import annotations

import datetime as _dt
import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

# Folders that hold run outputs. Changes there (tracked or untracked) never make a run
# "dirty": they are what runs produce. Everything else, including untracked files such as a
# new uncommitted script, does, so uncommitted code cannot hide behind a clean hash.
OUTPUT_DIRS = ("logs", "results", "runs")


def git_info(root: str | Path | None = None) -> dict[str, Any]:
    """Return {'hash', 'dirty', 'dirty_paths'} for the repo at root (default: this repo).

    dirty is True if any tracked file is modified or any untracked, non-ignored file exists
    outside OUTPUT_DIRS; dirty_paths lists up to 20 such paths. 'unknown' outside git.
    """
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout

    try:
        excludes = [f":(exclude){d}" for d in OUTPUT_DIRS]
        status = run("status", "--porcelain", "--untracked-files=all", "--", ".", *excludes)
        changed = [line[3:] for line in status.splitlines() if line.strip()]
        return {"hash": run("rev-parse", "HEAD").strip(), "dirty": bool(changed),
                "dirty_paths": changed[:20]}
    except (OSError, subprocess.CalledProcessError):
        return {"hash": "unknown", "dirty": None, "dirty_paths": []}


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_run_info(out_dir: str | Path, config_path: str | Path, **extra: Any) -> dict:
    """Copy the config into out_dir and write run_info.json (git hash, time, host, extras)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, out / Path(config_path).name)
    info = {
        "git": git_info(),
        "config": str(config_path),
        "time": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": platform.node(),
        **extra,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
