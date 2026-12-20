"""Download, verify and inspect the raw TopLandscape parquet files.

The archive comes from outside, so extraction uses tarfile's "data" filter (no absolute
paths, no links outside the target, no device files). Raw files are never modified after
verification; they are made read-only by hand (CLAUDE.md, Data contracts).
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

LABEL_CANDIDATES = ("label", "jet_isTop", "is_signal_new")


def md5sum(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: str | Path, chunk: int = 1 << 22) -> Path:
    """Stream url to dest via a .part file; the final name appears only when complete."""
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        while block := r.read(chunk):
            f.write(block)
    part.replace(dest)
    return dest


def extract(archive: str | Path, target: str | Path) -> list[str]:
    """Extract with the safe 'data' filter; return member names."""
    with tarfile.open(archive) as tf:
        names = tf.getnames()
        tf.extractall(target, filter="data")
    return names


# ── Report ────────────────────────────────────────────────────────────────────────────


def find_label_column(schema: pa.Schema) -> str:
    for name in LABEL_CANDIDATES:
        if name in schema.names:
            return name
    raise KeyError(f"no label column among {LABEL_CANDIDATES}; columns: {schema.names}")


def find_particle_column(schema: pa.Schema) -> str:
    """First list-typed column whose name starts with 'part_' (one entry per particle)."""
    for field in schema:
        is_list = pa.types.is_list(field.type) or pa.types.is_large_list(field.type)
        if field.name.startswith("part_") and is_list:
            return field.name
    raise KeyError(f"no per-particle list column; columns: {schema.names}")


def file_summary(path: str | Path) -> dict[str, Any]:
    """Row count, columns and types, plus label and multiplicity arrays for one file.

    Returns keys: n_rows, columns [(name, type)], label_column, labels [n] int8,
    particle_column, multiplicity [n] int32.
    """
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    label_col = find_label_column(schema)
    part_col = find_particle_column(schema)
    table = pq.read_table(path, columns=[label_col, part_col])
    labels = table[label_col].to_numpy().astype(np.int8)
    mult = pc.list_value_length(table[part_col]).to_numpy(zero_copy_only=False).astype(np.int32)
    return {
        "n_rows": pf.metadata.num_rows,
        "columns": [(f.name, str(f.type)) for f in schema],
        "label_column": label_col,
        "labels": labels,
        "particle_column": part_col,
        "multiplicity": mult,
    }


def split_summary(
    labels: np.ndarray, mult: np.ndarray, start: int, stop: int, max_particles: int
) -> dict[str, Any]:
    """Label balance and multiplicity for rows [start, stop) of one file."""
    lab, m = labels[start:stop], mult[start:stop]
    n = len(lab)
    return {
        "n_jets": n,
        "range_ok": n == stop - start,
        "frac_top": float(lab.mean()) if n else float("nan"),
        "mult_mean": float(m.mean()) if n else float("nan"),
        "mult_median": float(np.median(m)) if n else float("nan"),
        "mult_max": int(m.max()) if n else 0,
        f"n_over_{max_particles}": int((m > max_particles).sum()),
        f"frac_over_{max_particles}": float((m > max_particles).mean()) if n else float("nan"),
    }
