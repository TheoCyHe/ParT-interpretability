"""Exact-duplicate jets across splits, and the exclusion list that removes them.

TopLandscape contains jets whose constituent lists are identical. Two jets count as the
same jet when their constituents' (px, py, pz, E) match exactly in float32 after sorting by
energy (so storage order does not matter).

Policy (docs/DECISIONS.md): the ParT splits (train, val, test) are never changed. In the
SAE and analysis splits, a jet is excluded if it duplicates a jet in a higher-priority split
or an earlier row of its own split. Priority follows ``PRIORITY``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd

from jetsae import paths
from jetsae.data import FILE_NAMES, read_rows

# `causal` is the parent of the causal halves (causal_a, causal_b), which share its exclusions.
PRIORITY = ("part_train", "part_val", "part_test", "sae_train", "discovery", "validation",
            "causal")
PROTECTED = ("part_train", "part_val", "part_test")
VECTOR_COLUMNS = ("part_px", "part_py", "part_pz", "part_energy")


def jet_hashes(split: Mapping, raw_dir: str | Path | None = None) -> tuple[list[bytes], np.ndarray]:
    """Content hash per jet and labels for rows [start, stop) of a split's file.

    Returns (hashes [n] of 16-byte digests, labels [n] int64).
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else paths.raw_dir()
    table = read_rows(raw_dir / FILE_NAMES[split["file"]], split["start"], split["stop"],
                      [*VECTOR_COLUMNS, "label"])
    a = ak.from_arrow(table)
    # Drop the outer option type of nullable list columns (no list is actually null).
    v = {c: ak.to_packed(ak.drop_none(a[c], axis=0)) for c in VECTOR_COLUMNS}
    assert all(len(x) == len(a) for x in v.values()), "null particle list in raw data"
    order = ak.argsort(v["part_energy"], axis=1, ascending=False, stable=True)
    cols = [ak.to_numpy(ak.flatten(v[c][order])).astype(np.float32) for c in VECTOR_COLUMNS]
    per_particle = np.ascontiguousarray(np.stack(cols, axis=1))  # [n_particles, 4]
    counts = ak.to_numpy(ak.num(v["part_energy"], axis=1))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    raw = per_particle.view(np.uint8).reshape(len(per_particle), 16)
    hashes = [hashlib.blake2b(raw[offsets[i]:offsets[i + 1]].tobytes(), digest_size=16).digest()
              for i in range(len(counts))]
    return hashes, ak.to_numpy(a["label"]).astype(np.int64)


def build_exclusions(
    splits: Mapping[str, Mapping], raw_dir: str | Path | None = None,
    priority: Sequence[str] = PRIORITY, protected: Sequence[str] = PROTECTED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (exclusions, per-split summary, duplicate groups).

    exclusions: one row per excluded jet (jet_id, split, row, duplicate_of, duplicate_of_split).
    summary: per split, jets before/after, excluded, internal duplicates.
    groups: one row per jet in a duplicate group (hash, jet_id, split, label), groups of >= 2.
    """
    kept: dict[bytes, tuple[int, str]] = {}
    seen_rows: list[tuple[bytes, int, str, int]] = []
    excl, summary = [], []
    for name in priority:
        sp = splits[name]
        hashes, labels = jet_hashes(sp, raw_dir)
        base = paths.jet_id(sp["file"], sp["start"])
        n_excl = n_internal = 0
        first_in_split: set[bytes] = set()
        for i, h in enumerate(hashes):
            jid = base + i
            seen_rows.append((h, jid, name, int(labels[i])))
            if h in first_in_split:
                n_internal += 1
            first_in_split.add(h)
            if h in kept:
                if name not in protected:
                    orig_id, orig_split = kept[h]
                    excl.append((jid, name, sp["start"] + i, orig_id, orig_split))
                    n_excl += 1
            else:
                kept[h] = (jid, name)
        n = len(hashes)
        summary.append({"split": name, "protected": name in protected, "n_before": n,
                        "n_excluded": n_excl, "n_after": n - n_excl,
                        "internal_duplicate_copies": n_internal})
    exclusions = pd.DataFrame(excl, columns=["jet_id", "split", "row", "duplicate_of",
                                             "duplicate_of_split"])
    rows = pd.DataFrame(seen_rows, columns=["hash", "jet_id", "split", "label"])
    sizes = rows.groupby("hash")["jet_id"].transform("size")
    groups = rows[sizes >= 2].assign(hash=lambda d: d["hash"].map(bytes.hex))
    return exclusions, pd.DataFrame(summary), groups.reset_index(drop=True)
