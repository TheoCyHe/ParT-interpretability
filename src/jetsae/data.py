"""Raw TopLandscape parquet -> padded per-particle tensors with an explicit mask.

Per jet: particles sorted by p_T (descending), truncated at ``max_particles``, zero-padded,
with a boolean mask marking real particles (CLAUDE.md, Data contracts). Unlike the ParT
repo's weaver config (``pad_mode: wrap``, which fills padding by repeating real
particles), padded slots here are exactly zero and must always be masked.

Particle features follow the ParT repo's ``data/TopLandscape/top_kin.yaml`` (MIT,
jet-universe/particle_transformer): order, formulas and manual standardization
``clip((x - a) * b, -5, 5)``; Δη and Δφ are used as is.

Pairwise features (ln k_T, ln z, ln Δ, ln m²) are computed in the model from the
four-vectors, not here: they are a fixed function of the four-vectors, a [P, P, 4] tensor
per jet would cost ~250 kB per jet to build on the CPU and copy to the GPU, and keeping them
inside the forward pass means the loader's outputs are exactly the model's inputs.

Shapes: features [n, P, 7] float32; vectors [n, P, 4] float32 (px, py, pz, E in GeV);
mask [n, P] bool; label [n] int64 (1 = top); jet_id [n] int64; part_index [n, P] int16
(each slot's index in the raw parquet's constituent list, -1 for padding).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from jetsae import paths

FEATURE_NAMES = (
    "part_pt_log", "part_e_log", "part_logptrel", "part_logerel", "part_deltaR",
    "part_deta", "part_dphi",
)
# (subtract, multiply) from top_kin.yaml; None = used as is (and not clipped).
STANDARDIZATION = {
    "part_pt_log": (1.7, 0.7),
    "part_e_log": (2.0, 0.7),
    "part_logptrel": (-4.7, 0.7),
    "part_logerel": (-4.7, 0.7),
    "part_deltaR": (0.2, 4.0),
    "part_deta": None,
    "part_dphi": None,
}
CLIP = 5.0
PARTICLE_COLUMNS = ("part_px", "part_py", "part_pz", "part_energy", "part_deta", "part_dphi")
JET_COLUMNS = ("jet_pt", "jet_energy", "label")
FILE_NAMES = {"train": "train_file.parquet", "val": "val_file.parquet", "test": "test_file.parquet"}
EXCLUSIONS_PATH = Path(__file__).resolve().parents[2] / "configs" / "data" / "split_exclusions.csv"


@dataclass
class JetArrays:
    """Padded arrays for a set of jets (see module docstring for shapes and units)."""

    features: np.ndarray
    vectors: np.ndarray
    mask: np.ndarray
    label: np.ndarray
    jet_id: np.ndarray
    part_index: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.label)

    def subset(self, keep: np.ndarray) -> JetArrays:
        pi = None if self.part_index is None else self.part_index[keep]
        return JetArrays(self.features[keep], self.vectors[keep], self.mask[keep],
                         self.label[keep], self.jet_id[keep], pi)


def load_exclusions(path: str | Path = EXCLUSIONS_PATH) -> set[int]:
    """jet_ids of duplicate jets dropped from the SAE/analysis splits (src/jetsae/dedupe.py)."""
    import pandas as pd

    return set(pd.read_csv(path, usecols=["jet_id"])["jet_id"].astype(np.int64).tolist())


def read_rows(path: str | Path, start: int, stop: int, columns: list[str]) -> pa.Table:
    """Read rows [start, stop) of a parquet file, touching only overlapping row groups."""
    pf = pq.ParquetFile(path)
    md = pf.metadata
    stop = min(stop, md.num_rows)
    groups, offsets, pos = [], [], 0
    for g in range(md.num_row_groups):
        n = md.row_group(g).num_rows
        if pos < stop and pos + n > start:
            groups.append(g)
            offsets.append(pos)
        pos += n
    if not groups:
        return pf.schema_arrow.empty_table().select(columns)
    table = pf.read_row_groups(groups, columns=columns)
    return table.slice(start - offsets[0], stop - start)


def particle_features(
    px, py, pz, energy, deta, dphi, jet_pt, jet_energy
) -> dict[str, ak.Array]:
    """Unstandardized per-particle features (awkward arrays [n, var]); log of GeV values."""
    pt = np.hypot(px, py)
    return {
        "part_pt_log": np.log(pt),
        "part_e_log": np.log(energy),
        "part_logptrel": np.log(pt / jet_pt),
        "part_logerel": np.log(energy / jet_energy),
        "part_deltaR": np.hypot(deta, dphi),
        "part_deta": deta,
        "part_dphi": dphi,
    }


def standardize(name: str, x: np.ndarray) -> np.ndarray:
    params = STANDARDIZATION[name]
    if params is None:
        return x
    sub, mul = params
    return np.clip((x - sub) * mul, -CLIP, CLIP)


def _pad(arr: ak.Array, max_particles: int) -> np.ndarray:
    padded = ak.pad_none(arr, max_particles, axis=1, clip=True)
    return ak.to_numpy(ak.fill_none(padded, 0.0)).astype(np.float32)


def table_to_arrays(
    table: pa.Table, max_particles: int = 128, jet_id_start: int = 0
) -> JetArrays:
    """Convert a table of jets (PARTICLE_COLUMNS + JET_COLUMNS) to padded arrays.

    Particles are sorted by p_T descending before truncation. jet_id_start is the jet_id of
    the first row (file_code * 10_000_000 + row).
    """
    a = ak.from_arrow(table)
    px, py = a["part_px"], a["part_py"]
    order = ak.argsort(np.hypot(px, py), axis=1, ascending=False, stable=True)
    cols = {c: a[c][order] for c in PARTICLE_COLUMNS}
    jet_pt = a["jet_pt"]
    jet_energy = a["jet_energy"]
    raw = particle_features(
        cols["part_px"], cols["part_py"], cols["part_pz"], cols["part_energy"],
        cols["part_deta"], cols["part_dphi"], jet_pt, jet_energy,
    )
    n_part = ak.to_numpy(ak.num(px, axis=1))
    P = max_particles
    mask = np.arange(P)[None, :] < np.minimum(n_part, P)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        feats = np.stack([standardize(k, _pad(raw[k], P)) for k in FEATURE_NAMES], axis=-1)
    feats = np.where(mask[..., None], feats, 0.0).astype(np.float32)
    vectors = np.stack(
        [_pad(cols[c], P) for c in ("part_px", "part_py", "part_pz", "part_energy")], axis=-1
    )
    vectors = np.where(mask[..., None], vectors, 0.0).astype(np.float32)
    label = ak.to_numpy(a["label"]).astype(np.int64)
    jet_id = jet_id_start + np.arange(len(label), dtype=np.int64)
    part_index = ak.to_numpy(ak.fill_none(ak.pad_none(order, P, axis=1, clip=True), -1))
    part_index = np.where(mask, part_index, -1).astype(np.int16)
    return JetArrays(feats, vectors, mask, label, jet_id, part_index)


def split_mask(split: dict, jet_id: np.ndarray) -> np.ndarray:
    """Which jet_ids belong to a split ({file, start, stop[, every, phase]} from
    configs/splits.yaml), as a bool array. Rows [start, stop) of the split's file; a split with
    ``every``/``phase`` (the causal halves) keeps only rows with (row − start) % every == phase.
    Duplicate exclusions are not applied here."""
    jet_id = np.asarray(jet_id, np.int64)
    base = paths.jet_id(split["file"], 0)
    row = jet_id - base
    keep = (row >= split["start"]) & (row < split["stop"]) & (row < 10_000_000)
    every = int(split.get("every", 1))
    if every > 1:
        keep &= (row - split["start"]) % every == int(split.get("phase", 0))
    return keep


def load_split(
    split: dict, n_jets: int | None = None, max_particles: int = 128,
    raw_dir: str | Path | None = None, exclusions: Collection[int] | None = None,
) -> JetArrays:
    """Load one split ({file, start, stop} from configs/splits.yaml), optionally the first
    n_jets rows only (for small CPU runs).

    exclusions: jet_ids to drop, normally ``load_exclusions()`` for the SAE/analysis splits
    (the ParT splits have none). n_jets counts rows of [start, stop) before exclusion and
    before the ``every``/``phase`` row selection of the causal halves (``split_mask``).
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else paths.raw_dir()
    start, stop = split["start"], split["stop"]
    if n_jets is not None:
        stop = min(stop, start + n_jets)
    table = read_rows(
        raw_dir / FILE_NAMES[split["file"]], start, stop, [*PARTICLE_COLUMNS, *JET_COLUMNS]
    )
    arrays = table_to_arrays(table, max_particles, paths.jet_id(split["file"], start))
    if int(split.get("every", 1)) > 1:
        arrays = arrays.subset(split_mask(split, arrays.jet_id))
    if exclusions:
        arrays = arrays.subset(~np.isin(arrays.jet_id, np.fromiter(exclusions, np.int64)))
    return arrays


class JetDataset(torch.utils.data.Dataset):
    """Torch view of JetArrays; items are dicts of tensors."""

    def __init__(self, arrays: JetArrays):
        self.features = torch.from_numpy(arrays.features)
        self.vectors = torch.from_numpy(arrays.vectors)
        self.mask = torch.from_numpy(arrays.mask)
        self.label = torch.from_numpy(arrays.label)
        self.jet_id = torch.from_numpy(arrays.jet_id)

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(self, i):
        return {
            "features": self.features[i], "vectors": self.vectors[i], "mask": self.mask[i],
            "label": self.label[i], "jet_id": self.jet_id[i],
        }
