import itertools

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jetsae import paths
from jetsae.data import EXCLUSIONS_PATH, load_exclusions, load_split
from jetsae.dedupe import PRIORITY, PROTECTED, build_exclusions, jet_hashes
from jetsae.provenance import load_config


def _write(path, jets, labels):
    cols = {c: [] for c in ("part_px", "part_py", "part_pz", "part_energy", "part_deta",
                            "part_dphi")}
    for jet in jets:
        for k, c in enumerate(cols):
            cols[c].append([float(p[k]) for p in jet])
    data = {c: pa.array(v, type=pa.list_(pa.float32())) for c, v in cols.items()}
    data["jet_pt"] = pa.array([100.0] * len(jets), type=pa.float32())
    data["jet_energy"] = pa.array([200.0] * len(jets), type=pa.float32())
    data["label"] = pa.array(labels, type=pa.int64())
    pq.write_table(pa.table(data), path)


def jet(seed, n=3):
    rng = np.random.default_rng(seed)
    return [tuple(rng.normal(size=4)) + (0.0, 0.0) for _ in range(n)]


def test_build_exclusions_toy(tmp_path):
    # train file rows: A B A C | D B   (rows 0-3 = "pt" protected split, 4-5 = "an")
    # val file rows:   C' E E          (C' = C with particles stored in another order)
    A, B, C, D, E = (jet(s) for s in range(5))
    _write(tmp_path / "train_file.parquet", [A, B, A, C, D, B], [1, 0, 1, 0, 1, 0])
    _write(tmp_path / "val_file.parquet", [C[::-1], E, E], [0, 1, 1])
    splits = {"pt": {"file": "train", "start": 0, "stop": 4},
              "an": {"file": "train", "start": 4, "stop": 6},
              "an2": {"file": "val", "start": 0, "stop": 3}}
    excl, summary, groups = build_exclusions(splits, tmp_path, priority=("pt", "an", "an2"),
                                             protected=("pt",))
    assert summary.set_index("split").loc["pt", "n_excluded"] == 0     # protected: A kept twice
    assert excl["jet_id"].tolist() == [5, 10_000_000, 10_000_002]     # B, C', second E
    assert excl["duplicate_of"].tolist() == [1, 3, 10_000_001]
    assert set(groups["jet_id"]) == {0, 2, 1, 5, 3, 10_000_000, 10_000_001, 10_000_002}


RAW_PRESENT = (paths.raw_dir() / "train_file.parquet").exists()


@pytest.mark.skipif(not RAW_PRESENT, reason="needs TopLandscape under $JETSAE_DATA/raw")
def test_splits_disjoint_after_exclusion():
    """With the committed list applied, every SAE/analysis split is free of internal
    duplicates and shares no jet with any other split. The three ParT splits are left as
    they are (docs/DECISIONS.md) and may overlap each other."""
    splits = load_config("configs/splits.yaml")
    excluded = load_exclusions()
    kept = {}
    for name in PRIORITY:
        hashes, _ = jet_hashes(splits[name])
        base = paths.jet_id(splits[name]["file"], splits[name]["start"])
        kept[name] = [h for i, h in enumerate(hashes) if base + i not in excluded]
        if name in PROTECTED:
            assert len(kept[name]) == len(hashes)
        else:
            assert len(set(kept[name])) == len(kept[name]), f"{name} has internal duplicates"
    for a, b in itertools.combinations(PRIORITY, 2):
        if a in PROTECTED and b in PROTECTED:
            continue
        assert not set(kept[a]) & set(kept[b]), f"{a} and {b} share jets"


@pytest.mark.skipif(not RAW_PRESENT, reason="needs TopLandscape under $JETSAE_DATA/raw")
def test_loader_applies_exclusions():
    splits = load_config("configs/splits.yaml")
    excluded = load_exclusions(EXCLUSIONS_PATH)
    arr = load_split(splits["discovery"], n_jets=20_000, exclusions=excluded)
    assert not np.isin(arr.jet_id, list(excluded)).any()
    full = load_split(splits["discovery"], n_jets=20_000)
    n_ex = np.isin(full.jet_id, list(excluded)).sum()
    assert n_ex > 0 and len(arr) == len(full) - n_ex
