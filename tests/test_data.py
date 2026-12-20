import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jetsae.data import FEATURE_NAMES, JetDataset, load_split, read_rows, table_to_arrays

F = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _table(jets, jet_pt, jet_energy, labels):
    """jets: list of lists of (px, py, pz, E, deta, dphi)."""
    cols = {c: [] for c in ("part_px", "part_py", "part_pz", "part_energy", "part_deta",
                            "part_dphi")}
    for jet in jets:
        for c, k in zip(cols, range(6), strict=True):
            cols[c].append([float(p[k]) for p in jet])
    data = {c: pa.array(v, type=pa.list_(pa.float32())) for c, v in cols.items()}
    data["jet_pt"] = pa.array(jet_pt, type=pa.float32())
    data["jet_energy"] = pa.array(jet_energy, type=pa.float32())
    data["label"] = pa.array(labels, type=pa.int64())
    return pa.table(data)


# Particle A: pT = 5 (3-4-5), E = 10, Δη = 0.3, Δφ = 0.4 → ΔR = 0.5. Particle B: pT = 1.
A = (3.0, 4.0, 0.0, 10.0, 0.3, 0.4)
B = (1.0, 0.0, 0.5, 2.0, -0.1, 0.0)


def test_features_on_hand_built_jet():
    arr = table_to_arrays(_table([[B, A]], [50.0], [100.0], [1]), max_particles=4)
    f = arr.features[0, 0]  # A comes first after sorting by pT
    assert f[F["part_pt_log"]] == pytest.approx((math.log(5) - 1.7) * 0.7, rel=1e-6)
    assert f[F["part_e_log"]] == pytest.approx((math.log(10) - 2.0) * 0.7, rel=1e-6)
    assert f[F["part_logptrel"]] == pytest.approx((math.log(0.1) + 4.7) * 0.7, rel=1e-5)
    assert f[F["part_logerel"]] == pytest.approx((math.log(0.1) + 4.7) * 0.7, rel=1e-5)
    assert f[F["part_deltaR"]] == pytest.approx((0.5 - 0.2) * 4.0, rel=1e-6)
    assert f[F["part_deta"]] == pytest.approx(0.3)
    assert f[F["part_dphi"]] == pytest.approx(0.4)
    np.testing.assert_allclose(arr.vectors[0, 0], [3, 4, 0, 10])
    np.testing.assert_allclose(arr.vectors[0, 1], [1, 0, 0.5, 2])
    assert arr.label[0] == 1


def test_mask_and_zero_padding():
    arr = table_to_arrays(_table([[A, B], [B]], [50, 20], [100, 30], [1, 0]), max_particles=5)
    np.testing.assert_array_equal(arr.mask.sum(1), [2, 1])
    np.testing.assert_array_equal(arr.mask[0], [1, 1, 0, 0, 0])
    assert not arr.features[~arr.mask].any()   # padding is exactly zero, not wrapped
    assert not arr.vectors[~arr.mask].any()
    assert np.isfinite(arr.features).all()


def test_sort_and_truncate():
    rng = np.random.default_rng(0)
    pts = rng.permutation(np.arange(1, 131, dtype=float))  # 130 particles, shuffled
    jet = [(pt, 0.0, 0.0, pt, 0.0, 0.0) for pt in pts]
    arr = table_to_arrays(_table([jet], [8000.0], [8000.0], [0]), max_particles=128)
    assert arr.mask.all()
    np.testing.assert_array_equal(arr.vectors[0, :, 0], np.arange(130, 2, -1))  # top 128


def test_clipping():
    tiny = (1e-6, 0.0, 0.0, 1e-6, 0.0, 0.0)
    arr = table_to_arrays(_table([[A, tiny]], [50.0], [100.0], [0]), max_particles=2)
    assert arr.features[0, 1, F["part_logptrel"]] == -5.0
    assert arr.features[0, 1, F["part_pt_log"]] == -5.0


def test_read_rows_across_row_groups(tmp_path):
    t = pa.table({"x": pa.array(np.arange(10))})
    pq.write_table(t, tmp_path / "f.parquet", row_group_size=3)
    out = read_rows(tmp_path / "f.parquet", 4, 9, ["x"])
    np.testing.assert_array_equal(out["x"].to_numpy(), [4, 5, 6, 7, 8])
    assert read_rows(tmp_path / "f.parquet", 8, 50, ["x"]).num_rows == 2


def test_load_split_jet_ids(tmp_path):
    jets = [[A] * (i + 1) for i in range(6)]
    t = _table(jets, [50.0] * 6, [100.0] * 6, [0, 1, 0, 1, 0, 1])
    pq.write_table(t, tmp_path / "val_file.parquet", row_group_size=2)
    arr = load_split({"file": "val", "start": 1, "stop": 5}, raw_dir=tmp_path)
    np.testing.assert_array_equal(arr.jet_id, [10_000_001, 10_000_002, 10_000_003, 10_000_004])
    np.testing.assert_array_equal(arr.mask.sum(1), [2, 3, 4, 5])
    small = load_split({"file": "val", "start": 1, "stop": 5}, n_jets=2, raw_dir=tmp_path)
    assert len(small) == 2
    item = JetDataset(small)[1]
    assert item["features"].shape == (128, 7) and item["jet_id"] == 10_000_002


def test_part_index_maps_back_to_raw_order():
    # raw order B, A; after the pT sort A (raw index 1) comes first
    arr = table_to_arrays(_table([[B, A], [B]], [50, 20], [100, 30], [1, 0]), max_particles=3)
    np.testing.assert_array_equal(arr.part_index, [[1, 0, -1], [0, -1, -1]])
    sub = arr.subset(np.array([False, True]))
    np.testing.assert_array_equal(sub.part_index, [[0, -1, -1]])
