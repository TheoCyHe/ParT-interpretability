import hashlib
import io
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jetsae.rawdata import extract, file_summary, md5sum, split_summary


def _write_toy(path, mults, labels):
    px = [list(np.arange(m, dtype=np.float32)) for m in mults]
    table = pa.table({
        "part_px": pa.array(px, type=pa.list_(pa.float32())),
        "jet_pt": pa.array(np.ones(len(mults), dtype=np.float32)),
        "label": pa.array(labels, type=pa.int64()),
    })
    pq.write_table(table, path)


def test_file_and_split_summary(tmp_path):
    mults = [3, 130, 1, 200, 128, 5]
    labels = [1, 0, 1, 0, 1, 0]
    f = tmp_path / "toy.parquet"
    _write_toy(f, mults, labels)
    s = file_summary(f)
    assert s["n_rows"] == 6
    assert s["label_column"] == "label" and s["particle_column"] == "part_px"
    np.testing.assert_array_equal(s["multiplicity"], mults)
    r = split_summary(s["labels"], s["multiplicity"], 0, 6, max_particles=128)
    assert r["range_ok"] and r["frac_top"] == 0.5
    assert r["n_over_128"] == 2                       # 130 and 200; 128 itself fits
    assert r["mult_max"] == 200
    r2 = split_summary(s["labels"], s["multiplicity"], 4, 10, max_particles=128)
    assert r2["n_jets"] == 2 and not r2["range_ok"]   # range runs past the file


def test_md5(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"jets" * 1000)
    assert md5sum(f, chunk=7) == hashlib.md5(b"jets" * 1000).hexdigest()


def _tar_with(tmp_path, name):
    archive = tmp_path / "a.tar"
    with tarfile.open(archive, "w") as tf:
        data = b"hello"
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return archive


def test_extract_safe(tmp_path):
    out = tmp_path / "out"
    names = extract(_tar_with(tmp_path, "TopLandscape/x.txt"), out)
    assert names == ["TopLandscape/x.txt"]
    assert (out / "TopLandscape" / "x.txt").read_bytes() == b"hello"


def test_extract_rejects_path_traversal(tmp_path):
    with pytest.raises(tarfile.FilterError):
        extract(_tar_with(tmp_path, "../escape.txt"), tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()
