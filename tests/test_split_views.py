"""Causal halves (DECISIONS.md, Dec 1): split_mask, load_split with every/phase, and the
analysis loaders reading a half as a view of the parent split's files."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from jetsae import analysis_data
from jetsae.data import load_split, split_mask
from jetsae.provenance import load_config

SPLITS = load_config("configs/splits.yaml")


def test_halves_partition_the_causal_range():
    a, b, parent = SPLITS["causal_a"], SPLITS["causal_b"], SPLITS["causal"]
    assert a["parent"] == b["parent"] == "causal"
    for h in (a, b):
        assert (h["file"], h["start"], h["stop"]) == (parent["file"], parent["start"],
                                                       parent["stop"])
    jid = np.arange(690_000, 810_000, dtype=np.int64)          # train file: jet_id = row
    ma, mb, mp = split_mask(a, jid), split_mask(b, jid), split_mask(parent, jid)
    assert not (ma & mb).any()
    np.testing.assert_array_equal(ma | mb, mp)
    assert ma.sum() == mb.sum() == 50_000
    assert (jid[ma] % 2 == 0).all() and (jid[mb] % 2 == 1).all()


def test_split_mask_respects_file_code():
    sp = {"file": "val", "start": 0, "stop": 10, "every": 2, "phase": 1}
    jid = np.array([10_000_001, 10_000_002, 1, 20_000_001, 10_000_011])
    np.testing.assert_array_equal(split_mask(sp, jid), [True, False, False, False, False])


def _raw_file(tmp_path, n=8):
    cols = {c: pa.array([[1.0 + i] for i in range(n)], type=pa.list_(pa.float32()))
            for c in ("part_px", "part_py", "part_pz", "part_deta", "part_dphi")}
    cols["part_energy"] = pa.array([[10.0 + i] for i in range(n)], type=pa.list_(pa.float32()))
    cols["jet_pt"] = pa.array([50.0] * n, type=pa.float32())
    cols["jet_energy"] = pa.array([100.0] * n, type=pa.float32())
    cols["label"] = pa.array([i % 2 for i in range(n)], type=pa.int64())
    pq.write_table(pa.table(cols), tmp_path / "train_file.parquet", row_group_size=3)


def test_load_split_every_phase(tmp_path):
    _raw_file(tmp_path)
    sp = {"file": "train", "start": 1, "stop": 8, "every": 2, "phase": 0}
    arr = load_split(sp, raw_dir=tmp_path)
    np.testing.assert_array_equal(arr.jet_id, [1, 3, 5, 7])
    arr = load_split({**sp, "phase": 1}, raw_dir=tmp_path, exclusions={4})
    np.testing.assert_array_equal(arr.jet_id, [2, 6])


def test_gather_jets_keeps_order_and_tokens():
    offsets = np.array([0, 2, 3, 6, 6, 8])
    tok = np.arange(8) * 10
    off, (g,) = analysis_data.gather_jets(offsets, np.array([1, 0, 1, 1, 0], bool), tok)
    np.testing.assert_array_equal(off, [0, 2, 5, 5])
    np.testing.assert_array_equal(g, [0, 10, 30, 40, 50])


def test_loaders_read_half_a_as_a_view(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("JETSAE_DATA", str(data))
    jid = np.array([700_000, 700_001, 700_003, 700_004, 700_006], np.int64)  # 700_002 excluded
    ntok = np.array([2, 1, 3, 2, 1])
    offsets = np.concatenate([[0], np.cumsum(ntok)])
    tok_jid = np.repeat(jid, ntok)
    (data / "observables").mkdir(parents=True)
    pd.DataFrame({"jet_id": jid, "label": [1, 0, 1, 0, 1], "mass": np.arange(5.0)}).to_parquet(
        data / "observables" / "causal.parquet")
    pd.DataFrame({"jet_id": tok_jid, "rank": 0}).to_parquet(
        data / "observables" / "causal_tokens.parquet")
    export = data / "codes" / "freeze-1a" / "part_seed0"
    run = export / "L4" / "sae_run"
    (run / "causal").mkdir(parents=True)
    (run / "sae.pt").write_bytes(b"")
    np.save(run / "causal" / "idx.npy", np.arange(9, dtype=np.uint16)[:, None])
    np.save(run / "causal" / "val.npy", np.arange(9, dtype=np.float16)[:, None])
    np.save(run / "causal" / "offsets.npy", offsets)
    (run / "causal" / "manifest.json").write_text(json.dumps({"n_latents": 16}))
    (export / "jets").mkdir()
    (export / "tokens").mkdir()
    pd.DataFrame({"jet_id": jid, "label": 0, "logit": 0.0}).to_parquet(
        export / "jets" / "causal.parquet")
    pd.DataFrame({"jet_id": tok_jid}).to_parquet(export / "tokens" / "causal.parquet")
    (export / "Cls0" / "dense" / "causal").mkdir(parents=True)
    np.save(export / "Cls0" / "dense" / "causal" / "jet.npy",
            np.arange(5, dtype=np.float16)[:, None])

    obs = analysis_data.load_jet_observables("causal_a")
    np.testing.assert_array_equal(obs.jet_id, [700_000, 700_004, 700_006])
    np.testing.assert_array_equal(analysis_data.load_jet_observables("causal_a", ["mass"]).mass,
                                  [0.0, 3.0, 4.0])
    tok = analysis_data.load_token_observables("causal_a")
    assert tok.jet_id.tolist() == [700_000, 700_000, 700_004, 700_004, 700_006]
    c = analysis_data.open_codes("L4", "causal_a")
    np.testing.assert_array_equal(c.offsets, [0, 2, 4, 5])
    np.testing.assert_array_equal(c.idx[:, 0], [0, 1, 6, 7, 8])
    assert c.n_jets == 3 and c.manifest["view_of"] == "causal"
    t, j = analysis_data.load_code_tables("causal_a")
    assert len(t) == 5 and j.jet_id.tolist() == [700_000, 700_004, 700_006]
    np.testing.assert_array_equal(analysis_data.load_class_tokens("Cls0", "causal_a")[:, 0],
                                  [0, 3, 4])
