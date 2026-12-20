"""Activation cache: writer/reader round trip, verification, and that every deliberately
broken cache fails loudly with the expected check."""

import json

import numpy as np
import pytest
import torch

from jetsae.acts import open_cache, scale_factor, write_cache
from jetsae.data import JetArrays
from jetsae.model import ParT
from jetsae.tokens import dr_axis, pt_rank
from jetsae.verify_acts import CacheVerificationError, corrupt_cache, padding_row, verify

CFG = dict(input_dim=7, pair_input_dim=4, embed_dims=[32, 64, 32], pair_embed_dims=[16, 16],
           num_heads=4, num_layers=4, num_cls_layers=2, ffn_ratio=2, num_classes=2)
SITES = ["L0", "L2", "L4", "Cls0", "Cls1"]
SHA = "0" * 64


def toy_arrays(n_jets=40, P=24, seed=0) -> JetArrays:
    rng = np.random.default_rng(seed)
    counts = rng.integers(3, P + 1, size=n_jets)
    mask = np.arange(P)[None, :] < counts[:, None]
    pt = np.sort(rng.exponential(20, size=(n_jets, P)), axis=1)[:, ::-1] + 0.5
    eta, phi = rng.normal(0, 0.3, (2, n_jets, P))
    vec = np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta),
                    pt * np.cosh(eta)], -1).astype(np.float32)
    feats = rng.normal(size=(n_jets, P, 7)).astype(np.float32)
    feats[..., 5], feats[..., 6] = eta, phi
    feats, vec = feats * mask[..., None], vec * mask[..., None]
    part_index = np.where(mask, np.arange(P)[None, :], -1).astype(np.int16)
    return JetArrays(feats, vec, mask, rng.integers(0, 2, n_jets), 10_000_000 +
                     np.arange(n_jets, dtype=np.int64) * 3, part_index)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    torch.manual_seed(0)
    model = ParT(**CFG, dropout=0.0)
    arrays = toy_arrays()
    t = {k: torch.from_numpy(getattr(arrays, k)) for k in ("features", "vectors", "mask")}
    model.train()
    for _ in range(3):  # BatchNorm running statistics
        model(t["features"], t["vectors"], t["mask"])
    model.eval()
    root = tmp_path_factory.mktemp("acts")
    n = len(arrays)
    write_cache(model, arrays, root, "discovery", SITES, np.zeros(n), np.zeros(n),
                batch_size=7, provenance={"checkpoint": {"sha256": SHA}}, log=lambda *_: None)
    return model, arrays, root


def test_round_trip_and_layout(setup):
    model, arrays, root = setup
    v = open_cache(root, "L2", "discovery")
    assert v.acts.dtype == np.float16 and v.acts.shape == (arrays.mask.sum(), 32)
    np.testing.assert_array_equal(np.diff(v.offsets), arrays.mask.sum(1))
    assert list(v.meta.columns[:4]) == ["jet_id", "jet_index", "rank", "part_index"]
    c = open_cache(root, "Cls1", "discovery")
    assert c.acts.shape == (len(arrays), 32)
    np.testing.assert_array_equal(c.meta["jet_id"], arrays.jet_id)
    m = json.loads((root / "L2" / "discovery" / "manifest.json").read_text())
    assert m["forward"]["dtype"] == "float32" and m["stats"]["store_rel_rmse"] < 5e-4
    assert scale_factor(m) == pytest.approx((32 / m["stats"]["mean_sq_norm"]) ** 0.5)


@pytest.mark.parametrize("site", SITES)
def test_clean_cache_passes(setup, site):
    model, arrays, root = setup
    out = verify(root, site, "discovery", model, arrays, checkpoint_sha256=SHA, n_sample=40)
    assert out["passed"] and out["max_rel_err"] < 1e-3


@pytest.mark.parametrize("site,kind,check", [
    ("L2", "shuffled_tokens", "values"),
    ("Cls0", "shuffled_tokens", "values"),
    ("L2", "off_by_one_jet", "jets"),
    ("Cls0", "off_by_one_jet", "values"),
    ("L0", "leaked_padding", "counts"),
    ("L4", "leaked_padding", "counts"),
    ("L2", "wrong_site", "values"),
    ("Cls1", "wrong_site", "values"),
    ("L2", "truncated_precision", "values"),
    ("Cls1", "truncated_precision", "values"),
])
def test_broken_cache_fails(setup, tmp_path, site, kind, check):
    model, arrays, root = setup
    other = {"L2": "L4", "Cls1": "Cls0"}.get(site)
    pad = padding_row(model, arrays, site) if kind == "leaked_padding" else None
    corrupt_cache(root, tmp_path, site, "discovery", kind, other_site=other, pad_row=pad)
    with pytest.raises(CacheVerificationError) as e:
        verify(tmp_path, site, "discovery", model, arrays, checkpoint_sha256=SHA, n_sample=40)
    assert e.value.check == check


def test_wrong_checkpoint_dtype_or_site_fail(setup, tmp_path):
    import shutil

    model, arrays, root = setup
    with pytest.raises(CacheVerificationError, match="checkpoint"):
        verify(root, "L2", "discovery", model, arrays, checkpoint_sha256="1" * 64)
    with pytest.raises(CacheVerificationError, match="dtype"):
        verify(root, "L2", "discovery", model, arrays, dtype="float32", checkpoint_sha256=SHA)
    shutil.copytree(root / "L2" / "discovery", tmp_path / "L3" / "discovery")  # renamed dir
    with pytest.raises(CacheVerificationError, match="manifest says"):
        verify(tmp_path, "L3", "discovery", model, arrays, checkpoint_sha256=SHA)


def test_l0_padding_is_zero(setup):
    model, arrays, _ = setup
    assert not padding_row(model, arrays, "L0").any()
    assert padding_row(model, arrays, "L2").any()


def test_token_nuisances_hand_checked():
    np.testing.assert_allclose(dr_axis(np.array([0.3, 0.0]), np.array([0.4, 2 * np.pi - 0.1])),
                               [0.5, 0.1], rtol=1e-6)
    pt = np.array([5.0, 9.0, 1.0, 2.0, 2.0])     # jets: [5, 9, 1] and [2, 2]
    np.testing.assert_array_equal(pt_rank(pt, np.array([0, 3, 5])), [1, 0, 2, 0, 1])


def test_writer_refuses_non_empty_dir(setup):
    model, arrays, root = setup
    n = len(arrays)
    with pytest.raises(FileExistsError):
        write_cache(model, arrays, root, "discovery", ["L2"], np.zeros(n), np.zeros(n),
                    log=lambda *_: None)
