import json

import numpy as np
import pytest
import torch

from jetsae.data import JetArrays
from jetsae.train import Tensors, lr_at, metrics, train


def test_lr_schedule():
    kw = dict(total=100, lr=1e-3, final_lr=1e-5, decay_fraction=0.3)
    assert lr_at(0, **kw) == 1e-3 and lr_at(69, **kw) == 1e-3
    assert lr_at(70, **kw) == pytest.approx(1e-3)
    assert lr_at(85, **kw) == pytest.approx(1e-3 + (1e-5 - 1e-3) * 0.5)
    assert lr_at(100, **kw) == pytest.approx(1e-5)


def test_metrics_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))["auc"] == 1.0
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20000)
    assert abs(metrics(y, rng.normal(size=20000))["auc"] - 0.5) < 0.02


def toy_arrays(n, P=16, seed=0):
    """Separable toy jets: 'top' jets have more particles and shifted features."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    n_part = np.where(label == 1, rng.integers(8, P + 1, n), rng.integers(2, 8, n))
    mask = np.arange(P)[None, :] < n_part[:, None]
    feats = (rng.normal(size=(n, P, 7)) + label[:, None, None]).astype(np.float32)
    p3 = rng.normal(size=(n, P, 3)) * 20
    vec = np.concatenate([p3, np.sqrt((p3**2).sum(-1, keepdims=True) + 1)], -1)
    return JetArrays(np.where(mask[..., None], feats, 0).astype(np.float32),
                     np.where(mask[..., None], vec, 0).astype(np.float32), mask,
                     label.astype(np.int64), np.arange(n, dtype=np.int64))


def test_batch_trims_to_longest_jet():
    t = Tensors.from_arrays(toy_arrays(50), torch.device("cpu"))
    idx = torch.tensor([0, 1, 2])
    _, _, mask, _ = t.batch(idx)
    assert mask.shape[1] == int(t.mask[idx].sum(1).max())


def test_train_end_to_end(tmp_path):
    cfg = {
        "run_name": "toy", "seed": 0,
        "model": dict(input_dim=7, pair_input_dim=4, embed_dims=[16, 16], pair_embed_dims=[8],
                      num_heads=2, num_layers=1, num_cls_layers=1, ffn_ratio=2, dropout=0.0),
        "train": dict(epochs=3, batch_size=32, lr=1e-3, betas=[0.95, 0.999], eps=1e-5,
                      weight_decay=0.0, final_lr=1e-5, decay_fraction=0.3, amp=True,
                      grad_clip=1.0),
    }
    dev = torch.device("cpu")
    tr, va, te = (Tensors.from_arrays(toy_arrays(n, seed=s), dev)
                  for n, s in ((320, 1), (200, 2), (200, 3)))
    res = train(cfg, tr, va, te, tmp_path, log=lambda *a: None)
    assert res["steps"] == 30 and res["test_auc"] > 0.8
    assert (tmp_path / "best.pt").exists() and (tmp_path / "test_predictions.parquet").exists()
    assert json.loads((tmp_path / "metrics.json").read_text())["n_train"] == 320
