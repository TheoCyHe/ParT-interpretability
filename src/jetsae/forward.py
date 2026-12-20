"""The one ParT forward path used for activation caching, cache verification and splicing.

Every consumer of activations goes through ``run_forward`` so that a cached activation, a
fresh recomputation and a spliced forward pass are produced by the same code:
evaluation mode, float32 throughout (no autocast, TF32 off), no gradients, and each batch
trimmed to its longest jet (the model is padding-invariant, ``tests/test_model.py``).

float32 rather than the fp16 autocast used in training: the residual stream is then a
deterministic function of the jet up to GPU summation order (~1e-6 relative), so cache
verification can use a tight tolerance and splice metrics compare like with like.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from jetsae import paths
from jetsae.model import Intervention, ParT, top_logit
from jetsae.train import Tensors

CHECKSUMS_PATH = Path(__file__).resolve().parents[2] / "configs" / "part" / "checkpoints.sha256"


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def committed_checksums(path: str | Path = CHECKSUMS_PATH) -> dict[str, str]:
    """{'part_seed0/best.pt': sha256, ...} from configs/part/checkpoints.sha256."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split()
            out[name] = digest
    return out


def set_fp32_precision() -> dict[str, object]:
    """Full float32 matmuls and convolutions (no TF32). Returns the settings, for manifests."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {"dtype": "float32", "autocast": False, "matmul_precision": "highest",
            "allow_tf32": False, "mode": "eval"}


def load_part(
    run_name: str, which: str = "best", device: torch.device | str = "cpu",
    run_dir: str | Path | None = None, verify_checksum: bool = True,
) -> tuple[ParT, dict]:
    """Load a ParT checkpoint in eval mode. Returns (model, info with path, sha256, epoch).

    The checksum is compared with configs/part/checkpoints.sha256 when the checkpoint is
    listed there; an unlisted checkpoint (e.g. a CPU smoke run) is allowed but flagged.
    """
    run_dir = Path(run_dir) if run_dir is not None else paths.part_run_dir(run_name)
    path = run_dir / f"{which}.pt"
    digest = sha256_file(path)
    key = f"{run_name}/{which}.pt"
    expected = committed_checksums().get(key)
    if verify_checksum and expected is not None and digest != expected:
        raise ValueError(f"{path}: sha256 {digest} != committed {expected} ({CHECKSUMS_PATH})")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ParT.from_config(ckpt["config"]["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    info = {"run_name": run_name, "which": which, "path": str(path), "sha256": digest,
            "checksum_listed": expected is not None, "epoch": ckpt.get("epoch"),
            "val_auc": ckpt.get("val_auc")}
    return model, info


@dataclass
class ForwardBatch:
    """One batch: rows idx into the data, mask [B, P], top-vs-QCD logit [B], acts by site."""

    idx: Tensor
    mask: Tensor
    logit: Tensor
    acts: dict[str, Tensor]


@torch.no_grad()
def run_forward(
    model: ParT, data: Tensors, batch_size: int, capture: Iterable[str] = (),
    interventions: Mapping[str, Intervention] | None = None,
    order: Tensor | np.ndarray | None = None,
) -> Iterator[ForwardBatch]:
    """Yield ForwardBatch for consecutive batches of rows (in ``order`` if given).

    Particle-site activations are [B, P, d] with P the batch's longest jet; select real
    tokens with ``mask``. Class-token sites are [B, d].
    """
    model.eval()
    capture = tuple(capture)
    device = data.label.device
    n = len(data)
    rows = (torch.arange(n, device=device) if order is None
            else torch.as_tensor(np.asarray(order), device=device, dtype=torch.long))
    for i in range(0, len(rows), batch_size):
        idx = rows[i:i + batch_size]
        feats, vecs, mask, _ = data.batch(idx)
        with torch.autocast(device.type, enabled=False):
            out = model(feats, vecs, mask, interventions=interventions, capture=capture)
        logits, acts = (out if capture else (out, {}))
        yield ForwardBatch(idx, mask, top_logit(logits.float()), acts)


def predict_logits(
    model: ParT, data: Tensors, batch_size: int = 512,
    interventions: Mapping[str, Intervention] | None = None,
) -> np.ndarray:
    """Top-vs-QCD logits [n] float32 for every jet, in order, via run_forward."""
    return torch.cat([b.logit.cpu() for b in run_forward(
        model, data, batch_size, interventions=interventions)]).numpy()


@torch.no_grad()
def fill_batchnorm(model: ParT, data: Tensors, batch_size: int) -> int:
    """Cumulative BatchNorm statistics over data (train mode, dropout off). Returns #BNs."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.eval()
    for i in range(0, len(data), batch_size):
        idx = torch.arange(i, min(i + batch_size, len(data)), device=data.label.device)
        feats, vecs, mask, _ = data.batch(idx)
        model(feats, vecs, mask)
    model.eval()
    return len(bns)
