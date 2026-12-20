"""ParT training: Rai & Ganguly's recipe (configs/part/seed0.yaml, `train` section).

AdamW, flat learning rate then linear decay to ``final_lr`` over the last
``decay_fraction`` of steps, fp16 autocast with gradient scaling on GPU, gradient clipping,
best checkpoint by validation AUC, then test metrics with that checkpoint.

Datasets are held in memory (on the GPU when there is one) and each batch is trimmed to its
longest jet; the model is padding-invariant (tests/test_model.py), so trimming is exact.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from jetsae.data import JetArrays
from jetsae.model import ParT, n_params, top_logit


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Tensors:
    """A split as tensors on one device."""

    features: torch.Tensor
    vectors: torch.Tensor
    mask: torch.Tensor
    label: torch.Tensor
    jet_id: torch.Tensor

    @classmethod
    def from_arrays(cls, a: JetArrays, device: torch.device) -> Tensors:
        t = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
        return cls(t(a.features), t(a.vectors), t(a.mask), t(a.label), t(a.jet_id))

    def __len__(self) -> int:
        return len(self.label)

    def batch(self, idx: torch.Tensor):
        """Rows idx, trimmed to the longest jet among them (particles are p_T-sorted)."""
        mask = self.mask[idx]
        P = int(mask.sum(1).max())
        return self.features[idx, :P], self.vectors[idx, :P], mask[:, :P], self.label[idx]


def lr_at(step: int, total: int, lr: float, final_lr: float, decay_fraction: float) -> float:
    """Flat at lr, then linear to final_lr over the last decay_fraction of steps."""
    start = int(round(total * (1 - decay_fraction)))
    if step < start:
        return lr
    return lr + (final_lr - lr) * (step - start) / max(1, total - start)


@torch.no_grad()
def predict(model: ParT, data: Tensors, batch_size: int, amp: bool) -> np.ndarray:
    """Top-vs-QCD logits for every jet, in order. Returns [n] float32."""
    model.eval()
    out = []
    for i in range(0, len(data), batch_size):
        idx = torch.arange(i, min(i + batch_size, len(data)), device=data.label.device)
        feats, vecs, mask, _ = data.batch(idx)
        with torch.autocast(data.label.device.type, dtype=torch.float16, enabled=amp):
            out.append(top_logit(model(feats, vecs, mask).float()).cpu())
    return torch.cat(out).numpy()


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """AUC and background rejection 1/eps_B at signal efficiency 30% and 50%."""
    fpr, tpr, _ = roc_curve(labels, scores)
    rej = {}
    for eff in (0.3, 0.5):
        eps_b = float(np.interp(eff, tpr, fpr))
        rej[f"rej{int(eff * 100)}"] = 1.0 / eps_b if eps_b > 0 else float("inf")
    return {"auc": float(roc_auc_score(labels, scores)), **rej}


def train(
    cfg: dict, train_data: Tensors, val_data: Tensors, test_data: Tensors, run_dir: Path,
    log=print,
) -> dict:
    """Train per cfg['train']; write checkpoints, history.csv, metrics.json to run_dir."""
    tc = cfg["train"]
    device = train_data.label.device
    amp = bool(tc.get("amp", False)) and device.type == "cuda"
    seed_everything(cfg["seed"])
    model = ParT.from_config(cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=tuple(tc["betas"]),
                            eps=tc["eps"], weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    bs, epochs = tc["batch_size"], tc["epochs"]
    steps_per_epoch = len(train_data) // bs  # drop the last partial batch
    total = steps_per_epoch * epochs
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    log(f"params {n_params(model):,} | train {len(train_data):,} val {len(val_data):,} "
        f"test {len(test_data):,} | {steps_per_epoch} steps/epoch x {epochs} | amp {amp}")

    history, best_auc, step, t_start = [], -1.0, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        t0, loss_sum = time.time(), 0.0
        perm = torch.randperm(len(train_data), generator=gen).to(device)
        for b in range(steps_per_epoch):
            lr = lr_at(step, total, tc["lr"], tc["final_lr"], tc["decay_fraction"])
            for g in opt.param_groups:
                g["lr"] = lr
            feats, vecs, mask, y = train_data.batch(perm[b * bs:(b + 1) * bs])
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(feats, vecs, mask)
            loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item()
            step += 1
        val_scores = predict(model, val_data, 4 * bs, amp)
        val_labels = val_data.label.cpu().numpy()
        val = metrics(val_labels, val_scores)
        val_loss = float(F.binary_cross_entropy_with_logits(
            torch.from_numpy(val_scores), torch.from_numpy(val_labels).float()))
        row = {"epoch": epoch, "step": step, "lr": lr, "train_loss": loss_sum / steps_per_epoch,
               "val_loss": val_loss, "val_auc": val["auc"], "val_rej30": val["rej30"],
               "epoch_s": time.time() - t0}
        history.append(row)
        improved = val["auc"] > best_auc
        if improved:
            best_auc = val["auc"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_auc": best_auc,
                        "config": cfg}, run_dir / "best.pt")
        log(f"epoch {epoch:2d} | lr {lr:.2e} | train {row['train_loss']:.4f} | "
            f"val loss {val_loss:.4f} auc {val['auc']:.5f} rej30 {val['rej30']:.1f} | "
            f"{row['epoch_s']:.0f} s{' *' if improved else ''}")
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    train_s = time.time() - t_start
    torch.save({"model": model.state_dict(), "epoch": epochs, "config": cfg}, run_dir / "last.pt")
    test_labels = test_data.label.cpu().numpy()
    test_last = metrics(test_labels, predict(model, test_data, 4 * bs, amp))  # final epoch

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_scores = predict(model, test_data, 4 * bs, amp)
    test = metrics(test_labels, test_scores)
    pd.DataFrame({"jet_id": test_data.jet_id.cpu().numpy(), "label": test_labels,
                  "logit": test_scores}).to_parquet(run_dir / "test_predictions.parquet")
    result = {
        "run_name": cfg["run_name"], "seed": cfg["seed"], "n_params": n_params(model),
        "best_epoch": ckpt["epoch"], "val_auc_best": best_auc,
        "test_auc": test["auc"], "test_rej30": test["rej30"], "test_rej50": test["rej50"],
        "test_auc_last": test_last["auc"], "test_rej30_last": test_last["rej30"],
        "test_rej50_last": test_last["rej50"],
        "n_train": len(train_data), "n_val": len(val_data), "n_test": len(test_data),
        "steps": step, "train_time_s": train_s,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    log(f"best epoch {result['best_epoch']} | val auc {best_auc:.5f} | test auc "
        f"{test['auc']:.5f} rej30 {test['rej30']:.1f} rej50 {test['rej50']:.1f} | "
        f"final epoch test auc {test_last['auc']:.5f} | {train_s / 60:.1f} min")
    return result
