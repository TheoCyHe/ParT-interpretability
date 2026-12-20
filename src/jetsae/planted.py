"""Planted-signal test: the SAE must recover known sparse features from synthetic data.

Synthetic data: m ground-truth unit directions f_j in R^d; each row is an offset vector plus
a sum of k_true randomly chosen features with magnitudes 1 + Exp(1), plus Gaussian noise.
A trained SAE passes if
- recovery: at least ``min_recovered`` of the true features have a decoder column with
  cosine ≥ ``cos_threshold``, and
- fidelity: held-out FVU ≤ ``max_fvu``,
both measured on rows the SAE never saw. A deliberately broken SAE must fail:
- ``frozen_decoder``: the decoder stays at its random initialization (fails recovery);
- ``shuffled_latents``: decoder columns are permuted after training, breaking the pairing
  between what a latent detects and what it writes (fails fidelity).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from jetsae.sae import SAEConfig, eval_sae, geometric_median, train_sae

BROKEN = ("frozen_decoder", "shuffled_latents")


def make_planted(d: int, m: int, k_true: int, n: int, noise: float = 0.02, seed: int = 0
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Returns (X [n, d] float32, features [m, d] unit rows)."""
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(m, d))
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    offset = rng.normal(size=d) * 2.0
    idx = np.argsort(rng.random((n, m)), axis=1)[:, :k_true]
    mag = 1.0 + rng.exponential(1.0, size=(n, k_true))
    X = offset + np.einsum("nk,nkd->nd", mag, F[idx]) + noise * rng.normal(size=(n, d))
    return X.astype(np.float32), F


def recovery(W_dec: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Best cosine between each true feature [m, d] and any decoder column (W_dec [d, n])."""
    D = W_dec / np.linalg.norm(W_dec, axis=0, keepdims=True)
    return (features @ D).max(axis=1)


def run_planted(
    d: int = 32, m: int = 48, k_true: int = 3, n_train: int = 40000, n_test: int = 5000,
    expansion: int = 4, k: int | None = None, n_steps: int = 3000, batch_size: int = 512,
    lr: float = 2e-3, broken: str | None = None, seed: int = 0, device: str = "cpu",
    cos_threshold: float = 0.9, min_recovered: float = 0.9, max_fvu: float = 0.1,
    arch: str = "topk",
) -> dict:
    if broken not in (None, *BROKEN):
        raise ValueError(f"broken={broken!r}; choose from {BROKEN}")
    X, F = make_planted(d, m, k_true, n_train + n_test, seed=seed)
    Xtr = torch.from_numpy(X[:n_train]).to(device)
    Xte = torch.from_numpy(X[n_train:]).to(device)
    scale = float(np.sqrt(d / (X[:n_train] ** 2).sum(1).mean()))
    b0, _ = geometric_median(X[:n_train][:5000] * scale)
    cfg = SAEConfig(d=d, n_latents=d * expansion, k=k or k_true, lr=lr, batch_size=batch_size,
                    n_steps=n_steps, dead_rows_threshold=20 * batch_size, seed=seed, arch=arch)
    model, _ = train_sae(cfg, Xtr, scale, b0, log=lambda *_: None, log_every=10**9,
                         frozen_decoder=broken == "frozen_decoder")
    if broken == "shuffled_latents":
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            model.W_dec.copy_(model.W_dec[:, torch.randperm(cfg.n_latents, generator=g)])
    cos = recovery(model.W_dec.detach().cpu().numpy(), F)
    ev = eval_sae(model, Xte)
    rec = float((cos >= cos_threshold).mean())
    passed = rec >= min_recovered and ev["fvu"] <= max_fvu
    return {"broken": broken or "none", "arch": arch, "frac_recovered": rec,
            "mean_best_cos": float(cos.mean()), "fvu": ev["fvu"], "l0": ev["l0"],
            "dead_frac": ev["dead_frac"], "passed": bool(passed),
            "config": replace(cfg).__dict__}
