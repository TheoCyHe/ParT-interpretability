"""TopK sparse autoencoder with AuxK, ported from the ESM-2 cross-seed release.

Source: TheoCyHe/esm2-saes-cross-seed-reproducibility v1.0, ``src/sae/train.py`` and
``src/sae/compute_b_dec.py`` (MIT License, Copyright (c) 2026 Theodore He). Kept from it:
the TopK architecture (Gao et al. 2024), AuxK dead-latent revival, decoder columns
renormalized to unit norm after every step with the parallel gradient component projected
out first, a trainable b_dec initialized at the geometric median (Weiszfeld), AdamW with
b_dec excluded from weight decay, gradient clipping, and MSE averaged over batch and
dimensions for both the main and the AuxK loss.

Changes for this project (docs/DECISIONS.md):
- Inputs are multiplied by one scalar per site, ``scale``, chosen on sae_train so the mean
  squared norm is d. The SAE works internally on scaled inputs; ``encode`` takes raw
  activations and ``decode``/``reconstruct`` return raw-scale activations, so splicing
  needs no extra bookkeeping.
- AuxK uses k_aux = 64 (Nov 24 second batch, item 2).
- BatchTopK (Bussmann, Leask & Nanda 2024) is an optional variant: during training the
  k·B largest pre-activations in a batch of B rows are kept; at inference a single threshold
  θ (a running mean of the smallest kept activation) is used, so L0 varies per row.
- ``relu_l1`` is the classic ReLU SAE with an L1 penalty on the latents (the baseline):
  z = ReLU(pre), loss = MSE + l1_coef · mean over rows of Σ_i z_i (scaled space; decoder
  columns unit norm, so this is the usual decoder-norm-weighted penalty). No AuxK; k is only
  the target L0 used to name and tune it.

Shapes: x [n, d]; z [n, n_latents]; W_enc [n_latents, d]; W_dec [d, n_latents].
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import Tensor, nn


@dataclass
class SAEConfig:
    d: int
    n_latents: int
    k: int
    arch: str = "topk"              # "topk", "batchtopk" or "relu_l1"
    l1_coef: float = 0.0            # relu_l1 only
    k_aux: int = 64
    aux_coef: float = 1.0 / 32
    lr: float = 2e-4
    weight_decay: float = 0.01      # AdamW default, as in the ESM-2 release; not on b_dec
    batch_size: int = 4096
    n_steps: int = 15000
    grad_clip: float | None = 1.0
    dead_rows_threshold: int = 1_000_000   # dead for AuxK after this many rows without firing
    theta_momentum: float = 0.99    # BatchTopK threshold running mean
    seed: int = 0


def geometric_median(X: np.ndarray, eps: float = 1e-6, max_iter: int = 300
                     ) -> tuple[np.ndarray, int]:
    """Weiszfeld's algorithm in float64 (ported). Returns (median [d], iterations run)."""
    Xd = np.asarray(X, np.float64)
    y = Xd.mean(axis=0)
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 (returned after the loop)
        dist = np.sqrt(((Xd - y) ** 2).sum(axis=1))
        w = 1.0 / np.maximum(dist, eps)
        y_new = (w[:, None] * Xd).sum(axis=0) / w.sum()
        shift = float(np.sqrt(((y_new - y) ** 2).sum()))
        y = y_new
        if shift < eps:
            break
    return y, it


class TopKSAE(nn.Module):
    def __init__(self, d: int, n_latents: int, k: int, scale: float = 1.0,
                 b_dec_init: Tensor | np.ndarray | None = None, arch: str = "topk"):
        super().__init__()
        if arch not in ("topk", "batchtopk", "relu_l1"):
            raise ValueError(f"arch {arch!r}: expected 'topk', 'batchtopk' or 'relu_l1'")
        self.d, self.n_latents, self.k, self.arch = d, n_latents, k, arch
        self.W_enc = nn.Parameter(torch.empty(n_latents, d))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.W_dec = nn.Parameter(torch.empty(d, n_latents))
        b = torch.zeros(d) if b_dec_init is None else torch.as_tensor(b_dec_init).float().clone()
        if b.shape != (d,):
            raise ValueError(f"b_dec_init shape {tuple(b.shape)} != ({d},)")
        self.b_dec = nn.Parameter(b)
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.register_buffer("theta", torch.tensor(float("nan")))   # BatchTopK only
        nn.init.kaiming_uniform_(self.W_enc)
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)
            self.W_dec /= self.W_dec.norm(dim=0, keepdim=True)

    # ── core (scaled space) ──────────────────────────────────────────────────────────
    def encode_pre(self, xs: Tensor) -> Tensor:
        """ReLU pre-activations of scaled inputs."""
        return torch.relu((xs - self.b_dec) @ self.W_enc.T + self.b_enc)

    @staticmethod
    def gate_topk(pre: Tensor, k: int) -> Tensor:
        top = torch.topk(pre, k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, top.indices, top.values)

    def gate(self, pre: Tensor) -> Tensor:
        if self.arch == "topk":
            return self.gate_topk(pre, self.k)
        if self.arch == "relu_l1":
            return pre
        if self.training:
            flat = pre.flatten()
            n_keep = min(self.k * pre.shape[0], flat.numel())
            top = torch.topk(flat, n_keep)
            z = torch.zeros_like(flat).scatter_(0, top.indices, top.values).view_as(pre)
            return z
        if torch.isnan(self.theta):
            raise RuntimeError("BatchTopK threshold not set; train first")
        return pre * (pre > self.theta)

    def forward(self, xs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Scaled in, scaled out: (x_hat_s, z, pre)."""
        pre = self.encode_pre(xs)
        z = self.gate(pre)
        return z @ self.W_dec.T + self.b_dec, z, pre

    # ── raw-scale interface (analysis, splicing) ─────────────────────────────────────
    def encode(self, x: Tensor) -> Tensor:
        return self.gate(self.encode_pre(x.float() * self.scale))

    def decode(self, z: Tensor) -> Tensor:
        return (z @ self.W_dec.T + self.b_dec) / self.scale

    def reconstruct(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    # ── training helpers (ported) ────────────────────────────────────────────────────
    def auxk_loss(self, residual: Tensor, pre: Tensor, dead: Tensor, k_aux: int) -> Tensor | None:
        """Top-k_aux dead latents reconstruct the (detached) residual, without b_dec."""
        n_dead = int(dead.sum())
        if n_dead == 0:
            return None
        masked = pre.masked_fill(~dead.unsqueeze(0), float("-inf"))
        z_aux = self.gate_topk(masked, min(k_aux, n_dead))
        z_aux = torch.nan_to_num(z_aux, neginf=0.0).clamp_min(0.0)
        return ((z_aux @ self.W_dec.T - residual) ** 2).mean()

    @torch.no_grad()
    def project_decoder_grad(self) -> None:
        if self.W_dec.grad is None:
            return
        dots = (self.W_dec * self.W_dec.grad).sum(dim=0, keepdim=True)
        self.W_dec.grad.sub_(self.W_dec * dots)

    @torch.no_grad()
    def renorm_decoder(self) -> None:
        self.W_dec /= self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8)


def train_sae(
    cfg: SAEConfig, X: Tensor, scale: float, b_dec_init: np.ndarray, log=print,
    log_every: int = 1000, frozen_decoder: bool = False, snapshot_steps=(),
) -> tuple[TopKSAE, dict]:
    """Train on rows of X (raw activations, any float dtype, on the training device).

    Batches are drawn from a fresh permutation each epoch (seeded). frozen_decoder keeps
    W_dec at its random initialization (the frozen-random-decoder control, and a broken SAE
    for the planted-signal test). Returns (model in eval mode, training summary).

    snapshot_steps: steps after which a CPU copy of the state dict is kept, returned in
    summary["snapshots"] as {step: state_dict}. The learning rate is constant and the batch
    order depends only on cfg.seed, so the snapshot at step N is the model an N-step run
    would produce (up to GPU floating-point nondeterminism).
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = X.device
    model = TopKSAE(cfg.d, cfg.n_latents, cfg.k, scale, b_dec_init, cfg.arch).to(device)
    if frozen_decoder:
        model.W_dec.requires_grad_(False)
    decay = [p for n, p in model.named_parameters() if n != "b_dec" and p.requires_grad]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": [model.b_dec], "weight_decay": 0.0}], lr=cfg.lr)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    n = X.shape[0]
    since_fired = torch.zeros(cfg.n_latents, dtype=torch.long, device=device)
    fire_counts = torch.zeros(cfg.n_latents, dtype=torch.long, device=device)
    perm, pos, epoch = torch.randperm(n, generator=gen, device=device), 0, 0
    run_mse, run_aux, t0 = 0.0, 0.0, time.time()
    theta_sum, theta_w = 0.0, 0.0
    snaps = {int(st): None for st in snapshot_steps if int(st) <= cfg.n_steps}
    snap_info = {}
    model.train()
    for step in range(1, cfg.n_steps + 1):
        if pos + cfg.batch_size > n:
            perm, pos, epoch = torch.randperm(n, generator=gen, device=device), 0, epoch + 1
        xs = X[perm[pos:pos + cfg.batch_size]].float() * scale
        pos += cfg.batch_size
        x_hat, z, pre = model(xs)
        mse = ((x_hat - xs) ** 2).mean()
        dead = since_fired > cfg.dead_rows_threshold
        if cfg.arch == "relu_l1":
            aux = None
            loss = mse + cfg.l1_coef * z.sum(dim=-1).mean()
        else:
            aux = model.auxk_loss((xs - x_hat).detach(), pre, dead, cfg.k_aux)
            loss = mse if aux is None else mse + cfg.aux_coef * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not frozen_decoder:
            model.project_decoder_grad()
        if cfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if not frozen_decoder:
            model.renorm_decoder()
        active = z > 0
        fired = active.any(dim=0)
        since_fired += xs.shape[0]
        since_fired[fired] = 0
        fire_counts += active.sum(dim=0)
        if cfg.arch == "batchtopk":
            kept = z[active]
            if kept.numel():
                m = cfg.theta_momentum
                theta_sum = m * theta_sum + (1 - m) * float(kept.min().detach())
                theta_w = m * theta_w + (1 - m)
        run_mse += float(mse.detach())
        run_aux += 0.0 if aux is None else float(aux.detach())
        if step in snaps:
            snaps[step] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            snap_info[step] = {"epochs": epoch + pos / n,
                               "n_dead_train": int((since_fired > cfg.dead_rows_threshold).sum()),
                               "never_fired_train": int((fire_counts == 0).sum())}
        if step % log_every == 0 or step == cfg.n_steps:
            k = log_every if step % log_every == 0 else step % log_every
            log(f"  step {step}/{cfg.n_steps} epoch {epoch} mse {run_mse / k:.4f} "
                f"aux {run_aux / k:.4f} dead {int(dead.sum())} {time.time() - t0:.0f} s")
            run_mse, run_aux = 0.0, 0.0
    if cfg.arch == "batchtopk":
        model.theta.fill_(theta_sum / max(theta_w, 1e-12))
    model.eval()
    summary = {"steps": cfg.n_steps, "epochs": epoch + pos / n, "train_s": time.time() - t0,
               "n_dead_train_end": int((since_fired > cfg.dead_rows_threshold).sum()),
               "never_fired_train": int((fire_counts == 0).sum()),
               "theta": float(model.theta) if cfg.arch == "batchtopk" else None}
    if snaps:
        summary["snapshots"] = snaps
        summary["snapshot_info"] = snap_info
    return model, summary


@torch.no_grad()
def eval_sae(model: TopKSAE, X: Tensor, batch_size: int = 65536) -> dict:
    """Label-free metrics on held-out raw activations: FVU (fraction of variance
    unexplained), dead fraction (latents never active on X), L0 (mean active latents)."""
    model.eval()
    mean = X.float().mean(0)
    sse, sst, l0, n = 0.0, 0.0, 0.0, 0
    ever = torch.zeros(model.n_latents, dtype=torch.bool, device=X.device)
    for a in range(0, X.shape[0], batch_size):
        x = X[a:a + batch_size].float()
        z = model.encode(x)
        x_hat = model.decode(z)
        sse += float(((x - x_hat) ** 2).sum())
        sst += float(((x - mean) ** 2).sum())
        act = z > 0
        l0 += float(act.sum())
        ever |= act.any(0)
        n += x.shape[0]
    return {"fvu": sse / sst, "dead_frac": float((~ever).float().mean()), "l0": l0 / n,
            "n_rows": n}


@torch.no_grad()
def firing_counts(model: TopKSAE, X: Tensor, batch_size: int = 65536) -> np.ndarray:
    """Number of rows of X on which each latent is active. [n_latents] int64."""
    model.eval()
    c = torch.zeros(model.n_latents, dtype=torch.long, device=X.device)
    for a in range(0, X.shape[0], batch_size):
        c += (model.encode(X[a:a + batch_size].float()) > 0).sum(0)
    return c.cpu().numpy()


def decoder_match(W_a: np.ndarray, W_b: np.ndarray, alive_a: np.ndarray | None = None,
                  alive_b: np.ndarray | None = None, threshold: float = 0.9) -> dict:
    """Cross-seed latent matching by decoder direction. W_* [d, n] (columns unit norm or not).

    For each (alive) latent of A, the best cosine with any (alive) latent of B. Returns the
    fraction of A's latents with best cosine ≥ threshold and the median best cosine."""
    A = W_a / np.linalg.norm(W_a, axis=0, keepdims=True)
    B = W_b / np.linalg.norm(W_b, axis=0, keepdims=True)
    if alive_a is not None:
        A = A[:, alive_a]
    if alive_b is not None:
        B = B[:, alive_b]
    best = (A.T @ B).max(axis=1) if A.shape[1] and B.shape[1] else np.zeros(A.shape[1])
    return {"frac_matched": float((best >= threshold).mean()) if len(best) else float("nan"),
            "median_best_cos": float(np.median(best)) if len(best) else float("nan"),
            "n_a": int(A.shape[1]), "n_b": int(B.shape[1])}


def decode_codes(model: TopKSAE, idx: np.ndarray, val: np.ndarray,
                 inactive: int = 65535) -> np.ndarray:
    """Raw-scale reconstructions [n, d] from exported codes (idx [n, k] uint16, val [n, k]);
    slots with idx == inactive are skipped. Equals model.reconstruct on the same rows."""
    W = model.W_dec.detach().cpu().double().numpy()            # [d, n_latents]
    i = idx.astype(np.int64)
    v = np.where(i == inactive, 0.0, val.astype(np.float64))
    i = np.where(i == inactive, 0, i)
    x = np.einsum("nk,dnk->nd", v, W[:, i]) + model.b_dec.detach().cpu().double().numpy()
    return (x / float(model.scale)).astype(np.float32)


def save_sae(model: TopKSAE, cfg: SAEConfig, path, extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), **(extra or {})}, path)


def load_sae(path, device="cpu") -> tuple[TopKSAE, SAEConfig]:
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = SAEConfig(**blob["config"])
    sd = blob["state_dict"]
    model = TopKSAE(cfg.d, cfg.n_latents, cfg.k, float(sd["scale"]), None, cfg.arch)
    model.load_state_dict(sd)
    return model.to(device).eval(), cfg


def n_latents_for(d: int, expansion: int) -> int:
    return int(d * expansion)


__all__ = ["SAEConfig", "TopKSAE", "train_sae", "eval_sae", "geometric_median", "save_sae",
           "load_sae", "n_latents_for", "firing_counts", "decoder_match", "decode_codes"]
