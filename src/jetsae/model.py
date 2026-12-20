"""Small Particle Transformer (ParT) with read/replace hooks at every activation site.

Written for this project from the ParT paper (Qu, Li & Qian, arXiv 2202.03772) and the
design of weaver-core's ``ParticleTransformer.py`` (MIT License, Copyright (c) 2022 Huilin Qu;
https://github.com/hqucms/weaver-core). Kept from that design: particle embedding
(input BatchNorm, then LayerNorm-Linear-GELU per layer), pairwise interaction features
(ln k_T, ln z, ln Δ, ln m²) embedded by a pointwise MLP into one attention bias per head,
pre-norm particle blocks with post-attention and post-FC LayerNorms, per-head attention
scaling and a learned residual scale, a class token that attends over the particles in
class blocks, a final LayerNorm and a linear head.

Differences, all because padding here is zero-filled with an explicit mask rather than
weaver's "wrap" padding (CLAUDE.md, Data contracts):
- BatchNorms in the particle and pair embeddings see only real particles / real pairs
  (padded entries are dropped before the BatchNorm and scattered back as zeros), so
  outputs do not depend on how much padding a batch carries, in training or evaluation.
- The pair MLP runs only on real-particle pairs (both orders, including i == j), not on the
  lower triangle of the full padded matrix.
- Pairwise features are computed in float32 with autocast off (E² overflows float16).

Activation sites (CLAUDE.md): L0 = particle embedding output, L1-L4 = residual stream after
particle block i, Cls0/Cls1 = class token after class block i (before the final norm).
Shapes: particle sites [B, P, d]; class-token sites [B, d].
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping

import torch
from torch import Tensor, nn

PARTICLE_SITES = ("L0", "L1", "L2", "L3", "L4")
CLASS_SITES = ("Cls0", "Cls1")
SITES = PARTICLE_SITES + CLASS_SITES

# An intervention gets (activation, mask) and returns a replacement (same shape) or None
# to leave the activation unchanged. mask is [B, P] bool for particle sites, None for Cls.
Intervention = Callable[[Tensor, Tensor | None], Tensor | None]


# ── Pairwise features ─────────────────────────────────────────────────────────────────


def pairwise_features(vectors: Tensor, eps: float = 1e-8) -> Tensor:
    """ln k_T, ln z, ln Δ, ln m² for all particle pairs.

    vectors: [B, P, 4] (px, py, pz, E). Returns [B, P, P, 4] float32. Δ uses rapidity and
    azimuth; k_T = min(pT_i, pT_j)·Δ; z = min(pT)/(pT_i + pT_j); m² = (p_i + p_j)².
    """
    v = vectors.float()
    px, py, pz, e = v.unbind(-1)
    pt = torch.hypot(px, py)
    rap = 0.5 * torch.log1p(2 * pz / (e - pz).clamp(min=1e-20))
    phi = torch.atan2(py, px)
    dphi = (phi[:, :, None] - phi[:, None, :] + math.pi) % (2 * math.pi) - math.pi
    drap = rap[:, :, None] - rap[:, None, :]
    delta = torch.sqrt(drap**2 + dphi**2)
    ptmin = torch.minimum(pt[:, :, None], pt[:, None, :])
    lnkt = torch.log((ptmin * delta).clamp(min=eps))
    lnz = torch.log((ptmin / (pt[:, :, None] + pt[:, None, :]).clamp(min=eps)).clamp(min=eps))
    lndelta = torch.log(delta.clamp(min=eps))
    s = v[:, :, None, :] + v[:, None, :, :]
    m2 = s[..., 3] ** 2 - (s[..., :3] ** 2).sum(-1)
    lnm2 = torch.log(m2.clamp(min=eps))
    return torch.stack([lnkt, lnz, lndelta, lnm2], dim=-1)


# ── Layers ────────────────────────────────────────────────────────────────────────────


class ParticleEmbed(nn.Module):
    """[B, P, C_in] -> [B, P, d]: input BatchNorm (real particles only), then
    (LayerNorm, Linear, GELU) per layer."""

    def __init__(self, input_dim: int, dims: list[int]):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_dim)
        layers, d_in = [], input_dim
        for d in dims:
            layers += [nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU()]
            d_in = d
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        out = x.new_zeros(*x.shape[:2], self.mlp[-2].out_features)
        real = self.mlp(self.input_bn(x[mask]))
        out[mask] = real.to(out.dtype)
        return out


class PairEmbed(nn.Module):
    """Pair features [B, P, P, 4] -> attention bias [B, H, P, P] (zero for padded pairs).

    BatchNorm on the input (real pairs only), then (Linear, BatchNorm, GELU) per hidden
    layer, then a Linear to one value per head; equivalent to weaver's 1x1 Conv1d stack.
    """

    def __init__(self, input_dim: int, dims: list[int], num_heads: int):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_dim)
        layers, d_in = [], input_dim
        for d in dims:
            layers += [nn.Linear(d_in, d), nn.BatchNorm1d(d), nn.GELU()]
            d_in = d
        layers.append(nn.Linear(d_in, num_heads))
        self.mlp = nn.Sequential(*layers)
        self.num_heads = num_heads

    def forward(self, vectors: Tensor, mask: Tensor) -> Tensor:
        B, P = mask.shape
        pair_mask = mask[:, :, None] & mask[:, None, :]
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            feats = pairwise_features(vectors)[pair_mask]  # [N_pairs, 4] float32
            feats = self.input_bn(feats)
        real = self.mlp(feats)
        out = real.new_zeros(B, P, P, self.num_heads)
        out[pair_mask] = real
        return out.permute(0, 3, 1, 2)


class Block(nn.Module):
    """ParT block: pre-norm attention with per-head scaling and post-attention LayerNorm,
    then pre-norm FFN with post-FC LayerNorm, and a learned residual scale."""

    def __init__(self, d: int, num_heads: int, ffn_ratio: int, dropout: float):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, d // num_heads
        self.pre_attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, num_heads, dropout=dropout, batch_first=True)
        self.post_attn_norm = nn.LayerNorm(d)
        self.c_attn = nn.Parameter(torch.ones(num_heads))
        self.dropout = nn.Dropout(dropout)
        self.pre_fc_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * ffn_ratio)
        self.act = nn.GELU()
        self.act_dropout = nn.Dropout(dropout)
        self.post_fc_norm = nn.LayerNorm(d * ffn_ratio)
        self.fc2 = nn.Linear(d * ffn_ratio, d)
        self.w_resid = nn.Parameter(torch.ones(d))

    def _scale_heads(self, x: Tensor) -> Tensor:
        B, T, d = x.shape
        return (x.view(B, T, self.num_heads, self.head_dim) * self.c_attn[:, None]).view(B, T, d)

    def forward(self, x: Tensor, attn_mask: Tensor, x_cls: Tensor | None = None) -> Tensor:
        """Particle block: x [B, P, d], attn_mask [B*H, P, P] additive.
        Class block: x_cls [B, 1, d] attends over cat(x_cls, x); attn_mask [B*H, 1, 1+P]."""
        if x_cls is None:
            residual = x
            h = self.pre_attn_norm(x)
            h = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)[0]
        else:
            residual = x_cls
            u = self.pre_attn_norm(torch.cat([x_cls, x], dim=1))
            # the query is the raw class token, as in weaver
            h = self.attn(x_cls, u, u, attn_mask=attn_mask, need_weights=False)[0]
        h = self.post_attn_norm(self._scale_heads(h))
        x = self.dropout(h) + residual
        residual = x
        h = self.act_dropout(self.act(self.fc1(self.pre_fc_norm(x))))
        h = self.dropout(self.fc2(self.post_fc_norm(h)))
        return h + self.w_resid * residual


# ── Model ─────────────────────────────────────────────────────────────────────────────


class ParT(nn.Module):
    """Small ParT top tagger. forward() returns logits [B, num_classes] (class 1 = top)."""

    def __init__(
        self, input_dim: int = 7, pair_input_dim: int = 4,
        embed_dims: Iterable[int] = (128, 512, 128), pair_embed_dims: Iterable[int] = (64, 64, 64),
        num_heads: int = 4, num_layers: int = 4, num_cls_layers: int = 2, ffn_ratio: int = 4,
        dropout: float = 0.1, num_classes: int = 2,
    ):
        super().__init__()
        embed_dims, pair_embed_dims = list(embed_dims), list(pair_embed_dims)
        d = embed_dims[-1]
        self.num_heads = num_heads
        self.embed = ParticleEmbed(input_dim, embed_dims)
        self.pair_embed = PairEmbed(pair_input_dim, pair_embed_dims, num_heads)
        self.blocks = nn.ModuleList(
            Block(d, num_heads, ffn_ratio, dropout) for _ in range(num_layers)
        )
        self.cls_blocks = nn.ModuleList(
            Block(d, num_heads, ffn_ratio, 0.0) for _ in range(num_cls_layers)
        )
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, num_classes)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    @classmethod
    def from_config(cls, model_cfg: Mapping) -> ParT:
        keys = ("input_dim", "pair_input_dim", "embed_dims", "pair_embed_dims", "num_heads",
                "num_layers", "num_cls_layers", "ffn_ratio", "dropout", "num_classes")
        return cls(**{k: model_cfg[k] for k in keys if k in model_cfg})

    @staticmethod
    def _site(site: str, act: Tensor, mask: Tensor | None, interventions, captured, capture):
        fn = interventions.get(site) if interventions else None
        if fn is not None:
            new = fn(act, mask)
            if new is not None:
                if new.shape != act.shape:
                    raise ValueError(
                        f"{site}: replacement {tuple(new.shape)} != {tuple(act.shape)}"
                    )
                act = new.to(act.dtype)
        if site in capture:
            captured[site] = act
        return act

    def forward(
        self, features: Tensor, vectors: Tensor, mask: Tensor,
        interventions: Mapping[str, Intervention] | None = None,
        capture: Iterable[str] = (),
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """features [B, P, 7], vectors [B, P, 4], mask [B, P] bool.

        interventions: site -> fn(act, mask) returning a replacement or None (read-only).
        capture: sites whose (post-intervention) activations to return.
        Returns logits, or (logits, {site: activation}) if capture is non-empty.
        """
        capture = set(capture)
        unknown = (capture | set(interventions or {})) - set(SITES)
        if unknown:
            raise KeyError(f"unknown sites {sorted(unknown)}; valid: {SITES}")
        captured: dict[str, Tensor] = {}
        mask = mask.bool()
        B, P = mask.shape
        H = self.num_heads
        neg = torch.zeros(B, P, dtype=torch.float32, device=mask.device).masked_fill(
            ~mask, float("-inf")
        )

        x = self.embed(features, mask)
        x = self._site("L0", x, mask, interventions, captured, capture)
        bias = self.pair_embed(vectors, mask)  # [B, H, P, P]
        attn_mask = (bias.float() + neg[:, None, None, :]).reshape(B * H, P, P)
        for i, blk in enumerate(self.blocks, start=1):
            x = blk(x, attn_mask.to(x.dtype))
            x = self._site(f"L{i}", x, mask, interventions, captured, capture)

        logits = self._head(x, mask, neg, interventions, captured, capture)
        return (logits, captured) if capture else logits

    def _head(self, x: Tensor, mask: Tensor, neg: Tensor, interventions, captured,
              capture) -> Tensor:
        B, P = mask.shape
        H = self.num_heads
        cls_neg = torch.cat([neg.new_zeros(B, 1), neg], dim=1)  # class token never masked
        cls_mask = cls_neg[:, None, None, :].expand(B, H, 1, P + 1).reshape(B * H, 1, P + 1)
        x_cls = self.cls_token.expand(B, 1, -1).to(x.dtype)
        for i, blk in enumerate(self.cls_blocks):
            x_cls = blk(x, cls_mask.to(x.dtype), x_cls=x_cls)
            x_cls = self._site(f"Cls{i}", x_cls[:, 0], None, interventions, captured,
                                capture)[:, None]
        return self.fc(self.norm(x_cls[:, 0]))

    def head(self, x: Tensor, mask: Tensor) -> Tensor:
        """Logits [B, num_classes] from the L4 activation x [B, P, d] and mask [B, P]: the
        class blocks, final norm and linear head only. The class blocks never see the input
        particles or the pair features, so head(L4 activation) equals forward()."""
        mask = mask.bool()
        neg = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device).masked_fill(
            ~mask, float("-inf")
        )
        return self._head(x, mask, neg, None, {}, set())


def top_logit(logits: Tensor) -> Tensor:
    """Top-vs-QCD logit: logits[:, 1] - logits[:, 0] (class 1 = top)."""
    return logits[:, 1] - logits[:, 0]


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = ["ParT", "SITES", "PARTICLE_SITES", "CLASS_SITES", "pairwise_features", "top_logit",
           "n_params"]
