"""Latent ablation through the splice, against firing-rate-matched controls
(docs/ATLAS.md, part E). Built and tested on ``discovery`` only; the ``causal`` split stays
locked by ``jetsae.guard`` until ``freeze-3``.

Error-preserving edit. At the site, each real token's activation x is encoded, z = E(x);
the chosen latents are edited, z → z'; and the token gets

    x' = x + D(z') − D(z) = x + W_dec (z' − z) / s,

so the SAE's reconstruction error (x − D(z)) is kept and an edit that changes nothing gives
back the original model exactly (not the spliced model). Edits:
- ``zero``:  z'_j = 0;
- ``mean``:  z'_j = μ_j, the latent's mean over all tokens of the split (zeros included),
  on every token;
- ``scale``: z'_j = α z_j (dose-response; α = 0 is ``zero``, α = 1 changes nothing).
Outcome: the change of each jet's top-vs-QCD logit.

Controls: for each target latent, latents with the nearest token firing rate and the
nearest strength when on (mean z² over firing tokens; label-free, from the SAE's held-out
``sae_train`` rows), excluding the targets. A group of m latents gets
control groups built from one matched control per member.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from jetsae.model import Intervention
from jetsae.sae import TopKSAE


def edit_intervention(sae: TopKSAE, latents: Sequence[int], mode: str, alpha: float = 0.0,
                      means: np.ndarray | None = None) -> Intervention:
    """Intervention for a particle site applying an error-preserving latent edit."""
    lat = torch.as_tensor(np.asarray(latents, np.int64))
    if mode not in ("zero", "mean", "scale"):
        raise ValueError(f"mode {mode!r}: expected 'zero', 'mean' or 'scale'")
    if mode == "mean":
        if means is None:
            raise ValueError("mode 'mean' needs means")
        mu = torch.as_tensor(np.asarray(means, np.float32))[lat]

    def fn(act: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        x = act[mask].float()
        z = sae.encode(x)[:, lat]
        if mode == "zero":
            dz = -z
        elif mode == "scale":
            dz = (alpha - 1.0) * z
        else:
            dz = mu.to(z) - z
        delta = (dz @ sae.W_dec[:, lat].T) / sae.scale
        out = act.clone()
        out[mask] = (x + delta).to(act.dtype)
        return out

    return fn


def matched_controls(freq: np.ndarray, targets: Sequence[int], n: int,
                     rng: np.random.Generator, eligible: np.ndarray | None = None,
                     strength: np.ndarray | None = None) -> np.ndarray:
    """For each target, the n latents nearest in log10 firing rate, excluding all targets and
    ineligible (e.g. dead) latents; ties broken at random. With ``strength`` (mean z² over a
    latent's firing tokens; DECISIONS.md Nov 26, item 9), nearest in (log10 rate,
    log10 strength), each axis divided by its SD over the candidates.
    Returns [len(targets), n] latent indices."""
    freq = np.asarray(freq, np.float64)
    ok = np.ones(len(freq), bool) if eligible is None else np.asarray(eligible, bool).copy()
    ok[list(targets)] = False
    ok &= freq > 0
    feats = [np.log10(np.maximum(freq, 1e-300))]
    if strength is not None:
        st = np.asarray(strength, np.float64)
        ok &= st > 0
        feats.append(np.log10(np.maximum(st, 1e-300)))
    cand = np.flatnonzero(ok)
    F = np.stack(feats, axis=1)
    sd = F[cand].std(axis=0)
    F = F / np.where(sd > 0, sd, 1.0)
    out = np.empty((len(targets), n), np.int64)
    for i, t in enumerate(targets):
        dist = np.sqrt(((F[cand] - F[t]) ** 2).sum(1)) + 1e-12 * rng.random(len(cand))
        out[i] = cand[np.argsort(dist)[:n]]
    return out


def control_groups(freq: np.ndarray, group: Sequence[int], n: int, rng: np.random.Generator,
                   eligible: np.ndarray | None = None,
                   strength: np.ndarray | None = None) -> np.ndarray:
    """n control groups for a latent group: control group c takes, for each member, its
    c-th nearest-firing-rate latent (so the groups are disjoint). Returns [n, len(group)]."""
    m = matched_controls(freq, group, n * len(group), rng, eligible, strength)
    out = np.empty((n, len(group)), np.int64)
    used: set[int] = set()
    for i in range(len(group)):
        picks = [c for c in m[i] if c not in used][:n]
        if len(picks) < n:
            raise ValueError("not enough distinct control latents")
        used.update(picks)
        out[:, i] = picks
    return out


__all__ = ["edit_intervention", "matched_controls", "control_groups"]
