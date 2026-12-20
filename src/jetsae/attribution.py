"""B4: latent attribution (gradient × contribution, "attribution patching" of Marks et al.), with
the SAE error and the decoder bias as their own terms, and the edits B4 needs beyond Freeze 3's.

At a particle site with SAE (encoder E, decoder columns d_i, bias b, input scale s), a real
token's activation splits exactly as

    x = Σ_i z_i d_i / s   +   b / s   +   e,        e = x − decode(z)  (the SAE error).

With g = ∂score/∂x, latent i's attribution on a jet is a_i = Σ_tokens z_i (g · d_i) / s; the
error and bias terms are Σ_tokens g · e and Σ_tokens g · b / s; the four add up to
Σ_tokens g · x (checked per batch). First order, switching latent i off changes the score by
−a_i.

Gradients at L0–L4 come from one backward pass: each site's activation gets a zero tensor
added through the model's intervention hook, and the gradient with respect to that tensor is
the gradient with respect to the activation (the graph between sites is kept).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from jetsae.model import top_logit
from jetsae.sae import TopKSAE

PARTICLE_SITES = ("L0", "L1", "L2", "L3", "L4")


def site_gradients(model, feats: torch.Tensor, vecs: torch.Tensor, mask: torch.Tensor,
                   sites: Sequence[str] = PARTICLE_SITES) -> tuple[dict, dict, torch.Tensor]:
    """({site: act [B, P, d]}, {site: g [B, P, d]}, score [B]) for one batch; g is the
    gradient of each jet's score with respect to that site's activation (padding masked)."""
    probes: dict[str, torch.Tensor] = {}

    def hook(site):
        def fn(act, m):
            p = torch.zeros_like(act, requires_grad=True)
            probes[site] = p
            return act + p
        return fn

    with torch.enable_grad():
        logits, acts = model(feats, vecs, mask, interventions={s: hook(s) for s in sites},
                             capture=sites)
        score = top_logit(logits)
        grads = torch.autograd.grad(score.sum(), [probes[s] for s in sites])
    mk = mask[..., None].to(grads[0].dtype)
    return ({s: acts[s].detach() for s in sites}, {s: g * mk for s, g in zip(sites, grads,
                                                                            strict=True)},
            score.detach())


@torch.no_grad()
def token_attribution(sae: TopKSAE, X: torch.Tensor, G: torch.Tensor) -> dict:
    """Per-token terms for real tokens X, G [T, d]: z [T, L] (latent activations), A [T, L]
    (latent attributions z_i g·d_i / s), err [T], bias [T], total [T] (= g·x), and the largest
    |Σ terms − total| relative to the largest sum of |terms| (additivity check)."""
    X, G = X.float(), G.float()
    z = sae.encode(X)
    gd = G @ sae.W_dec / sae.scale                                  # [T, L]
    A = z * gd
    xhat = sae.decode(z)
    err = (G * (X - xhat)).sum(1)
    bias = G @ (sae.b_dec / sae.scale)
    total = (G * X).sum(1)
    resid = (A.sum(1) + err + bias - total).abs().max()
    # relative to the size of the terms, not of the total: at L4 every token's total g·x is 0
    # (the class blocks layer-normalize each particle, so the score is invariant to rescaling it)
    scale = (A.abs().sum(1) + err.abs() + bias.abs()).max().clamp_min(1e-12)
    rel = float(resid / scale)
    return {"z": z, "A": A, "err": err, "bias": bias, "total": total, "additivity": rel}


class AttributionAccumulator:
    """Per site and class: Σ over jets of the jet-summed attribution (signed and absolute), the
    per-firing sums (Σ over tokens where the latent is on, and the count), and the error, bias
    and total terms (signed and absolute, per jet)."""

    def __init__(self, n_latents: dict[str, int]):
        self.L = n_latents
        self.acc = {(s, c): {"sum": np.zeros(n), "abs": np.zeros(n), "fire_sum": np.zeros(n),
                             "fire_n": np.zeros(n), "zsum": np.zeros(n), "n_tok": 0, "n_jet": 0,
                             "err": 0.0, "err_abs": 0.0, "bias": 0.0, "bias_abs": 0.0,
                             "total": 0.0, "total_abs": 0.0}
                    for s, n in n_latents.items() for c in (0, 1)}
        self.max_additivity = {s: 0.0 for s in n_latents}

    @torch.no_grad()
    def add(self, site: str, t: dict, jet: torch.Tensor, n_jets: int, jet_cls: torch.Tensor,
            tok_cls: torch.Tensor) -> torch.Tensor:
        """Adds one batch's token terms; returns the jet-summed attributions [n_jets, L]."""
        self.max_additivity[site] = max(self.max_additivity[site], t["additivity"])
        L = self.L[site]
        Aj = torch.zeros(n_jets, L, device=jet.device).index_add_(0, jet, t["A"])
        per_jet = {k: torch.zeros(n_jets, device=jet.device).index_add_(0, jet, t[k])
                   for k in ("err", "bias", "total")}
        for c in (0, 1):
            a = self.acc[(site, c)]
            jm, tm = jet_cls == c, tok_cls == c
            if not jm.any():
                continue
            a["sum"] += Aj[jm].sum(0).double().cpu().numpy()
            a["abs"] += Aj[jm].abs().sum(0).double().cpu().numpy()
            a["fire_sum"] += t["A"][tm].sum(0).double().cpu().numpy()
            a["fire_n"] += (t["z"][tm] > 0).sum(0).double().cpu().numpy()
            a["zsum"] += t["z"][tm].sum(0).double().cpu().numpy()
            a["n_tok"] += int(tm.sum())
            a["n_jet"] += int(jm.sum())
            for k in ("err", "bias", "total"):
                v = per_jet[k][jm].double()
                a[k] += float(v.sum())
                a[f"{k}_abs"] += float(v.abs().sum())
        return Aj

    def latent_table(self) -> pd.DataFrame:
        rows = []
        for (s, c), a in self.acc.items():
            if a["n_jet"] == 0:
                continue
            nj, nt = a["n_jet"], max(a["n_tok"], 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                pf = np.where(a["fire_n"] > 0, a["fire_sum"] / a["fire_n"], np.nan)
            rows.append(pd.DataFrame({
                "site": s, "class": "top" if c == 1 else "qcd", "latent": np.arange(self.L[s]),
                "mean_attr": a["sum"] / nj, "mean_abs_attr": a["abs"] / nj,
                "attr_per_firing": pf, "rate": a["fire_n"] / nt, "mean_z": a["zsum"] / nt}))
        return pd.concat(rows, ignore_index=True)

    def terms_table(self) -> pd.DataFrame:
        rows = []
        for (s, c), a in self.acc.items():
            if a["n_jet"] == 0:
                continue
            nj = a["n_jet"]
            rows.append({"site": s, "class": "top" if c == 1 else "qcd", "n_jets": nj,
                         "n_tokens": a["n_tok"],
                         "latents_sum_mean": float(a["sum"].sum() / nj),
                         "error_mean": a["err"] / nj, "error_abs_mean": a["err_abs"] / nj,
                         "bias_mean": a["bias"] / nj, "bias_abs_mean": a["bias_abs"] / nj,
                         "total_mean": a["total"] / nj, "total_abs_mean": a["total_abs"] / nj,
                         "max_rel_additivity_error": self.max_additivity[s]})
        return pd.DataFrame(rows)


# ── edits ───────────────────────────────────────────────────────────────────────────────


def sae_mean_delta(sae: TopKSAE, latents: Sequence[int], means: np.ndarray):
    """L4 delta (``jetsae.rq3`` convention): replace the chosen latents' activations by their
    mean activation (mean ablation; SAE error kept, TopK not re-run)."""
    lat = torch.as_tensor(np.asarray(latents, np.int64), device=sae.W_dec.device)
    mu = torch.as_tensor(np.asarray(means, np.float32), device=sae.W_dec.device)[lat]

    def f(X, cls, jet, nj):
        z = sae.encode(X)[:, lat]
        return ((mu - z) @ sae.W_dec[:, lat].T) / sae.scale

    return f


def span_part_delta(sae: TopKSAE, group: Sequence[int], part: str, P: torch.Tensor,
                    center: torch.Tensor | None):
    """L4 delta removing one part of the activation's component in the span S (projector P
    [d, d] onto S): D = −(part − center) P. Parts: 'group' (the group's own contribution),
    'others' (all other latents' contributions), 'error' (the SAE error), 'nongroup'
    (others + error). center None = uncentered. The bias part is constant, so once centered it
    is exactly zero and is not an edit."""
    g = torch.as_tensor(np.asarray(group, np.int64), device=sae.W_dec.device)

    def parts(X):
        z = sae.encode(X)
        grp = (z[:, g] @ sae.W_dec[:, g].T) / sae.scale
        allc = (z @ sae.W_dec.T) / sae.scale
        err = X - (allc + sae.b_dec / sae.scale)
        return {"group": grp, "others": allc - grp, "error": err, "nongroup": allc - grp + err}

    def f(X, cls, jet, nj):
        v = parts(X.float())[part]
        if center is not None:
            v = v - center
        return -(v @ P.T)

    f.parts = parts
    return f


__all__ = ["PARTICLE_SITES", "site_gradients", "token_attribution", "AttributionAccumulator",
           "sae_mean_delta", "span_part_delta"]
