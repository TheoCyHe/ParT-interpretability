"""Splice metrics: how much of the tagger's behaviour survives an SAE in its forward path.

At one site, the activations of every real token (particle sites) or the class token
(Cls sites) are replaced by the SAE's reconstruction, and the rest of the model runs as
usual (``jetsae.forward.run_forward``, the same float32 eval path as the activation cache).
Padded slots are left alone: no real token or class token attends to them.

Reported on part_val (never part_test), against the unspliced model on the same path:
- ΔAUC = AUC(original) - AUC(spliced)                  (positive = the SAE costs AUC)
- ΔCE  = CE(spliced) - CE(original)                     (binary cross-entropy, nats/jet)
- mean |Δlogit| = mean over jets of |logit(spliced) - logit(original)| (top-vs-QCD logit)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from jetsae.forward import predict_logits
from jetsae.model import PARTICLE_SITES, Intervention, ParT
from jetsae.sae import TopKSAE
from jetsae.train import Tensors


def sae_intervention(sae: TopKSAE, site: str) -> Intervention:
    """Replace the site's real-token (or class-token) activations by SAE reconstructions."""
    particle = site in PARTICLE_SITES

    def fn(act: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if not particle:
            return sae.reconstruct(act).to(act.dtype)
        out = act.clone()
        out[mask] = sae.reconstruct(act[mask]).to(act.dtype)
        return out

    return fn


def binary_ce(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(F.binary_cross_entropy_with_logits(
        torch.from_numpy(logits.astype(np.float64)), torch.from_numpy(labels.astype(np.float64))))


def splice_metrics(model: ParT, data: Tensors, site: str, sae: TopKSAE,
                   base_logits: np.ndarray, batch_size: int = 512) -> dict:
    """Metrics for one SAE spliced at one site; base_logits from predict_logits(model, data)."""
    labels = data.label.cpu().numpy()
    with torch.no_grad():
        logits = predict_logits(model, data, batch_size,
                                interventions={site: sae_intervention(sae, site)})
    auc0, auc1 = roc_auc_score(labels, base_logits), roc_auc_score(labels, logits)
    ce0, ce1 = binary_ce(base_logits, labels), binary_ce(logits, labels)
    return {"auc_orig": auc0, "auc_spliced": auc1, "d_auc": auc0 - auc1,
            "ce_orig": ce0, "ce_spliced": ce1, "d_ce": ce1 - ce0,
            "mean_abs_dlogit": float(np.abs(logits - base_logits).mean())}
