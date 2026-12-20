"""SAE reproducibility across SAE seeds: which latents recur, and how that depends on frequency.

Two criteria, computed for an SAE A against another seed B (same site, data and recipe):

- **Decoder nearest neighbour** (Braun et al. style): latent i of A matches if some alive
  latent of B has decoder cosine ≥ t (t = 0.7, 0.8, 0.9). Not one-to-one.
- **Paulo & Belrose** (ICLR 2026, arXiv 2501.16615, Sec. 3): two one-to-one Hungarian
  matchings over all latents, one maximizing encoder cosine and one maximizing decoder
  cosine. Latent i is *shared* if it gets the same counterpart in both matchings and both
  cosines are ≥ 0.7. Matching uses all latents (square, as in the paper); fractions are
  reported over A's alive latents.

Per latent, firing frequency (share of held-out rows on which it is active) and activation
energy (Σ z², the latent's share of the reconstructed signal, decoder columns being unit
norm) come from held-out rows. Weighted fractions use these as weights.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from jetsae.sae import TopKSAE

NN_THRESHOLDS = (0.7, 0.8, 0.9)
PB_THRESHOLD = 0.7
FREQ_BINS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
FREQ_LABELS = ("<1e-4", "1e-4–1e-3", "1e-3–1e-2", "1e-2–1e-1", "≥1e-1")


@torch.no_grad()
def latent_stats(sae: TopKSAE, X: torch.Tensor, batch: int = 65536) -> dict[str, np.ndarray]:
    """Firing frequency and activation energy per latent on rows X (raw activations)."""
    n = torch.zeros(sae.n_latents, dtype=torch.float64, device=X.device)
    e = torch.zeros_like(n)
    for a in range(0, len(X), batch):
        z = sae.encode(X[a:a + batch].float())
        n += (z > 0).sum(0).double()
        e += (z.double() ** 2).sum(0)
    return {"freq": (n / len(X)).cpu().numpy(), "energy": e.cpu().numpy()}


def unit_rows(W: np.ndarray) -> np.ndarray:
    return W / np.linalg.norm(W, axis=1, keepdims=True).clip(min=1e-12)


def directions(sae: TopKSAE) -> tuple[np.ndarray, np.ndarray]:
    """(encoder [n, d], decoder [n, d]) unit directions, one row per latent."""
    enc = sae.W_enc.detach().cpu().double().numpy()
    dec = sae.W_dec.detach().cpu().double().numpy().T
    return unit_rows(enc), unit_rows(dec)


def nn_best(dec_a: np.ndarray, dec_b: np.ndarray, alive_b: np.ndarray) -> np.ndarray:
    """Best decoder cosine of each latent of A with any alive latent of B. [n_a]."""
    return (dec_a @ dec_b[alive_b].T).max(axis=1)


def pb_shared(enc_a, dec_a, enc_b, dec_b, threshold: float = PB_THRESHOLD) -> dict:
    """Paulo & Belrose shared latents of A w.r.t. B (all latents, one-to-one)."""
    ce, cd = enc_a @ enc_b.T, dec_a @ dec_b.T
    _, me = linear_sum_assignment(-ce)
    _, md = linear_sum_assignment(-cd)
    i = np.arange(len(enc_a))
    cos_e, cos_d = ce[i, me], cd[i, md]
    shared = (me == md) & (cos_e >= threshold) & (cos_d >= threshold)
    return {"shared": shared, "cos_enc": cos_e, "cos_dec": cos_d, "same_partner": me == md}


def compare(a: dict, b: dict) -> dict[str, np.ndarray]:
    """Per-latent match flags of A against B. a, b: {'enc','dec','alive'}."""
    best = nn_best(a["dec"], b["dec"], b["alive"])
    out = {f"nn{t:g}": best >= t for t in NN_THRESHOLDS}
    out["pb"] = pb_shared(a["enc"], a["dec"], b["enc"], b["dec"])["shared"]
    out["nn_best_cos"] = best
    return out


def weighted(flag: np.ndarray, w: np.ndarray, alive: np.ndarray) -> float:
    w = w[alive]
    return float((flag[alive] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


def freq_bin(freq: np.ndarray) -> np.ndarray:
    return np.digitize(freq, FREQ_BINS[1:-1])


@torch.no_grad()
def activation_corr(sae_a: TopKSAE, sae_b: TopKSAE, ia: np.ndarray, ib: np.ndarray,
                    X: torch.Tensor, batch: int = 32768) -> np.ndarray:
    """Pearson correlation over rows X between latent ia[m] of A and latent ib[m] of B
    (their activations, zeros included). Returns [len(ia)]; NaN if either never fires."""
    ia_t = torch.as_tensor(ia, device=X.device)
    ib_t = torch.as_tensor(ib, device=X.device)
    sa = sb = saa = sbb = sab = 0.0
    for a in range(0, len(X), batch):
        x = X[a:a + batch].float()
        za = sae_a.encode(x)[:, ia_t].double()
        zb = sae_b.encode(x)[:, ib_t].double()
        sa, sb = sa + za.sum(0), sb + zb.sum(0)
        saa, sbb, sab = saa + (za * za).sum(0), sbb + (zb * zb).sum(0), sab + (za * zb).sum(0)
    n = len(X)
    cov = sab / n - (sa / n) * (sb / n)
    va, vb = saa / n - (sa / n) ** 2, sbb / n - (sb / n) ** 2
    r = cov / torch.sqrt(va * vb)
    return torch.where((va > 0) & (vb > 0), r, torch.nan).cpu().numpy()


DEC_COS_RULE = 0.9
ACT_CORR_RULE = 0.7


@torch.no_grad()
def qualifying_latents(sae0: TopKSAE, others: dict, X: torch.Tensor,
                       dec_cos: float = DEC_COS_RULE, act_corr: float = ACT_CORR_RULE):
    """Single-latent rule (docs/DECISIONS.md): a latent of sae0 qualifies if, in EACH other
    SAE, some alive latent has decoder cosine ≥ dec_cos AND activation correlation ≥ act_corr
    with it on rows X. others: {seed: sae}. Returns a pandas DataFrame, one row per alive
    latent of sae0: latent, freq, energy, and per other seed the best partner (highest
    activation correlation among decoder candidates), its cosine and correlation; 'qualifies'.
    """
    import pandas as pd

    st0 = latent_stats(sae0, X)
    _, dec0 = directions(sae0)
    alive0 = np.flatnonzero(st0["freq"] > 0)
    df = pd.DataFrame({"latent": alive0, "freq": st0["freq"][alive0],
                       "energy": st0["energy"][alive0]})
    ok = np.ones(len(alive0), bool)
    for s, sb in others.items():
        aliveb = latent_stats(sb, X)["freq"] > 0
        _, decb = directions(sb)
        C = dec0[alive0] @ decb.T
        C[:, ~aliveb] = -np.inf
        ia, jb = np.nonzero(C >= dec_cos)
        r = activation_corr(sae0, sb, alive0[ia], jb, X) if len(ia) else np.zeros(0)
        best_r = np.full(len(alive0), np.nan)
        partner = np.full(len(alive0), -1)
        cos = np.full(len(alive0), np.nan)
        for m in range(len(ia)):
            i = ia[m]
            if np.isfinite(r[m]) and (np.isnan(best_r[i]) or r[m] > best_r[i]):
                best_r[i], partner[i], cos[i] = r[m], jb[m], C[i, jb[m]]
        df[f"partner_s{s}"], df[f"dec_cos_s{s}"], df[f"act_corr_s{s}"] = partner, cos, best_r
        ok &= np.nan_to_num(best_r, nan=-1.0) >= act_corr
    df["qualifies"] = ok
    return df
