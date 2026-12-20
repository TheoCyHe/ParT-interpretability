"""B2: output-sensitive directions at L4 (the "active subspace" method of Constantine et al.,
applied to the tagger's score; our own proposal, no published precedent found).

g = ∂score/∂x for each particle's L4 activation x, through ``ParT.head`` (the class blocks,
exactly the full model's score). Matrices per population (top jets, QCD jets, both pooled):
- per-particle, every particle equal weight:  C_p   = Σ_particles g gᵀ / n_particles
- per-particle, every jet equal weight:      C_jeq = Σ_jets (1/n_j) Σ_p g gᵀ / n_jets
- jet-summed:                                C_js  = Σ_jets G Gᵀ / n_jets,  G = Σ_p g
- particle covariance Σ (every particle equal weight), for the natural-scale version
  Σ^{1/2} C Σ^{1/2}, whose eigenvector u maps back to the activation direction Σ^{1/2} u
  (normalized; a pattern-style direction). No matrix inverse is needed.

Bootstrap over jets with Poisson(1) weights (column 0 = the full data, weight 1), accumulated
in the same pass: every matrix above is a weighted sum over jets.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from jetsae.model import top_logit

POPS = ("top", "qcd", "pooled")


def head_gradients(model, act: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor,
                                                                         torch.Tensor]:
    """(g [B, P, d], score [B]): gradient of each jet's score (top-vs-QCD logit) with respect
    to its L4 activations, through the class blocks only. Padded slots get g = 0 (masked)."""
    with torch.enable_grad():
        x = act.detach().clone().requires_grad_(True)
        s = top_logit(model.head(x, mask))
        (g,) = torch.autograd.grad(s.sum(), x)
    return g * mask[..., None], s.detach()


class MomentAccumulator:
    """Accumulates, per population, the four weighted sums above for n_boot + 1 weight vectors
    (index 0 = full data). Sums are float64 on the device; per-batch products in float32."""

    def __init__(self, d: int, n_boot: int, device, seed: int, chunk: int = 16):
        self.d, self.nb, self.device, self.chunk = d, n_boot + 1, device, chunk
        z = lambda: torch.zeros(self.nb, d, d, dtype=torch.float64, device=device)  # noqa: E731
        v = lambda: torch.zeros(self.nb, dtype=torch.float64, device=device)  # noqa: E731
        self.S = {p: {"Cp": z(), "Cjeq": z(), "Cjs": z(), "XX": z(),
                      "X": torch.zeros(self.nb, d, dtype=torch.float64, device=device),
                      "n_tok": v(), "n_jet": v()} for p in POPS}
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def _weights(self, n_jets: int) -> torch.Tensor:
        w = torch.poisson(torch.ones(self.nb, n_jets), generator=self.gen)
        w[0] = 1.0
        return w.to(self.device)

    def _wsum_outer(self, A: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Σ_t w[b, t] a_t a_tᵀ for every b: [nb, d, d] (float64)."""
        out = torch.empty(self.nb, self.d, self.d, dtype=torch.float64, device=self.device)
        for i in range(0, self.nb, self.chunk):
            wb = w[i:i + self.chunk]                                   # [c, T]
            out[i:i + self.chunk] = torch.einsum("ct,ti,tj->cij", wb, A, A).double()
        return out

    @torch.no_grad()
    def add(self, g: torch.Tensor, x: torch.Tensor, jet: torch.Tensor, cls: torch.Tensor,
            n_jets: int, jet_cls: torch.Tensor) -> None:
        """g, x [T, d] for the batch's real tokens; jet [T] the token's jet index in the batch;
        cls [T] token class; jet_cls [n_jets] jet class."""
        w = self._weights(n_jets)                                      # [nb, n_jets]
        counts = torch.zeros(n_jets, device=g.device).index_add_(0, jet, torch.ones_like(
            jet, dtype=torch.float32))
        G = torch.zeros(n_jets, self.d, device=g.device).index_add_(0, jet, g.float())
        for p in POPS:
            tok = torch.ones_like(cls, dtype=torch.bool) if p == "pooled" else cls == (
                1 if p == "top" else 0)
            jm = torch.ones_like(jet_cls, dtype=torch.bool) if p == "pooled" else jet_cls == (
                1 if p == "top" else 0)
            if not tok.any():
                continue
            gt, xt, jt = g[tok].float(), x[tok].float(), jet[tok]
            wt = w[:, jt]                                              # [nb, T']
            s = self.S[p]
            s["Cp"] += self._wsum_outer(gt, wt)
            s["Cjeq"] += self._wsum_outer(gt, wt / counts[jt][None])
            s["XX"] += self._wsum_outer(xt, wt)
            s["X"] += (wt @ xt).double()
            s["n_tok"] += wt.sum(1).double()
            wj = w[:, jm]
            s["Cjs"] += self._wsum_outer(G[jm], wj)
            s["n_jet"] += wj.sum(1).double()

    def matrices(self, pop: str) -> dict[str, np.ndarray]:
        """Normalized matrices [nb, d, d] (numpy float64): Cp, Cjeq, Cjs, Sigma; mean [nb, d]."""
        s = self.S[pop]
        nt = s["n_tok"][:, None, None]
        nj = s["n_jet"][:, None, None]
        mu = s["X"] / s["n_tok"][:, None]
        Sig = s["XX"] / nt - mu[:, :, None] * mu[:, None, :]
        out = {"Cp": s["Cp"] / nt, "Cjeq": s["Cjeq"] / nj, "Cjs": s["Cjs"] / nj,
               "Sigma": Sig, "mean": mu}
        return {k: v.cpu().numpy() for k, v in out.items()}


# ── linear algebra ──────────────────────────────────────────────────────────────────────


def sqrtm_psd(S: np.ndarray) -> np.ndarray:
    lam, V = np.linalg.eigh(np.asarray(S, np.float64))
    return (V * np.sqrt(np.clip(lam, 0, None))) @ V.T


def eig_desc(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lam, V = np.linalg.eigh((M + M.T) / 2)
    o = np.argsort(lam)[::-1]
    V = V[:, o]
    # fix signs: largest-magnitude component positive (bootstrap directions comparable)
    s = np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])
    return lam[o], V * np.where(s == 0, 1, s)


def directions(C: np.ndarray, Sigma: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(eigenvalues desc, activation directions [d, d] as unit columns). Raw: eigenvectors of C.
    Natural scale (Sigma given): eigen of R C R (R = Σ^{1/2}); direction = R u normalized.
    Natural-scale directions are not orthogonal in general."""
    if Sigma is None:
        return eig_desc(C)
    R = sqrtm_psd(Sigma)
    lam, U = eig_desc(R @ C @ R)
    V = R @ U
    V = V / np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-300)
    return lam, V


def n_directions(evals: np.ndarray, frac: float = 0.9, cap: int = 8) -> int:
    """Fewest leading eigenvalues holding ≥ frac of the trace, capped at ``cap`` (≥ 1)."""
    lam = np.clip(np.asarray(evals, np.float64), 0, None)
    c = np.cumsum(lam) / lam.sum()
    return int(min(cap, max(1, int(np.searchsorted(c, frac - 1e-12) + 1))))


def orthonormal(V: np.ndarray) -> np.ndarray:
    U, s, _ = np.linalg.svd(np.asarray(V, np.float64).reshape(V.shape[0], -1), full_matrices=False)
    return U[:, s > 1e-10 * max(s.max(), 1e-300)]


def principal_cosines(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosines of the principal angles between span(A) and span(B) (columns), descending."""
    QA, QB = orthonormal(A), orthonormal(B)
    return np.clip(np.linalg.svd(QA.T @ QB, compute_uv=False), 0, 1)


def share_of_spread(v: np.ndarray, Sigma: np.ndarray) -> float:
    """Share of the spread (trace of Σ) along the span of v's columns."""
    Q = orthonormal(v)
    return float(np.trace(Q.T @ Sigma @ Q) / np.trace(Sigma))


def bootstrap_stability(V_full: np.ndarray, V_boot: Sequence[np.ndarray], k: int) -> dict:
    """Subspace and per-direction stability of the top-k directions over bootstrap fits:
    principal cosines between each bootstrap top-k span and the full one, and for each full
    direction i the |cos| with the bootstrap's i-th direction and the largest |cos| with any of
    the bootstrap's top-k."""
    sub, same, best = [], [], []
    F = V_full[:, :k]
    for Vb in V_boot:
        B = Vb[:, :k]
        sub.append(principal_cosines(F, B))
        cos = np.abs(F.T @ B)
        same.append(np.diag(cos))
        best.append(cos.max(1))
    return {"subspace_cos": np.array(sub), "same_index_cos": np.array(same),
            "best_match_cos": np.array(best)}


__all__ = ["POPS", "head_gradients", "MomentAccumulator", "sqrtm_psd", "eig_desc",
           "directions", "n_directions", "orthonormal", "principal_cosines",
           "share_of_spread", "bootstrap_stability"]
