"""RQ3 pilot machinery (DECISIONS.md Nov 26 item 3; Nov 28 "RQ3 pilot design"): edits of the
L4 particle activations, size-matched random edits, outcomes and manipulation-check probes.
Built and debugged on ``discovery``; ``causal`` stays locked by ``jetsae.guard``.

Every L4 edit is a *delta function* on the real tokens of one batch,

    delta(X [n, d], cls [n], jet [n], n_jets) -> D [n, d],      edited X' = X + D,

with ``cls`` the token's jet label (1 = top) and ``jet`` its jet's index within the batch. The
edited activations go through the class blocks only (``ParT.head``), since nothing after L4
sees the input particles again.

Edits:
- SAE switch-off: D = −Σ_i f_i(x) d_i / s over the chosen latents (the SAE error is kept and
  TopK is not re-run): the same edit as ``jetsae.ablation.edit_intervention(..., "zero")``.
- Affine erasure: D = −(X − μ) Pᵀ. LEACE: P = W⁺ P_WC W (``rq3_inputs.leace_matrix``);
  orthogonal removal of a span with orthonormal basis B: P = B Bᵀ. ``stats`` maps a class
  (0, 1) to (P, μ) for class-specific statistics, or ``None`` to one (P, μ) for every jet.
- Size-matched random edit: the delta of a random eraser, rescaled per jet so that the jet's
  total squared change Σ_tokens ‖D‖² equals the target edit's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor

from jetsae.rq3_inputs import leace_matrix
from jetsae.sae import TopKSAE

DeltaFn = Callable[[Tensor, Tensor, Tensor, int], Tensor]


# ── edits ───────────────────────────────────────────────────────────────────────────────


def sae_delta(sae: TopKSAE, latents: Sequence[int]) -> DeltaFn:
    """Subtract the chosen latents' contributions f_i(x) d_i (raw units); SAE error kept."""
    lat = torch.as_tensor(np.asarray(latents, np.int64), device=sae.W_dec.device)

    def f(X, cls, jet, nj):
        z = sae.encode(X)[:, lat]
        return -(z @ sae.W_dec[:, lat].T) / sae.scale

    return f


def affine_delta(stats: Mapping, device) -> DeltaFn:
    """D = −(X − μ) Pᵀ with (P, μ) per class (keys 0, 1) or for all jets (key None)."""
    t = {k: (torch.as_tensor(P, dtype=torch.float32, device=device),
             torch.as_tensor(mu, dtype=torch.float32, device=device))
         for k, (P, mu) in stats.items()}

    def f(X, cls, jet, nj):
        if None in t:
            P, mu = t[None]
            return -(X - mu) @ P.T
        D = torch.zeros_like(X)
        for c, (P, mu) in t.items():
            s = cls == c
            D[s] = -(X[s] - mu) @ P.T
        return D

    return f


def matched_delta(target: DeltaFn, rand: DeltaFn) -> DeltaFn:
    """``rand``'s delta rescaled per jet to the target delta's size (sum over the jet's tokens
    of the squared change). Jets the target leaves unchanged stay unchanged."""

    def f(X, cls, jet, nj):
        dt, dr = target(X, cls, jet, nj), rand(X, cls, jet, nj)
        nt = torch.zeros(nj, device=X.device, dtype=X.dtype).index_add_(0, jet, (dt ** 2).sum(1))
        nr = torch.zeros(nj, device=X.device, dtype=X.dtype).index_add_(0, jet, (dr ** 2).sum(1))
        k = torch.where(nr > 0, torch.sqrt(nt / nr.clamp_min(1e-30)), torch.zeros_like(nr))
        return dr * k[jet][:, None]

    return f


def whitened_random_eraser(S: np.ndarray, h: np.ndarray) -> np.ndarray:
    """LEACE matrix that erases the random linear functional whose whitened direction is the
    unit vector h (Σ^{1/2} h as cross-covariance): a rank-1 oblique projection shaped like a
    real LEACE edit, in a random direction."""
    lam, V = np.linalg.eigh(np.asarray(S, np.float64))
    lam = np.clip(lam, 1e-8 * lam.max(), None)
    return leace_matrix(S, (V * np.sqrt(lam)) @ V.T @ h)


def unit_sphere(d: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


def haar_basis(d: int, r: int, rng: np.random.Generator) -> np.ndarray:
    """Orthonormal basis [d, r] of a uniformly random r-dimensional subspace."""
    q, rr = np.linalg.qr(rng.standard_normal((d, r)))
    return q * np.sign(np.diag(rr))


def residual_cross(arrays: Mapping, pop: str, prop: str, given: Sequence[str],
                   corr: np.ndarray, target: str = "z") -> np.ndarray:
    """Particle-level cross-covariance of the activation with prop's residual after a linear
    regression on ``given`` (all standardized within pop):
        Cov(x, z_p − Σ_k β_k z_k) = c_p − Σ_k β_k c_k,   β = R_gg⁻¹ r_gp,
    with corr = the jet-level correlation matrix of [prop, *given] within pop."""
    corr = np.asarray(corr, np.float64)
    beta = np.linalg.solve(corr[1:, 1:], corr[1:, 0])
    c = arrays[f"{pop}__{prop}__{target}__particle_cross"].astype(np.float64).copy()
    for b, g in zip(beta, given, strict=True):
        c -= b * arrays[f"{pop}__{g}__{target}__particle_cross"].astype(np.float64)
    return c


def ridge_direction(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Unit direction in raw feature space of ridge on standardized X (part B's dense probe;
    as ``scripts/probe_variance.py:probe_direction`` with a fixed penalty)."""
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 0
    Xs = (X[:, keep] - mu[keep]) / sd[keep]
    coef = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (y - y.mean()))
    w = np.zeros(X.shape[1])
    w[keep] = coef / sd[keep]
    return w / np.linalg.norm(w)


def normal_scores(v: np.ndarray) -> np.ndarray:
    from scipy.stats import norm

    return norm.ppf((rankdata(v) - 0.5) / len(v))


# ── outcomes ────────────────────────────────────────────────────────────────────────────


def spearman_with_ranks(x: np.ndarray, y_rank: np.ndarray) -> float:
    """Spearman correlation of x with a variable already given as (average) ranks."""
    xr = rankdata(x)
    return float(np.corrcoef(xr, y_rank)[0, 1])


def percentile_of(target: float, controls: np.ndarray) -> float:
    """Share of controls below the target, in % (ties count half)."""
    c = np.asarray(controls, np.float64)
    c = c[np.isfinite(c)]
    if len(c) == 0 or not np.isfinite(target):
        return float("nan")
    return float(100.0 * ((c < target).mean() + 0.5 * (c == target).mean()))


# ── manipulation-check probes ───────────────────────────────────────────────────────────


def r2_score(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def ridge_r2(Xtr, ytr, Xte, yte, alpha: float = 1.0) -> float:
    """Held-out R² of ridge on standardized features (train statistics)."""
    Xtr, Xte = np.asarray(Xtr, np.float64), np.asarray(Xte, np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    coef = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ym))
    return r2_score(yte, B @ coef + ym)


def mlp_r2(Xtr, ytr, Xte, yte, hidden: int = 64, epochs: int = 40, lr: float = 1e-3,
           batch: int = 256, seed: int = 0, device="cpu") -> float:
    """Held-out R² of a small MLP (2 hidden ReLU layers), early-stopped on 20% of the
    training rows. Inputs standardized with training statistics."""
    g = np.random.default_rng(seed)
    torch.manual_seed(seed)
    Xtr, Xte = np.asarray(Xtr, np.float32), np.asarray(Xte, np.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    ym, ys = float(ytr.mean()), float(ytr.std())
    perm = g.permutation(len(Xtr))
    nv = len(Xtr) // 5
    va, fi = perm[:nv], perm[nv:]
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    Xf, yf = T((Xtr[fi] - mu) / sd), T((ytr[fi] - ym) / ys)
    Xv, yv = T((Xtr[va] - mu) / sd), T((ytr[va] - ym) / ys)
    d = Xtr.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, 1)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state = np.inf, None
    for _ in range(epochs):
        net.train()
        order = torch.as_tensor(g.permutation(len(fi)), device=device)
        for i in range(0, len(fi), batch):
            b = order[i:i + batch]
            loss = ((net(Xf[b])[:, 0] - yf[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(Xv)[:, 0] - yv) ** 2).mean())
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.no_grad():
        pred = net(T((Xte - mu) / sd))[:, 0].cpu().numpy() * ys + ym
    return r2_score(np.asarray(yte, np.float64), pred.astype(np.float64))


__all__ = ["DeltaFn", "sae_delta", "affine_delta", "matched_delta", "whitened_random_eraser",
           "unit_sphere", "haar_basis", "residual_cross", "ridge_direction", "normal_scores",
           "spearman_with_ranks", "percentile_of", "r2_score", "ridge_r2", "mlp_r2"]
