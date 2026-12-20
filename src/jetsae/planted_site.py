"""Planted-feature test on real activations at one particle site (DECISIONS.md, Nov 26,
"positive control reframed; planted-feature test (Theo)").

Three fixed random unit directions u1, u2, u3 (rows of U, [3, d]) are added to the real
activations x (raw units) of a split:
- F1, particle level: x += m·u1 on a random fraction ``f1_frac`` of particles;
- F2, jet level:      x += m·u2 on every particle of a random fraction ``f2_frac`` of jets;
- F3, continuous:     x += c·m·u3 on a random fraction ``f3_frac`` of particles, c ~ U(c_lo, c_hi)
  (the observable is c; 0 where not planted).
- F4, jet level, mass-dependent (optional; DECISIONS.md Nov 27): x += m·u4 on every particle
  of jets chosen with probability sigmoid(a + b·r), r = the jet's mass rank in (0, 1), with
  (a, b) calibrated so a fraction ``f4_frac`` is planted and the rank correlation of the
  planted indicator with mass is about ``f4_target_rho``.
m is the magnitude in raw units. The plan is a deterministic function of (seed, split), so
planted activations are rebuilt on the fly and never cached; F1 and F3 particles are drawn
independently (a particle can carry both). The directions are passed in (``directions``:
random in the full space, or random inside a given span such as the top principal
components, made mutually perpendicular).

Sparse per-particle scores: a latent's activation is 0 on the particles where it is off, so
all its zeros tie. ``token_scores`` ranks only the firing particles and adds the zeros
analytically, giving for every latent, over all n particles:
- Spearman ρ with a property y (pass ``y_ranks``: ranks of y centred to mean 0 and scaled to
  unit norm, ``jetsae.atlas.std_ranks``);
- AUROC for a 0/1 label (Mann–Whitney with average ranks, ties count ½);
- the correlation ratio η over integer groups of particles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import rankdata

from jetsae.analysis_data import INACTIVE

SPLIT_CODE = {"sae_train": 0, "discovery": 1, "validation": 2, "causal": 3}


def directions(d: int, seed: int, n: int = 3, basis: np.ndarray | None = None) -> np.ndarray:
    """n random unit directions [n, d] float64, fixed by seed. Without ``basis``: Gaussian in
    the full space (the first rows do not depend on n). With ``basis`` [m, d] (orthonormal
    rows, e.g. top principal components): random inside its span, made mutually
    perpendicular (QR), so the planted features do not overlap each other."""
    rng = np.random.default_rng([seed, 999])
    if basis is None:
        U = rng.normal(size=(n, d))
        return U / np.linalg.norm(U, axis=1, keepdims=True)
    Q, _ = np.linalg.qr(rng.normal(size=(basis.shape[0], n)))   # [m, n] orthonormal columns
    U = Q.T @ basis
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def top_pcs(X: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Top n principal directions [n, d] (orthonormal rows) of rows X [N, d], and the share
    of total variance along each [n]."""
    C = np.cov(np.asarray(X, np.float64), rowvar=False)
    lam, V = np.linalg.eigh(C)
    o = np.argsort(lam)[::-1]
    return V[:, o[:n]].T, lam[o[:n]] / lam.sum()


def jet_mass(meta, offsets: np.ndarray) -> np.ndarray:
    """Invariant mass of each jet's stored particles from a per-token table with pt, eta, phi,
    E (cache meta, in row order): [n_jets] float64 (GeV)."""
    pt = meta["pt"].to_numpy(np.float64)
    eta, phi = meta["eta"].to_numpy(np.float64), meta["phi"].to_numpy(np.float64)
    four = np.stack([meta["E"].to_numpy(np.float64), pt * np.cos(phi), pt * np.sin(phi),
                     pt * np.sinh(eta)], axis=1)
    s4 = np.add.reduceat(four, np.asarray(offsets[:-1]), axis=0)
    return np.sqrt(np.maximum(s4[:, 0] ** 2 - (s4[:, 1:] ** 2).sum(1), 0.0))


def mass_selection(mass: np.ndarray, frac: float, target_rho: float, seed: int
                   ) -> tuple[np.ndarray, float, float]:
    """Planting probability per jet, sigmoid(a + b·r) with r = mass rank in (0, 1). The slope
    b is chosen on a grid so the expected rank correlation of the 0/1 indicator with mass
    (estimated by simulation with a fixed seed) is nearest target_rho; a makes the mean
    frac. Returns (p [n_jets], b, estimated rho)."""
    from scipy.optimize import brentq
    from scipy.special import expit
    from scipy.stats import spearmanr

    r = (rankdata(mass) - 0.5) / len(mass)
    sim = np.random.default_rng([seed, 4242])
    best = None
    for b in np.linspace(0.0, 30.0, 61):
        a = brentq(lambda a_, b=b: expit(a_ + b * r).mean() - frac, -60, 30)
        p = expit(a + b * r)
        rho = float(np.mean([spearmanr(sim.random(len(r)) < p, r)[0] for _ in range(3)]))
        if best is None or abs(rho - target_rho) < abs(best[2] - target_rho):
            best = (p, float(b), rho)
    return best


@dataclass
class Plan:
    """Where and how strongly each feature is planted in one split."""

    U: np.ndarray          # [3 or 4, d] unit rows (u1, u2, u3[, u4])
    magnitude: float       # m, raw activation units
    f1: np.ndarray         # [n_tokens] bool
    f2_jet: np.ndarray     # [n_jets] bool
    f2: np.ndarray         # [n_tokens] bool (particles of F2 jets)
    c: np.ndarray          # [n_tokens] float32, F3 strength in units of m (0 = not planted)
    f4_jet: np.ndarray | None = None   # [n_jets] bool (F4: mass-dependent jets)
    f4: np.ndarray | None = None       # [n_tokens] bool
    f4_info: dict | None = None        # slope, expected and realized rank correlation

    def shift(self, a: int, b: int) -> np.ndarray:
        """Planted addition for tokens a..b-1: [b − a, d] float32 (raw units)."""
        cols = [self.f1[a:b], self.f2[a:b], self.c[a:b]]
        if self.f4 is not None:
            cols.append(self.f4[a:b])
        w = np.stack(cols, axis=1).astype(np.float64)
        return (self.magnitude * w @ self.U[:len(cols)]).astype(np.float32)


def make_plan(offsets: np.ndarray, d: int, magnitude: float, seed: int, split: str,
              f1_frac: float = 0.02, f2_frac: float = 0.05, f3_frac: float = 0.05,
              c_lo: float = 0.5, c_hi: float = 2.0, U: np.ndarray | None = None,
              mass: np.ndarray | None = None, f4_frac: float | None = None,
              f4_target_rho: float = 0.3) -> Plan:
    """The plan for one split (offsets [n_jets + 1] of its token rows). U: the planted
    directions (default ``directions(d, seed)``). F4 is planted when f4_frac is given and
    needs the jets' masses [n_jets]; its draws come after F1–F3's, which are unchanged."""
    rng = np.random.default_rng([seed, SPLIT_CODE[split]])
    n_tok, n_jets = int(offsets[-1]), len(offsets) - 1
    f1 = rng.random(n_tok) < f1_frac
    f2_jet = rng.random(n_jets) < f2_frac
    f3 = rng.random(n_tok) < f3_frac
    c = np.where(f3, rng.uniform(c_lo, c_hi, n_tok), 0.0).astype(np.float32)
    U = directions(d, seed) if U is None else np.asarray(U, np.float64)
    plan = Plan(U, float(magnitude), f1, f2_jet, np.repeat(f2_jet, np.diff(offsets)), c)
    if f4_frac is not None:
        from scipy.stats import spearmanr

        if mass is None or U.shape[0] < 4:
            raise ValueError("F4 needs the jets' masses and a fourth direction")
        p, b, rho_est = mass_selection(mass, f4_frac, f4_target_rho, seed)
        plan.f4_jet = rng.random(n_jets) < p
        plan.f4 = np.repeat(plan.f4_jet, np.diff(offsets))
        plan.f4_info = {"slope": b, "rho_expected": rho_est,
                        "rho_realized": float(spearmanr(plan.f4_jet, mass)[0]),
                        "share": float(plan.f4_jet.mean())}
    return plan


@torch.no_grad()
def plant_(X: torch.Tensor, plan: Plan, chunk: int = 1 << 20) -> torch.Tensor:
    """Add the plan to X [n_tokens, d] (raw activations, any float dtype, any device) in place,
    chunk by chunk (the sum is formed in float32, then stored in X's dtype). Returns X."""
    for a in range(0, X.shape[0], chunk):
        b = min(a + chunk, X.shape[0])
        s = torch.from_numpy(plan.shift(a, b)).to(X.device)
        X[a:b] = (X[a:b].float() + s).to(X.dtype)
    return X


@torch.no_grad()
def encode_device(sae, X, device, batch: int = 262144) -> tuple[np.ndarray, np.ndarray]:
    """Top-k codes (export format: idx uint16, val float16, INACTIVE where off) of raw
    activations X [n, d] (numpy or tensor), encoded on ``device``."""
    sae = sae.to(device)
    n = X.shape[0]
    idx = np.empty((n, sae.k), np.uint16)
    val = np.empty((n, sae.k), np.float16)
    for a in range(0, n, batch):
        xb = X[a:a + batch]
        xb = xb if isinstance(xb, torch.Tensor) else torch.from_numpy(np.asarray(xb))
        top = torch.topk(sae.encode(xb.to(device).float()), sae.k, dim=-1)
        i = top.indices.cpu().numpy().astype(np.uint16)
        v = top.values.cpu().numpy()
        i[v <= 0] = INACTIVE
        idx[a:a + batch], val[a:a + batch] = i, np.maximum(v, 0).astype(np.float16)
    return idx, val


def by_latent(idx: np.ndarray, val: np.ndarray, n_latents: int
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Firing entries grouped by latent: (rows, values, starts [n_latents + 1]); latent j
    fires on rows[starts[j]:starts[j+1]] with those values."""
    k = idx.shape[1]
    flat = idx.reshape(-1)
    v = val.reshape(-1).astype(np.float64)
    live = (flat != INACTIVE) & (v > 0)
    lat = flat[live].astype(np.int64)
    rows = np.repeat(np.arange(len(idx), dtype=np.int64), k)[live]
    o = np.argsort(lat, kind="stable")
    return rows[o], v[live][o], np.searchsorted(lat[o], np.arange(n_latents + 1))


def token_scores(grouped, n: int, y_ranks: np.ndarray | None = None,
                 label: np.ndarray | None = None, groups: np.ndarray | None = None
                 ) -> dict[str, np.ndarray]:
    """Per-latent scores over all n particles (zeros included) from ``by_latent`` output:
    'rho' (signed Spearman with y; y_ranks centred, unit norm), 'auc' (AUROC for label),
    'eta' (correlation ratio over integer groups). Latents that never fire score 0 (auc 0.5).
    Returns {name: [n_latents]}."""
    rows, vals, starts = grouped
    L = len(starts) - 1
    out = {}
    mu = (n + 1) / 2
    if y_ranks is not None:
        out["rho"] = np.zeros(L)
    if label is not None:
        label = np.asarray(label, bool)
        n1 = int(label.sum())
        n0l = n - n1
        out["auc"] = np.full(L, 0.5)
    if groups is not None:
        groups = np.asarray(groups, np.int64)
        ng = np.bincount(groups).astype(np.float64)
        out["eta"] = np.zeros(L)
    for j in range(L):
        r, x = rows[starts[j]:starts[j + 1]], vals[starts[j]:starts[j + 1]]
        m = len(r)
        if m == 0:
            continue
        n0 = n - m
        a0 = (n0 + 1) / 2                     # average rank of the tied zeros
        rf = n0 + rankdata(x)                 # ranks of the firing particles
        if y_ranks is not None:
            yr = y_ranks[r]
            num = (a0 - mu) * (-yr.sum()) + ((rf - mu) * yr).sum()
            den = np.sqrt(n0 * (a0 - mu) ** 2 + ((rf - mu) ** 2).sum())
            out["rho"][j] = num / den if den > 0 else 0.0
        if label is not None and 0 < n1 < n:
            lp = label[r]
            s_pos = a0 * (n1 - lp.sum()) + rf[lp].sum()
            out["auc"][j] = (s_pos - n1 * (n1 + 1) / 2) / (n1 * n0l)
        if groups is not None:
            T, SS = x.sum(), (x * x).sum()
            ss_tot = SS - T * T / n
            gs = np.bincount(groups[r], weights=x, minlength=len(ng))
            ss_bet = (gs[ng > 0] ** 2 / ng[ng > 0]).sum() - T * T / n
            out["eta"][j] = np.sqrt(np.clip(ss_bet / ss_tot, 0, 1)) if ss_tot > 0 else 0.0
    return out


def decile_groups(c: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Group 0 = c == 0; groups 1..n_bins = equal-count bins of the nonzero c. [n] int64."""
    g = np.zeros(len(c), np.int64)
    nz = np.flatnonzero(c != 0)
    g[nz] = 1 + np.minimum((rankdata(c[nz], method="ordinal") - 1).astype(np.int64)
                           * n_bins // len(nz), n_bins - 1)
    return g


def decoder_cosines(W_dec: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Cosine of each planted direction (rows of U [f, d]) with each decoder column
    (W_dec [d, n_latents]): [f, n_latents]."""
    D = np.asarray(W_dec, np.float64)
    D = D / np.linalg.norm(D, axis=0, keepdims=True)
    return np.asarray(U, np.float64) @ D


__all__ = ["SPLIT_CODE", "directions", "top_pcs", "jet_mass", "mass_selection", "Plan",
           "make_plan", "plant_", "encode_device",
           "by_latent", "token_scores", "decile_groups", "decoder_cosines"]
