"""Jet-substructure observables (the PLAN.md list; definitions fixed in docs/DECISIONS.md).

All observables use every constituent of the jet (not only the 128 the model sees), sorted
by p_T, descending. Angles are in rapidity y and azimuth φ: ΔR_ij² = Δy² + Δφ², Δφ wrapped
to [-π, π]. Momenta in GeV.

Jet level (one row per jet):
- ``mass``          invariant mass of the summed constituent four-momenta.
- ``multiplicity``  number of constituents.
- ``lead_pt_frac``  p_T of the leading constituent / p_T of the jet (summed four-momentum).
- ``jet_pt``        p_T of the jet; a nuisance variable, not a target.
- ``C1_b{β}, C2_b{β}, D2_b{β}`` for β = 1, 2 (Larkoski, Salam & Thaler, arXiv 1305.0007;
  Larkoski, Moult & Neill, arXiv 1409.6298), with ECF(0) = 1,
  ECF(1) = Σ p_T,i, ECF(2) = Σ_{i<j} p_T,i p_T,j ΔR_ij^β,
  ECF(3) = Σ_{i<j<k} p_T,i p_T,j p_T,k (ΔR_ij ΔR_ik ΔR_jk)^β, and
  C1 = ECF(2)/ECF(1)², C2 = ECF(3) ECF(1)/ECF(2)², D2 = ECF(3) ECF(1)³/ECF(2)³.
- ``C3_b{β}`` = ECF(4) ECF(2)/ECF(3)² on the leading 50 constituents (as Rai & Ganguly,
  arXiv 2605.09881, Sec. 7.2), ECF(4) the product of all six pairwise ΔR^β.
- ``N3_b{β}`` = ₂e₄/(₁e₃)² on the leading 40 constituents (Moult, Necib & Thaler,
  arXiv 1609.07483), where ᵥeₙ = Σ_{n-tuples} z_i… × (product of the v smallest pairwise
  ΔR^β in the tuple) and z_i = p_T,i / p_T,J with p_T,J the scalar sum over all
  constituents. (N3 is not scale invariant in z, so the normalization matters; we use the
  whole jet's Σ p_T, the standard definition. Rai & Ganguly do not say.)
- ``tau1, tau2, tau3`` N-subjettiness with β = 1, R₀ = 0.8 (Thaler & Van Tilburg,
  arXiv 1011.2268): τ_N = Σ_k p_T,k min_j ΔR(k, n_j) / Σ_k p_T,k R₀. Axes n_j: exclusive
  k_T reclustering of the constituents (d_ij = min(p_T,i², p_T,j²) ΔR_ij², no beam
  distance) down to N pseudojets with winner-take-all p_T recombination (p_T adds; the
  direction is the harder input's), i.e. FastJet contrib's WTA_KT_Axes.
  ``tau21`` = τ2/τ1, ``tau32`` = τ3/τ2.

Token level (one row per constituent among the leading 128, keyed by jet_id and p_T rank,
the same rows as the activation cache):
- ``subjet3``  index of the constituent's subjet when the jet is reclustered with exclusive
  k_T (standard E-scheme four-vector recombination) into exactly 3 subjets, subjets ordered
  by p_T (0 = hardest). -1 if the jet has fewer than 3 constituents.
- ``w_pair``   True if the constituent is in one of the two subjets whose combined
  invariant mass is closest to 80.4 GeV (the W-candidate pair).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import awkward as ak
import numba as nb
import numpy as np
import pandas as pd

from jetsae import paths
from jetsae.data import FILE_NAMES, read_rows

W_MASS = 80.4
R0 = 0.8
C3_MAX = 50
N3_MAX = 40
MAX_TOKENS = 128
BETAS = (1.0, 2.0)
JET_COLUMNS = (
    "jet_id", "label", "jet_pt", "mass", "multiplicity", "lead_pt_frac",
    "C1_b1", "C2_b1", "D2_b1", "C1_b2", "C2_b2", "D2_b2", "C3_b1", "C3_b2", "N3_b1", "N3_b2",
    "tau1", "tau2", "tau3", "tau21", "tau32",
)
TARGETS = tuple(c for c in JET_COLUMNS if c not in ("jet_id", "label", "jet_pt"))


@dataclass
class Constituents:
    """Flat constituents of n jets, p_T-sorted within each jet.

    offsets [n+1] int64; px, py, pz, E, pt, y, phi [n_const] float64; label, jet_id [n].
    """

    offsets: np.ndarray
    px: np.ndarray
    py: np.ndarray
    pz: np.ndarray
    E: np.ndarray
    label: np.ndarray
    jet_id: np.ndarray

    def __post_init__(self):
        self.pt = np.hypot(self.px, self.py)
        self.y = rapidity(self.E, self.pz)
        self.phi = np.arctan2(self.py, self.px)

    def __len__(self) -> int:
        return len(self.offsets) - 1


def rapidity(E: np.ndarray, pz: np.ndarray) -> np.ndarray:
    return 0.5 * np.log(np.maximum(E + pz, 1e-300) / np.maximum(E - pz, 1e-300))


def constituents_from_lists(jets: list[np.ndarray], label=None, jet_id=None) -> Constituents:
    """Build Constituents from a list of [n_i, 4] (px, py, pz, E) arrays (sorted here)."""
    parts, counts = [], []
    for j in jets:
        j = np.asarray(j, np.float64).reshape(-1, 4)
        parts.append(j[np.argsort(-np.hypot(j[:, 0], j[:, 1]), kind="stable")])
        counts.append(len(j))
    flat = np.concatenate(parts) if parts else np.zeros((0, 4))
    n = len(jets)
    return Constituents(np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                        flat[:, 0], flat[:, 1], flat[:, 2], flat[:, 3],
                        np.zeros(n, np.int64) if label is None else np.asarray(label),
                        np.arange(n, dtype=np.int64) if jet_id is None else np.asarray(jet_id))


def load_constituents(split: dict, n_jets: int | None = None,
                      exclusions: Collection[int] | None = None,
                      raw_dir: str | Path | None = None) -> Constituents:
    """All constituents of a split ({file, start, stop}), p_T-sorted, duplicates excluded."""
    raw_dir = Path(raw_dir) if raw_dir is not None else paths.raw_dir()
    start, stop = split["start"], split["stop"]
    if n_jets is not None:
        stop = min(stop, start + n_jets)
    t = read_rows(raw_dir / FILE_NAMES[split["file"]], start, stop,
                  ["part_px", "part_py", "part_pz", "part_energy", "label"])
    a = ak.from_arrow(t)
    jet_id = paths.jet_id(split["file"], start) + np.arange(len(a), dtype=np.int64)
    if exclusions:
        keep = ~np.isin(jet_id, np.fromiter(exclusions, np.int64))
        a, jet_id = a[keep], jet_id[keep]
    order = ak.argsort(np.hypot(a["part_px"], a["part_py"]), axis=1, ascending=False,
                       stable=True)
    flat = {c: ak.to_numpy(ak.flatten(a[c][order])).astype(np.float64)
            for c in ("part_px", "part_py", "part_pz", "part_energy")}
    counts = ak.to_numpy(ak.num(a["part_px"], axis=1))
    return Constituents(np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                        flat["part_px"], flat["part_py"], flat["part_pz"],
                        flat["part_energy"], ak.to_numpy(a["label"]).astype(np.int64), jet_id)


# ── numba kernels ─────────────────────────────────────────────────────────────────────


@nb.njit(cache=True)
def _dr(y1, p1, y2, p2):
    dphi = abs(p1 - p2)
    if dphi > np.pi:
        dphi = 2 * np.pi - dphi
    return np.sqrt((y1 - y2) ** 2 + dphi**2)


@nb.njit(cache=True)
def _dr_matrix(y, phi, beta, n):
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            v = _dr(y[i], phi[i], y[j], phi[j]) ** beta
            m[i, j] = v
            m[j, i] = v
    return m


@nb.njit(cache=True)
def _ecf123(pt, D, n):
    e1, e2, e3 = 0.0, 0.0, 0.0
    for i in range(n):
        e1 += pt[i]
        for j in range(i + 1, n):
            pij = pt[i] * pt[j]
            e2 += pij * D[i, j]
            for k in range(j + 1, n):
                e3 += pij * pt[k] * D[i, j] * D[i, k] * D[j, k]
    return e1, e2, e3


@nb.njit(cache=True)
def _ecf4(pt, D, n):
    e4 = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a = pt[i] * pt[j] * pt[k] * D[i, j] * D[i, k] * D[j, k]
                for m in range(k + 1, n):
                    e4 += a * pt[m] * D[i, m] * D[j, m] * D[k, m]
    return e4


@nb.njit(cache=True, inline="always")
def _prod2min(a0, a1, a2, a3, a4, a5):
    """Product of the two smallest of six values (no allocation)."""
    m1, m2 = np.inf, np.inf
    for v in (a0, a1, a2, a3, a4, a5):
        if v < m1:
            m2 = m1
            m1 = v
        elif v < m2:
            m2 = v
    return m1 * m2


@nb.njit(cache=True)
def _n3_parts(z, D, n):
    """(₂e₄, ₁e₃) over the first n entries: product of the 2 smallest of 6 angles / the
    smallest of 3."""
    e4, e3 = 0.0, 0.0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                zz = z[i] * z[j] * z[k]
                e3 += zz * min(D[i, j], D[i, k], D[j, k])
                for m in range(k + 1, n):
                    e4 += zz * z[m] * _prod2min(D[i, j], D[i, k], D[i, m], D[j, k],
                                                D[j, m], D[k, m])
    return e4, e3


@nb.njit(cache=True)
def _kt_cluster(px, py, pz, E, wta, n_min, rec_px, rec_py, rec_pz, rec_E, rec_y, rec_phi,
                rec_pt, labels3):
    """Exclusive k_T reclustering of one jet down to n_min pseudojets.

    wta: winner-take-all p_T recombination (else E-scheme). Records, for N = 1, 2, 3
    (row N-1 of rec_*), the remaining pseudojets' kinematics (slots 0..N-1, by p_T), and in
    labels3 each constituent's pseudojet index (by p_T) when 3 remain.
    """
    n = len(px)
    cpx, cpy, cpz, cE = px.copy(), py.copy(), pz.copy(), E.copy()
    pt = np.hypot(px, py)
    y = np.empty(n)
    phi = np.empty(n)
    for i in range(n):
        y[i] = 0.5 * np.log(max(E[i] + pz[i], 1e-300) / max(E[i] - pz[i], 1e-300))
        phi[i] = np.arctan2(py[i], px[i])
    owner = np.arange(n)
    active = np.ones(n, np.bool_)
    n_act = n
    while True:
        if n_act <= 3:
            idx = np.empty(n_act, np.int64)
            c = 0
            for i in range(n):
                if active[i]:
                    idx[c] = i
                    c += 1
            order = idx[np.argsort(-pt[idx], kind="mergesort")]
            r = n_act - 1
            for s in range(n_act):
                q = order[s]
                rec_px[r, s], rec_py[r, s] = cpx[q], cpy[q]
                rec_pz[r, s], rec_E[r, s] = cpz[q], cE[q]
                rec_y[r, s], rec_phi[r, s], rec_pt[r, s] = y[q], phi[q], pt[q]
            if n_act == 3:
                for i in range(n):
                    for s in range(3):
                        if owner[i] == order[s]:
                            labels3[i] = s
        if n_act <= n_min:
            break
        best, bi, bj = np.inf, -1, -1
        for i in range(n):
            if not active[i]:
                continue
            for j in range(i + 1, n):
                if not active[j]:
                    continue
                d = min(pt[i] ** 2, pt[j] ** 2) * _dr(y[i], phi[i], y[j], phi[j]) ** 2
                if d < best:
                    best, bi, bj = d, i, j
        # merge bj into bi
        if wta:
            hard = bi if pt[bi] ** 2 >= pt[bj] ** 2 else bj
            y[bi], phi[bi] = y[hard], phi[hard]
            pt[bi] = pt[bi] + pt[bj]
            cpx[bi], cpy[bi] = pt[bi] * np.cos(phi[bi]), pt[bi] * np.sin(phi[bi])
            cpz[bi], cE[bi] = pt[bi] * np.sinh(y[bi]), pt[bi] * np.cosh(y[bi])
        else:
            cpx[bi] += cpx[bj]
            cpy[bi] += cpy[bj]
            cpz[bi] += cpz[bj]
            cE[bi] += cE[bj]
            pt[bi] = np.hypot(cpx[bi], cpy[bi])
            y[bi] = 0.5 * np.log(max(cE[bi] + cpz[bi], 1e-300) / max(cE[bi] - cpz[bi], 1e-300))
            phi[bi] = np.arctan2(cpy[bi], cpx[bi])
        active[bj] = False
        for i in range(n):
            if owner[i] == bj:
                owner[i] = bi
        n_act -= 1


@nb.njit(parallel=True, cache=True)
def _jet_kernel(offsets, px, py, pz, E, pt, y, phi, out):
    """Fill out[n_jets, 19] with every jet-level observable except jet_id and label."""
    n_jets = len(offsets) - 1
    for jj in nb.prange(n_jets):
        a, b = offsets[jj], offsets[jj + 1]
        n = b - a
        jpx, jpy, jpz, jE = px[a:b].sum(), py[a:b].sum(), pz[a:b].sum(), E[a:b].sum()
        jpt = np.hypot(jpx, jpy)
        out[jj, 0] = jpt
        out[jj, 1] = np.sqrt(max(jE**2 - jpx**2 - jpy**2 - jpz**2, 0.0))
        out[jj, 2] = n
        out[jj, 3] = pt[a] / jpt if n > 0 else np.nan
        ptj, yj, phij = pt[a:b], y[a:b], phi[a:b]
        sum_pt = ptj.sum()
        col = 4
        for bi in range(2):
            beta = 1.0 + bi
            D = _dr_matrix(yj, phij, beta, n)
            e1, e2, e3 = _ecf123(ptj, D, n)
            out[jj, col] = e2 / e1**2
            out[jj, col + 1] = e3 * e1 / e2**2 if e2 > 0 else np.nan
            out[jj, col + 2] = e3 * e1**3 / e2**3 if e2 > 0 else np.nan
            col += 3
        for bi in range(2):
            beta = 1.0 + bi
            nc = min(n, 50)
            D = _dr_matrix(yj, phij, beta, nc)
            _, e2, e3 = _ecf123(ptj, D, nc)
            e4 = _ecf4(ptj, D, nc)
            out[jj, 10 + bi] = e4 * e2 / e3**2 if e3 > 0 else np.nan
            nn = min(n, 40)
            z = ptj[:nn] / sum_pt
            f4, f3 = _n3_parts(z, D, nn)
            out[jj, 12 + bi] = f4 / f3**2 if f3 > 0 else np.nan
        # N-subjettiness, WTA k_T axes
        rp = np.zeros((3, 3))
        ry, rphi, rpt = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
        lab = np.full(n, -1, np.int64)
        _kt_cluster(px[a:b], py[a:b], pz[a:b], E[a:b], True, 1, rp.copy(), rp.copy(),
                    rp.copy(), rp.copy(), ry, rphi, rpt, lab)
        d0 = sum_pt * 0.8
        for N in range(1, 4):
            if n <= N:
                out[jj, 13 + N] = 0.0
                continue
            t = 0.0
            for k in range(n):
                dmin = np.inf
                for s in range(N):
                    dd = _dr(yj[k], phij[k], ry[N - 1, s], rphi[N - 1, s])
                    if dd < dmin:
                        dmin = dd
                t += ptj[k] * dmin
            out[jj, 13 + N] = t / d0
        out[jj, 17] = out[jj, 15] / out[jj, 14] if out[jj, 14] > 0 else np.nan
        out[jj, 18] = out[jj, 16] / out[jj, 15] if out[jj, 15] > 0 else np.nan


@nb.njit(parallel=True, cache=True)
def _token_kernel(offsets, px, py, pz, E, w_mass, subjet, wpair, wmass_out):
    """E-scheme exclusive-k_T 3-subjet labels and W-candidate pair flags per constituent."""
    n_jets = len(offsets) - 1
    for jj in nb.prange(n_jets):
        a, b = offsets[jj], offsets[jj + 1]
        n = b - a
        if n < 3:
            for i in range(a, b):
                subjet[i] = -1
                wpair[i] = False
            wmass_out[jj] = np.nan
            continue
        r = np.zeros((3, 3))
        rpx, rpy, rpz, rE = r.copy(), r.copy(), r.copy(), r.copy()
        lab = np.full(n, -1, np.int64)
        _kt_cluster(px[a:b], py[a:b], pz[a:b], E[a:b], False, 3, rpx, rpy, rpz, rE,
                    r.copy(), r.copy(), r.copy(), lab)
        best, s1, s2 = np.inf, -1, -1
        for p in range(3):
            for q in range(p + 1, 3):
                m2 = ((rE[2, p] + rE[2, q]) ** 2 - (rpx[2, p] + rpx[2, q]) ** 2
                      - (rpy[2, p] + rpy[2, q]) ** 2 - (rpz[2, p] + rpz[2, q]) ** 2)
                m = np.sqrt(max(m2, 0.0))
                if abs(m - w_mass) < best:
                    best, s1, s2 = abs(m - w_mass), p, q
                    wmass_out[jj] = m
        for i in range(n):
            subjet[a + i] = lab[i]
            wpair[a + i] = lab[i] == s1 or lab[i] == s2


# ── public API ────────────────────────────────────────────────────────────────────────


def jet_observables(c: Constituents) -> pd.DataFrame:
    """One row per jet with JET_COLUMNS."""
    out = np.full((len(c), 19), np.nan)
    _jet_kernel(c.offsets, c.px, c.py, c.pz, c.E, c.pt, c.y, c.phi, out)
    df = pd.DataFrame(out, columns=JET_COLUMNS[2:])
    df.insert(0, "label", c.label)
    df.insert(0, "jet_id", c.jet_id)
    df["multiplicity"] = df["multiplicity"].astype(np.int32)
    return df


def token_observables(c: Constituents, max_tokens: int = MAX_TOKENS
                      ) -> tuple[pd.DataFrame, np.ndarray]:
    """(per-token table for the leading max_tokens constituents: jet_id, rank, subjet3,
    w_pair; W-candidate mass per jet [n_jets], for sanity plots only)."""
    n_const = len(c.px)
    subjet = np.full(n_const, -1, np.int64)
    wpair = np.zeros(n_const, np.bool_)
    wmass = np.full(len(c), np.nan)
    _token_kernel(c.offsets, c.px, c.py, c.pz, c.E, W_MASS, subjet, wpair, wmass)
    counts = np.diff(c.offsets)
    rank = np.concatenate([np.arange(k) for k in counts]) if len(counts) else np.zeros(0, int)
    keep = rank < max_tokens
    df = pd.DataFrame({"jet_id": np.repeat(c.jet_id, counts)[keep],
                       "rank": rank[keep].astype(np.int16),
                       "subjet3": subjet[keep].astype(np.int8), "w_pair": wpair[keep]})
    return df, wmass


def kt_axes(px, py, pz, E, wta: bool = True, n_min: int = 1) -> dict:
    """Python wrapper around the reclustering of one jet (for tests): returns
    {'y', 'phi', 'pt': [3, 3] rows N-1, slots by p_T; 'labels3': [n]}."""
    px, py, pz, E = (np.ascontiguousarray(v, np.float64) for v in (px, py, pz, E))
    r = [np.zeros((3, 3)) for _ in range(7)]
    lab = np.full(len(px), -1, np.int64)
    _kt_cluster(px, py, pz, E, wta, n_min, *r, lab)
    return {"px": r[0], "py": r[1], "pz": r[2], "E": r[3], "y": r[4], "phi": r[5],
            "pt": r[6], "labels3": lab}
