"""Freeze 3 machinery (RQ3 on ``causal_a``; checked on ``discovery`` first): the edit harness
and the fixed controls of DECISIONS.md Nov 30 item 6 and RQ3_PILOT.md section 9.

Builds on ``jetsae.rq3`` (edit delta functions, size matching, probes). Differences from the
pilot harness (``scripts/rq3_pilot.py``, left unchanged as the record of the pilot):
- firing rates are measured **within each class** on the run's own jets, for every latent of
  the L3 and L4 SAEs, so controls can be matched in the class an edit targets;
- L3 activations can be cached too, so a switch-off at L3 has an edit size like L4 edits;
- the τ₃₂-residual target ("τ₃₂ beyond mass and multiplicity") uses betas and standardization
  frozen from ``discovery`` (the Freeze 3 inputs file), not the run's jets;
- jets with an undefined value of any used property are dropped (one discovery jet).

Control pools (pure functions, unit-tested):
- ``two_sided_pool``: the n latents nearest in log firing rate, half above and half below the
  target's rate where possible;
- ``rate_matched_groups``: random groups, each member drawn among the k latents nearest to the
  corresponding target member in log firing rate;
- ``nearest_in_share``: of many candidate spans, the n closest in share of activation spread;
- ``p_value`` and ``holm``: the primary statistic's p-value against controls and Holm's
  step-down rule.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from jetsae.forward import run_forward
from jetsae.model import top_logit
from jetsae.rq3 import mlp_r2, ridge_r2, spearman_with_ranks

CLS = {"top": 1, "qcd": 0}


# ── control pools ───────────────────────────────────────────────────────────────────────


def two_sided_pool(rate: np.ndarray, target: int, n: int,
                   exclude: Sequence[int] = ()) -> tuple[np.ndarray, dict]:
    """The n alive latents nearest to ``target`` in log10 firing rate, taking n // 2 from those
    firing more often and n − n // 2 from those firing less often; if one side has too few,
    the rest come from the other side. Returns (latents, info) with info = counts above and
    below and the largest |log10 rate ratio| in the pool."""
    rate = np.asarray(rate, np.float64)
    ok = rate > 0
    ok[[target, *exclude]] = False
    cand = np.flatnonzero(ok)
    d = np.log10(rate[cand]) - np.log10(rate[target])
    above = cand[d >= 0][np.argsort(d[d >= 0], kind="stable")]
    below = cand[d < 0][np.argsort(-d[d < 0], kind="stable")]
    n_up = min(n // 2, len(above))
    n_dn = min(n - n_up, len(below))
    n_up = min(n - n_dn, len(above))
    pool = np.concatenate([above[:n_up], below[:n_dn]]).astype(np.int64)
    lr = np.abs(np.log10(rate[pool]) - np.log10(rate[target]))
    return pool, {"n_above": int(n_up), "n_below": int(n_dn),
                  "max_abs_log10_ratio": float(lr.max()) if len(lr) else float("nan")}


def rate_matched_groups(rate: np.ndarray, group: Sequence[int], n: int, k: int,
                        rng: np.random.Generator, exclude: Sequence[int] = (),
                        max_tries: int = 50) -> np.ndarray:
    """n distinct random groups [n, len(group)]: member i is drawn uniformly among the k alive
    latents nearest to group[i] in log10 firing rate (excluding the group itself and
    ``exclude``); members within a group are distinct."""
    rate = np.asarray(rate, np.float64)
    ok = rate > 0
    ok[[*group, *exclude]] = False
    cand = np.flatnonzero(ok)
    near = [cand[np.argsort(np.abs(np.log10(rate[cand]) - np.log10(rate[g])), kind="stable")[:k]]
            for g in group]
    out, seen = [], set()
    for _ in range(max_tries * n):
        g = tuple(int(rng.choice(c)) for c in near)
        key = tuple(sorted(g))
        if len(set(g)) < len(g) or key in seen:
            continue
        seen.add(key)
        out.append(g)
        if len(out) == n:
            return np.asarray(out, np.int64)
    raise ValueError(f"only {len(out)} distinct groups found (k = {k} too small?)")


def span_share(B: np.ndarray, S: np.ndarray) -> float:
    """Share of the spread (trace of covariance S) inside the span of orthonormal B [d, r]."""
    return float(np.trace(B.T @ S @ B) / np.trace(S))


def nearest_in_share(shares: np.ndarray, target: float, n: int) -> np.ndarray:
    """Indices of the n candidates whose share is closest to target on a log scale."""
    shares = np.asarray(shares, np.float64)
    return np.argsort(np.abs(np.log(shares / target)), kind="stable")[:n]


def p_value(target: float, controls: np.ndarray) -> float:
    """One-sided p-value of a target against controls, larger = stronger:
    (1 + #{controls ≥ target}) / (n + 1)."""
    c = np.asarray(controls, np.float64)
    c = c[np.isfinite(c)]
    return float((1 + (c >= target).sum()) / (len(c) + 1))


def holm(pvals: Sequence[float], alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Holm's step-down rule. Returns (rejected [m] bool, threshold [m]): the arm with the
    j-th smallest p-value (j = 1..m) is compared with alpha / (m − j + 1), and arms are
    rejected in that order until the first that fails; all later arms are not rejected."""
    p = np.asarray(pvals, np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    thr = np.empty(m)
    rej = np.zeros(m, bool)
    going = True
    for j, i in enumerate(order):
        thr[i] = alpha / (m - j)
        going = going and p[i] <= thr[i]
        rej[i] = going
    return rej, thr


# ── edit harness ────────────────────────────────────────────────────────────────────────


class Harness:
    """Run jets, their cached L4 (and optionally L3) activations, baseline outcomes, per-class
    firing rates of the given SAEs, and the probe splits for the manipulation checks.

    obs: the run's jet observables aligned with ``data`` (same order); resid: the frozen
    standardization for the τ₃₂ residual, {class: (props [3], beta [2], mean [3], sd [3])};
    mu_pooled: {site: pooled particle mean [d]} (discovery statistics, for edit sizes)."""

    def __init__(self, cfg: dict, model, data, obs, resid: dict, mu_pooled: dict, saes: dict,
                 device, rng: np.random.Generator, cache_l3: bool = False):
        self.cfg, self.model, self.data, self.device = cfg, model, data, device
        self.label = data.label.cpu().numpy()
        self.n = len(self.label)
        self.obs = obs
        self.saes = saes
        bs = cfg["batch_size"]
        npart = data.mask.sum(1).cpu().numpy()
        self.order = np.argsort(npart, kind="stable")
        n_ptcl = cfg["checks"]["n_particles"]
        tok_per_class = {c: int(npart[self.label == c].sum()) for c in (0, 1)}
        self.tokens = tok_per_class
        p_keep = {c: min(1.0, n_ptcl / tok_per_class[c]) for c in (0, 1)}
        mu = {s: torch.as_tensor(m, dtype=torch.float32, device=device)
              for s, m in mu_pooled.items()}
        self.ref = {s: {0: 0.0, 1: 0.0} for s in mu}
        on = {s: {c: torch.zeros(sae.W_dec.shape[1], device=device) for c in (0, 1)}
              for s, sae in saes.items()}
        capture = ("L3", "L4") if ("L3" in saes or cache_l3) else ("L4",)
        self.batches, base = [], np.empty(self.n, np.float32)
        max_head_diff = 0.0
        g = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**31)))
        for b in run_forward(model, data, bs, capture=capture, order=self.order):
            mask = b.mask
            counts = mask.sum(1)
            jet = torch.repeat_interleave(torch.arange(len(b.idx), device=device), counts)
            cls = data.label[b.idx][jet]
            entry = {"idx": b.idx, "act": b.acts["L4"], "mask": mask, "jet": jet, "cls": cls,
                     "counts": counts}
            with torch.no_grad():
                hl = top_logit(model.head(b.acts["L4"], mask).float())
                max_head_diff = max(max_head_diff, float((hl - b.logit).abs().max()))
                for site in capture:
                    X = b.acts[site][mask]
                    if site in mu:
                        for c in (0, 1):
                            self.ref[site][c] += float(((X[cls == c] - mu[site]) ** 2).sum())
                    if site in saes:
                        z = saes[site].encode(X) > 0
                        for c in (0, 1):
                            on[site][c] += z[cls == c].sum(0).float()
                if cache_l3:
                    entry["act3"] = b.acts["L3"][mask]
            u = torch.rand(int(counts.sum()), generator=g).to(device)
            pk = torch.where(cls == 1, p_keep[1], p_keep[0])
            sel = u < pk
            entry["sel"] = sel
            entry["sel_rows"] = b.idx[jet[sel]].cpu().numpy()
            self.batches.append(entry)
            base[b.idx.cpu().numpy()] = b.logit.cpu().numpy()
        if max_head_diff > 1e-4:
            raise RuntimeError(f"head(L4) differs from the full forward by {max_head_diff}")
        self.max_head_diff = max_head_diff
        self.base = base
        self.rate = {s: {name: (on[s][c] / tok_per_class[c]).cpu().numpy()
                         for name, c in CLS.items()} for s in saes}
        self.ptcl_rows = np.concatenate([b["sel_rows"] for b in self.batches])
        self.corrs = [tuple(x) for x in cfg["correlations"]]
        self.ranks = {}
        for prop, cname in self.corrs:
            m = self.label == CLS[cname]
            self.ranks[(prop, cname)] = rankdata(obs[prop].to_numpy()[m])
        self.values = {p: obs[p].to_numpy().astype(np.float64) for p in cfg["checks"]["props"]}
        for key, per_class in resid.items():
            v = np.zeros(self.n)
            for cname, c in CLS.items():
                props, beta, mean, sd = per_class[cname]
                m = self.label == c
                zs = [(obs[p].to_numpy()[m] - mean[i]) / sd[i] for i, p in enumerate(props)]
                v[m] = zs[0] - sum(b_ * z_ for b_, z_ in zip(beta, zs[1:], strict=True))
            self.values[key] = v
        self.tr, self.te = {}, {}
        for c in (0, 1):
            rows = rng.permutation(np.flatnonzero(self.label == c))
            self.tr[c], self.te[c] = np.sort(rows[:len(rows) // 2]), np.sort(rows[len(rows) // 2:])
        self.is_tr = np.zeros(self.n, bool)
        for c in (0, 1):
            self.is_tr[self.tr[c]] = True
        self.base_out = None
        self.base_out = self.outcomes(base, {0: 0.0, 1: 0.0})

    # ── forward passes ──
    @torch.no_grad()
    def run_l4(self, delta=None, collect: bool = False):
        """Logits [n] after an L4 delta (None = no edit), per-class relative edit size
        sqrt(Σ‖D‖² / Σ‖x − μ_pooled‖²) at L4, and (if collect) jet-mean / jet-max / sampled
        particle activations after the edit."""
        out = np.empty(self.n, np.float32)
        d2 = {0: 0.0, 1: 0.0}
        feats = {"mean": [], "max": [], "ptcl": [], "rows": []} if collect else None
        for b in self.batches:
            act, mask = b["act"], b["mask"]
            if delta is not None:
                X = act[mask]
                D = delta(X, b["cls"], b["jet"], len(b["idx"]))
                a2 = act.clone()
                a2[mask] = X + D
                dd = (D ** 2).sum(1)
                for c in (0, 1):
                    d2[c] += float(dd[b["cls"] == c].sum())
            else:
                a2 = act
            out[b["idx"].cpu().numpy()] = top_logit(self.model.head(a2, mask).float()).cpu().numpy()
            if collect:
                X2 = a2[mask]
                jm = torch.zeros(len(b["idx"]), X2.shape[1], device=X2.device).index_add_(
                    0, b["jet"], X2) / b["counts"][:, None]
                jx = a2.masked_fill(~mask[..., None], float("-inf")).amax(1)
                feats["mean"].append(jm.cpu().numpy())
                feats["max"].append(jx.cpu().numpy())
                feats["ptcl"].append(X2[b["sel"]].cpu().numpy())
                feats["rows"].append(b["idx"].cpu().numpy())
        size = {c: float(np.sqrt(d2[c] / self.ref["L4"][c])) for c in (0, 1)}
        if collect:
            rows = np.concatenate(feats["rows"])
            inv = np.empty(self.n, np.int64)
            inv[rows] = np.arange(self.n)
            feats = {"mean": np.concatenate(feats["mean"])[inv],
                     "max": np.concatenate(feats["max"])[inv],
                     "ptcl": np.concatenate(feats["ptcl"])}
        return out, size, feats

    @torch.no_grad()
    def size_l3(self, delta) -> dict:
        """Per-class relative size at L3 of a delta applied to the cached L3 activations."""
        d2 = {0: 0.0, 1: 0.0}
        for b in self.batches:
            D = delta(b["act3"], b["cls"], b["jet"], len(b["idx"]))
            dd = (D ** 2).sum(1)
            for c in (0, 1):
                d2[c] += float(dd[b["cls"] == c].sum())
        return {c: float(np.sqrt(d2[c] / self.ref["L3"][c])) for c in (0, 1)}

    @torch.no_grad()
    def run_full(self, site: str, fn) -> np.ndarray:
        out = np.empty(self.n, np.float32)
        for b in run_forward(self.model, self.data, self.cfg["batch_size"],
                             interventions={site: fn}, order=self.order):
            out[b.idx.cpu().numpy()] = b.logit.cpu().numpy()
        return out

    # ── outcomes ──
    def outcomes(self, logits: np.ndarray, size: dict) -> dict:
        """Per class: mean signed and mean absolute score change, edit size, the two per unit
        of size; per tracked link: ρ and its shrink |ρ_base| − |ρ|; ΔAUC (base − edited)."""
        dl = logits.astype(np.float64) - self.base
        r = {}
        for cname, c in CLS.items():
            m = self.label == c
            r[f"dmean_{cname}"] = float(dl[m].mean())
            r[f"dabs_{cname}"] = float(np.abs(dl[m]).mean())
            s = size.get(c, 0.0)
            r[f"size_{cname}"] = s
            r[f"absdmean_per_size_{cname}"] = abs(r[f"dmean_{cname}"]) / s if s > 0 else np.nan
            r[f"dabs_per_size_{cname}"] = r[f"dabs_{cname}"] / s if s > 0 else np.nan
        for prop, cname in self.corrs:
            m = self.label == CLS[cname]
            rho = spearman_with_ranks(logits[m], self.ranks[(prop, cname)])
            r[f"rho_{prop}_{cname}"] = rho
            base = self.base_out[f"rho_{prop}_{cname}"] if self.base_out else rho
            r[f"shrink_{prop}_{cname}"] = abs(base) - abs(rho)
        r["d_auc"] = float(roc_auc_score(self.label, self.base)
                           - roc_auc_score(self.label, logits))
        return r

    def checks(self, feats: dict, erased: list[str], extra: Sequence[str] = ()) -> list[dict]:
        """Held-out probe R² on the edited activations, per class: linear on the jet mean
        (the jet-level leftover), linear on single particles (what particle-level LEACE
        zeroes; the manipulation check), and small MLPs for the erased properties."""
        cc = self.cfg["checks"]
        rows = []
        X = feats["mean"]
        XM = np.concatenate([feats["mean"], feats["max"]], axis=1)
        P, prow = feats["ptcl"], self.ptcl_rows
        for cname, c in CLS.items():
            tr, te = self.tr[c], self.te[c]
            pm = self.label[prow] == c
            ptr, pte = pm & self.is_tr[prow], pm & ~self.is_tr[prow]
            for prop in dict.fromkeys([*cc["props"], *extra]):
                y = self.values[prop]
                row = {"class": cname, "property": prop, "erased": prop in erased,
                       "linear_jetmean": ridge_r2(X[tr], y[tr], X[te], y[te]),
                       "linear_particle": ridge_r2(P[ptr], y[prow[ptr]], P[pte], y[prow[pte]])}
                if prop in erased or erased == ["*"]:
                    for name, F in {"mlp_jetmean_max": XM, "mlp_jetmean": X}.items():
                        row[name] = mlp_r2(F[tr], y[tr], F[te], y[te], hidden=cc["mlp_hidden"],
                                           epochs=cc["mlp_epochs"], seed=0, device=self.device)
                rows.append(row)
        return rows


__all__ = ["CLS", "two_sided_pool", "rate_matched_groups", "span_share", "nearest_in_share",
           "p_value", "holm", "Harness"]
