"""Per-particle AUROC of a sparse latent for a token label, within nuisance strata
(docs/ATLAS.md, part C).

A latent's score on a token is its activation (0 where it is off). AUROC = P(score of a
random positive token > score of a random negative token) + ½ P(tie). The *stratified*
AUROC only compares tokens in the same stratum (e.g. the same p_T-rank bin and ΔR bin):

    AUC_strat = Σ_s U_s / Σ_s W⁺_s W⁻_s,

where U_s is the (weighted) Mann–Whitney count of the stratum and W±_s the total positive
and negative weight in it. It is the AUROC over within-stratum pairs, so a latent cannot
score by tracking the stratum variable itself.

Tokens carry weights: 0 removes a token (population restriction, e.g. top jets only), and
Poisson(1) weights per *jet*, repeated over the jet's tokens, give the bootstrap over jets.
Only firing tokens are sorted; non-firing tokens all tie at 0 and enter through the
per-stratum totals, so the cost per call is O(number of firing tokens).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def stratum_totals(label: np.ndarray, strata: np.ndarray, weights: np.ndarray, n_strata: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """(W⁺_s, W⁻_s): total positive and negative weight per stratum, [n_strata] each."""
    pos = np.bincount(strata, weights=weights * label, minlength=n_strata)
    neg = np.bincount(strata, weights=weights * (1 - label), minlength=n_strata)
    return pos, neg


@dataclass
class SparseScore:
    """A latent's firing tokens, sorted once by (stratum, score) and grouped by ties."""

    tok: np.ndarray        # token indices of firing tokens, in sorted order
    stratum: np.ndarray    # stratum of each group [n_groups]
    starts: np.ndarray     # group start positions in tok [n_groups]

    @classmethod
    def build(cls, tok: np.ndarray, score: np.ndarray, strata: np.ndarray) -> SparseScore:
        """tok: indices of tokens with score > 0; score: their scores; strata: [n_tokens]."""
        s = strata[tok]
        order = np.lexsort((score, s))
        tok, s, score = tok[order], s[order], score[order]
        new = np.ones(len(tok), bool)
        new[1:] = (s[1:] != s[:-1]) | (score[1:] != score[:-1])
        starts = np.flatnonzero(new)
        return cls(tok, s[starts], starts)

    def auc(self, label: np.ndarray, weights: np.ndarray, W_pos: np.ndarray,
            W_neg: np.ndarray) -> float:
        """Stratified AUROC. label [n_tokens] {0,1}; weights [n_tokens]; W_pos/W_neg from
        stratum_totals with the same label and weights."""
        valid = (W_pos > 0) & (W_neg > 0)
        denom = float((W_pos * W_neg)[valid].sum())
        if denom == 0:
            return float("nan")
        lab, w = label[self.tok], weights[self.tok]
        if len(self.tok):
            gp = np.add.reduceat(w * lab, self.starts)
            gn = np.add.reduceat(w * (1 - lab), self.starts)
        else:
            gp = gn = np.zeros(0)
        n_strata = len(W_pos)
        fire_pos = np.bincount(self.stratum, weights=gp, minlength=n_strata)
        fire_neg = np.bincount(self.stratum, weights=gn, minlength=n_strata)
        zero_pos, zero_neg = W_pos - fire_pos, W_neg - fire_neg      # non-firing (score 0)
        # negatives below each group within its stratum: all non-firing ones + lower groups
        before = np.cumsum(gn) - gn
        first = np.r_[0, np.flatnonzero(self.stratum[1:] != self.stratum[:-1]) + 1]
        base = np.zeros(n_strata)
        base[self.stratum[first]] = before[first]
        below = zero_neg[self.stratum] + before - base[self.stratum]
        u_fire = np.bincount(self.stratum, weights=gp * (below + 0.5 * gn), minlength=n_strata)
        u = u_fire + 0.5 * zero_pos * zero_neg
        return float(u[valid].sum() / denom)

    def precision(self, label: np.ndarray, weights: np.ndarray) -> float:
        """Weighted share of firing tokens that are positive."""
        w = weights[self.tok]
        return float((w * label[self.tok]).sum() / w.sum()) if w.sum() > 0 else float("nan")


def bin_edges_index(x: np.ndarray, edges: list[float]) -> np.ndarray:
    """Bin index of x for bins [edges[i], edges[i+1]); values ≥ the last edge go in the last
    bin. edges must start at the minimum possible value."""
    return np.clip(np.searchsorted(np.asarray(edges), x, side="right") - 1, 0, len(edges) - 1)


__all__ = ["SparseScore", "stratum_totals", "bin_edges_index"]
