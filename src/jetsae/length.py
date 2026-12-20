"""Training-length rule for the SAE picks (fixed before results; docs/DECISIONS.md).

Per site, a snapshot (training step) is eligible if
- mean held-out FVU over the SAE seeds is within ``fvu_within`` (relative) of its best value
  across snapshots,
- the number of latents qualifying under the single-latent rule is within ``count_within``
  (relative) of its maximum across snapshots,
- mean ΔCE ≤ max_d_ce and mean ΔAUC ≤ max_d_auc (the SAE-selection bar: 0.001 nats/jet and
  0.001; Nov 25 replacement of the original clause "ΔCE no worse than at the first snapshot",
  which had no noise allowance), and
- it does not come after the FVU minimum when FVU rises again later.
The chosen length is the shortest snapshot eligible at every studied site. If none is, or
if the choice is the last snapshot while both curves still improve past the tolerances from
the previous snapshot, no length is chosen (stop and report).
"""

from __future__ import annotations

import pandas as pd


def eligible(site_df: pd.DataFrame, fvu_within: float, count_within: float,
             max_d_ce: float = 0.001, max_d_auc: float = 0.001) -> pd.Series:
    """site_df: one row per step with fvu_mean, n_qualifying, d_ce_mean, d_auc_mean."""
    d = site_df.sort_values("step").reset_index(drop=True)
    fvu_ok = d.fvu_mean <= d.fvu_mean.min() * (1 + fvu_within)
    count_ok = d.n_qualifying >= d.n_qualifying.max() * (1 - count_within)
    dce_ok = (d.d_ce_mean <= max_d_ce) & (d.d_auc_mean <= max_d_auc)
    i_min = int(d.fvu_mean.idxmin())
    rises_later = (d.fvu_mean.iloc[i_min + 1:] > d.fvu_mean.iloc[i_min]).any()
    before_rise = d.index <= i_min if rises_later else pd.Series(True, index=d.index)
    return pd.Series((fvu_ok & count_ok & dce_ok & before_rise).to_numpy(), index=d.step)


def choose_length(df: pd.DataFrame, fvu_within: float = 0.02, count_within: float = 0.10,
                  max_d_ce: float = 0.001, max_d_auc: float = 0.001) -> dict:
    """df: rows (site, step, fvu_mean, n_qualifying, d_ce_mean, d_auc_mean). Returns
    {'step': int or None, 'reason': str, 'eligible': {site: [steps]}}."""
    el = {s: eligible(g, fvu_within, count_within, max_d_ce, max_d_auc)
          for s, g in df.groupby("site")}
    steps = sorted(df.step.unique())
    common = [st for st in steps if all(e.get(st, False) for e in el.values())]
    out = {"eligible": {s: [int(x) for x in e[e].index] for s, e in el.items()}}
    if not common:
        return {**out, "step": None, "reason": "no snapshot meets the rule at every site"}
    pick = int(common[0])
    if pick == steps[-1] and len(steps) > 1:
        climbing = []
        for _site, g in df.groupby("site"):
            g = g.sort_values("step")
            a, b = g.iloc[-2], g.iloc[-1]
            climbing.append(b.fvu_mean < a.fvu_mean * (1 - fvu_within)
                            and b.n_qualifying > a.n_qualifying * (1 + count_within))
        if any(climbing):
            return {**out, "step": None,
                    "reason": "only the last snapshot qualifies and both curves still climb"}
    return {**out, "step": pick, "reason": "shortest snapshot meeting the rule at every site"}
