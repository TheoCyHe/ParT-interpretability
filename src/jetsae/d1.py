"""Rule D1 per latent (DECISIONS.md, Nov 26 "atlas decisions (Theo)" and "positive control
reframed"; Nov 27 "false-candidate rate"), as one reusable computation.

For every column of a dictionary's jet summaries (one latent × summary), within top and within
QCD jets: the matched-nuisance |Spearman ρ| (cell-weighted mean of within-cell ρ; cells from
quantile bins of mass, multiplicity and p_T, leaving out the observable itself) and the
matched correlation ratio η, with the best of the three summaries kept per latent. This is
the same arithmetic as ``scripts/atlas_jets.py:part_a_d1``. A latent's D1 bar is the 95th
percentile of the same best-summary score over its pool of rate-matched random latents, plus
the margin; a (latent, observable, score) pair is a candidate if the score clears the bar in
both classes, or in top jets alone for the third-prong observables.

Because each latent is judged only against its own pool, scores and bars can be computed once
for every latent of every dictionary; any selection of latents (the real qualifying ones, or
stand-ins drawn from a random dictionary) is then evaluated by indexing.
"""

from __future__ import annotations

import numpy as np

from jetsae.atlas import cell_unit_ranks, eta_scores, rate_pool, strata, within_cell_ranks

POPS = {"top": 1, "qcd": 0}
TOP_ONLY = ("tau32", "C3_b1", "C3_b2", "N3_b1", "N3_b2")


def nuisance_groups(observables, nuisances: dict) -> dict[tuple, list]:
    """Observables grouped by their matching variables (all nuisances except the observable)."""
    by_key: dict[tuple, list] = {}
    for o in observables:
        by_key.setdefault(tuple(k for k in nuisances if k != o), []).append(o)
    return by_key


def matched_scores(S: dict, cols: np.ndarray, summaries, obs, label: np.ndarray,
                   observables, nuisances: dict, min_cell: int = 50, n_bins: int = 10,
                   log=None) -> dict:
    """Best-summary matched scores of the latents ``cols`` of one dictionary.

    S: {summary: [n_jets, n_latents]} jet summaries; obs: DataFrame with the observables and
    nuisances (jet order as S); label: 1 top, 0 QCD, −1 dropped. Returns
    {(pop, observable): {"rho": [m], "rho_signed": [m], "rho_summary": [m] int,
                         "eta": [m], "eta_summary": [m] int,
                         "rho_all": [n_summaries, m] signed, "eta_all": [n_summaries, m]}}."""
    ns, m = len(summaries), len(cols)
    X = np.concatenate([S[s][:, cols] for s in summaries], axis=1)
    out = {}
    for pop, lab in POPS.items():
        sel = label == lab
        x = X[sel]
        for key, obs_list in nuisance_groups(observables, nuisances).items():
            cells = strata({k: obs[k].to_numpy()[sel] for k in key},
                           {k: nuisances[k] for k in key})
            Z = within_cell_ranks(x, cells, min_cell)
            for o in obs_list:
                y = obs[o].to_numpy()[sel]
                ry = cell_unit_ranks(y, cells, min_cell)
                rho = (Z.T @ ry).reshape(ns, m)
                eta = eta_scores(x, y, n_bins, cells, min_cell).reshape(ns, m)
                br, be = np.abs(rho).argmax(axis=0), eta.argmax(axis=0)
                ar = np.arange(m)
                out[(pop, o)] = {"rho": np.abs(rho)[br, ar], "rho_signed": rho[br, ar],
                                 "rho_summary": br, "eta": eta[be, ar], "eta_summary": be,
                                 "rho_all": rho, "eta_all": eta}   # [n_summaries, m]
            del Z
            if log:
                log(f"  {pop} {'x'.join(key)}: {len(obs_list)} observables")
    return out


def pools_for(freqs: dict, latents: dict, from_dicts: dict, n_pool: int = 50) -> dict:
    """Rate-matched pools: {dict_name: {latent: [(pool_dict, latent), ...]}} for the given
    latents of each dictionary (freqs: {name: [n_latents] firing rates}); from_dicts[name] lists
    the dictionaries its pools draw from."""
    return {name: {int(j): rate_pool(freqs[name][j], {s: freqs[s] for s in from_dicts[name]},
                                     n_pool) for j in lat}
            for name, lat in latents.items()}


def bars(scores: dict, pools: dict, index: dict, margin: float) -> dict:
    """D1 bars. scores: {dict_name: {(pop, obs): {"rho": [m], "eta": [m], ...}}} over the
    columns index[dict_name] (latent → position); pools from ``pools_for``. Returns
    {dict_name: {(pop, obs, score): [m] bar}} aligned with scores' columns."""
    names = list(scores)
    start = np.cumsum([0] + [len(index[n]) for n in names])
    base = dict(zip(names, start[:-1], strict=False))
    pos = {n: np.array([[base[d] + index[d][jj] for d, jj in pools[n][j]] for j in index[n]])
           for n in names}                          # [m, n_pool] positions in the concatenation
    out = {n: {} for n in names}
    for key in scores[names[0]]:
        for s in ("rho", "eta"):
            vec = np.concatenate([scores[n][key][s] for n in names])
            for n in names:
                out[n][(*key, s)] = np.quantile(vec[pos[n]], 0.95, axis=1) + margin
    return out


def deciding_margins(scores: dict, bar: dict, observables, top_only=TOP_ONLY) -> dict:
    """Per (observable, score): the deciding margin of every column (score − bar in top jets
    for third-prong observables, otherwise the smaller of the two classes' margins). A pair
    is a D1 candidate when its deciding margin is ≥ 0. Returns {(obs, score): [m]}."""
    out = {}
    for o in observables:
        for s in ("rho", "eta"):
            mt = scores[("top", o)][s] - bar[("top", o, s)]
            mq = scores[("qcd", o)][s] - bar[("qcd", o, s)]
            out[(o, s)] = mt if o in top_only else np.minimum(mt, mq)
    return out


CANDIDATE_COLUMNS = ["site", "latent", "observable", "score", "classes", "freq", "summary_top",
                     "summary_qcd", "sign_top", "sign_qcd", "top", "top_threshold", "qcd",
                     "qcd_threshold", "margin"]


def candidate_table(D, site: str, top_only=TOP_ONLY):
    """Rule D1 candidates with their full specification, from a per-latent D1 table in the
    ``A_d1.csv`` format (one row per observable × population × latent). One row per
    (latent, observable, score) that passes: the classes it must pass in ("top" for the
    third-prong observables, else "top, qcd"), the jet summary behind the score in each class
    (mean / max / ptw), the sign of the matched ρ in each class (|ρ| claims only; η has no
    sign, so NaN), the scores and bars, and the deciding margin."""
    import pandas as pd

    rows = []
    for (j, o), g in D.groupby(["latent", "observable"]):
        g = g.set_index("population")
        if not {"top", "qcd"} <= set(g.index):
            continue
        need = ["top"] if o in top_only else ["top", "qcd"]
        for s in ("rho", "eta"):
            m = {p: float(g.loc[p, f"{s}_m"] - g.loc[p, f"{s}_threshold"]) for p in need}
            ok = (g.loc[need, f"{s}_pass"].astype(bool).all() if f"{s}_pass" in g
                  else min(m.values()) >= 0)       # stored flags: exact before CSV rounding
            if not ok:
                continue
            sign = {p: float(np.sign(g.loc[p, "rho_m_signed"])) if s == "rho" else np.nan
                    for p in ("top", "qcd")}
            rows.append({"site": site, "latent": int(j), "observable": o, "score": s,
                         "classes": ", ".join(need), "freq": float(g["freq"].iloc[0]),
                         "summary_top": g.loc["top", f"{s}_summary"],
                         "summary_qcd": g.loc["qcd", f"{s}_summary"],
                         "sign_top": sign["top"], "sign_qcd": sign["qcd"],
                         "top": float(g.loc["top", f"{s}_m"]),
                         "top_threshold": float(g.loc["top", f"{s}_threshold"]),
                         "qcd": float(g.loc["qcd", f"{s}_m"]),
                         "qcd_threshold": float(g.loc["qcd", f"{s}_threshold"]),
                         "margin": min(m.values())})
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


__all__ = ["POPS", "TOP_ONLY", "CANDIDATE_COLUMNS", "nuisance_groups", "matched_scores",
           "pools_for", "bars", "deciding_margins", "candidate_table"]
