"""Evaluate a frozen claim list on one split (DECISIONS.md, Nov 27, item 3).

Every input is loaded through ``jetsae.analysis_data``, whose loaders refuse ``validation``
before the ``freeze-2`` tag and ``causal`` before ``freeze-3`` (``jetsae.guard``); the runner
also checks the split itself before touching anything.

Claim kinds (YAML; see ``configs/validation/``):

single_latent
    site, latent, observable, score (rho | eta), classes ([top] or [top, qcd]), summary per
    class (``summary`` or ``summary_top`` / ``summary_qcd``: mean | max | ptw) and, for rho,
    the sign per class (``sign`` or ``sign_top`` / ``sign_qcd``). The latent's matched score
    (nuisance-matched within the class, exactly as rule D1) with that summary is compared with
    the ``percentile`` of the same score over its pool of ``pool_size`` rate-matched random
    latents (pooled over the random dictionaries; firing rates measured on the split; each
    pool member at its best summary, as in discovery), plus ``margin``. It holds if, in every
    listed class, the score clears that bar and, for rho, the sign matches.
group
    site, observable, population, k_max, margin: the part B comparison. A k-sparse probe on
    all SAE latent summaries against the same on each random dictionary (normal-score target,
    ``n_draws`` random 50/50 splits); holds if, for some k ≤ k_max, SAE R² − best random R²
    ≥ margin.
descriptive
    statistic (logit_rho: Spearman ρ of the model's logit with the observable; dense_r2: the
    part B dense ridge R²), observable, population, optional ``expect`` with ``op`` (>=, <=)
    and ``value``.

Added for Freeze 2 (docs/PREREG.md "Freeze 2"; DECISIONS.md Nov 30):

Any claim using random dictionaries (single_latent, group, group_probe) may set its own
``random_dict_seeds``; otherwise the claim file's list is used.

single_latent also takes ``nuisances`` ({name: bins}) to replace the atlas config's D1 cells,
e.g. ``{mass: 20}`` for the mass-only control.
group_probe (F2-4)
    site, latents, summaries (one per member), observable, population, n_groups, n_near,
    percentile. One 50/50 split of the population's jets; least squares (with intercept) on
    the members' per-jet summaries, fit on one half, held-out R² on the other (normal-score
    target). Null: ``n_groups`` random groups from the random dictionaries (each group within
    one dictionary, dictionaries in turn), member by member: a random latent among the
    ``n_near`` latents of that dictionary nearest in log firing rate to the member, used with
    the member's summary; same split. Holds if R² exceeds the null's ``percentile``. Also
    reported, not deciding: the same against rate-matched random groups of SAE latents.
span_reproducibility (F2-5)
    sites, quantities, populations, n_latents (4), n_random_groups, percentile, min_cases.
    Per site × quantity × class, on a fresh 50/50 split: the fs4 selection
    (``sparse_probe.fs_latents``) in SAE seeds 0, 1 and 2 on the training half; overlap
    (``groups.overlap``) of seed 0's decoder span with seed 1's and seed 2's, against
    ``n_random_groups`` rate-matched random group pairs (``groups.rate_matched``, unselected).
    A case counts if the mean overlap over the two seed pairs exceeds the mean of the two
    random ``percentile``s (as ``scripts/extras_report.py`` on discovery). Holds if at least
    ``min_cases`` cases count. Seeds 1 and 2 are encoded from the activation cache, as on
    discovery.
basis_comparison (F2-6)
    sites, quantities, populations, k, n_draws, min_cases, min_median_gap. Per case, the
    k-sparse probe's held-out R² at k (``sparse_probe.ksparse_curve``, ``n_draws`` 50/50
    splits, mean) on raw activation coordinates (mean, max, min, ptw per coordinate;
    ``baselines.basis_summaries``) and on SAE latents (mean, max, ptw per latent), as C2 on
    discovery. Holds if raw beats SAE in at least ``min_cases`` cases and the median gap
    (raw − SAE) is at least ``min_median_gap``.
training_contrast (F2-7)
    sites, observable, population, control_part_run, n_draws, min_ratio. The dense ridge
    probe (part B: jet-mean activation, α = 1, normal-score target, ``n_draws`` 50/50 splits,
    mean) on the trained model and on the control model (the random-weight ParT's activation
    cache for the same jets), same splits. Holds if trained R² ≥ ``min_ratio`` × control R²
    at every listed site.

Any claim may carry ``expect_*`` fields (values from discovery); the runner reports the
difference, which is how the runner is checked against discovery. Multi-case claims also
return a per-case table (``details``; ``scripts/validate_claims.py`` writes it to
``details_<id>.csv``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from jetsae.analysis_data import (
    load_code_tables,
    load_jet_observables,
    open_codes,
    open_site_acts,
    sae_run_dir,
)
from jetsae.atlas import (
    SUMMARIES,
    encode_codes,
    jet_summaries,
    random_topk_sae,
    rate_pool,
    spearman,
    std_ranks,
    token_freq,
)
from jetsae.baselines import basis_summaries
from jetsae.d1 import matched_scores
from jetsae.groups import orth_basis, overlap, rate_matched, rate_neighbours
from jetsae.guard import check_association_split
from jetsae.sae import load_sae
from jetsae.sparse_probe import fs_latents, ksparse_curve, normal_scores, ridge_r2

POPS = {"pooled": None, "top": 1, "qcd": 0}


class _Codes:
    """Minimal code set (idx, val, offsets, n_latents) for random-dictionary codes."""

    def __init__(self, idx, val, offsets, n_latents):
        self.idx, self.val, self.offsets = idx, val, offsets
        self.n_latents = n_latents
        self.n_jets = len(offsets) - 1
        self.n_tokens = int(offsets[-1])


class SplitData:
    """Per-split inputs shared by all claims, loaded lazily per site."""

    def __init__(self, split: str, part_run: str, random_seeds, drop_undefined,
                 n_jets: int | None = None):
        check_association_split(split)              # before reading anything
        self.split, self.part_run, self.seeds = split, part_run, list(random_seeds)
        self.n_jets = n_jets
        tokens, jets = load_code_tables(split)
        obs = load_jet_observables(split)
        if not np.array_equal(jets["jet_id"], obs["jet_id"]):
            raise RuntimeError("export tables and observables are not in the same jet order")
        if n_jets is not None:
            jets, obs = jets.iloc[:n_jets], obs.iloc[:n_jets]
        self.tokens, self.jets, self.obs = tokens, jets, obs
        keep = (np.isfinite(obs[list(drop_undefined)].to_numpy()).all(axis=1)
                if drop_undefined else np.ones(len(obs), bool))
        self.label = np.where(keep, obs["label"].to_numpy(), -1)
        self._sites: dict = {}
        self._base: dict = {}

    def base(self, site: str) -> dict:
        """The SAE's codes, summaries and firing rates, the SAE, and the activation cache of
        one site (no random dictionaries)."""
        if site in self._base:
            return self._base[site]
        codes = open_codes(site, self.split).head(self.n_jets)
        pt = self.tokens["pt"].to_numpy()[:codes.n_tokens]
        sae, _ = load_sae(sae_run_dir(site) / "sae.pt")
        view = open_site_acts(site, self.split, self.part_run)
        if not np.array_equal(view.offsets[:codes.n_jets + 1], codes.offsets):
            raise RuntimeError(f"{site}: activation cache and codes disagree on tokens per jet")
        acts = view.acts[:codes.n_tokens]
        d = {"codes": codes, "pt": pt, "sae": sae, "acts": acts, "offsets": codes.offsets,
             "S_sae": jet_summaries(codes, pt), "freq_sae": token_freq(codes)}
        self._base[site] = d
        return d

    def release(self, site: str) -> None:
        """Drop a site's cached inputs (memory)."""
        self._base.pop(site, None)
        self._sites.pop(site, None)

    def site(self, site: str, seeds=None) -> dict:
        """The SAE's and the random dictionaries' jet summaries and firing rates at a site.
        ``seeds``: which random dictionaries (default: the claim file's
        ``random_dict_seeds``); each is encoded once per site and cached."""
        b = self.base(site)
        codes, pt, sae, acts = b["codes"], b["pt"], b["sae"], b["acts"]
        cache = self._sites.setdefault(site, {})
        d = {"S": {"sae": b["S_sae"]}, "freq": {"sae": b["freq_sae"]},
             "acts": acts, "offsets": codes.offsets}
        for s in (self.seeds if seeds is None else list(seeds)):
            if s not in cache:
                idx, val = encode_codes(random_topk_sae(sae, s), acts)
                rc = _Codes(idx, val, codes.offsets, codes.n_latents)
                cache[s] = (jet_summaries(rc, pt), token_freq(rc))
            d["S"][f"random_s{s}"], d["freq"][f"random_s{s}"] = cache[s]
        return d

    def population(self, pop: str) -> np.ndarray:
        return self.label >= 0 if POPS[pop] is None else self.label == POPS[pop]


def _per_class(c: dict, key: str, cls: str):
    return c.get(f"{key}_{cls}", c.get(key))


def single_latent(data: SplitData, c: dict, jet_cfg: dict) -> dict:
    sd = data.site(c["site"], c.get("random_dict_seeds"))
    j, o, score = int(c["latent"]), c["observable"], c["score"]
    classes = list(c["classes"])
    rnames = [k for k in sd["S"] if k != "sae"]
    pool = rate_pool(sd["freq"]["sae"][j], {k: sd["freq"][k] for k in rnames},
                     int(c.get("pool_size", 200)))
    nuisances = c.get("nuisances", jet_cfg["nuisances"])     # e.g. {mass: 20}: mass-only control
    args = (jet_cfg["summaries"], data.obs, data.label, [o], nuisances,
            jet_cfg["min_cell"], jet_cfg["tuning_bins"])
    mine = matched_scores(sd["S"]["sae"], np.array([j]), *args)
    pool_sc = {}
    for k in rnames:
        cols = np.array(sorted({jj for kk, jj in pool if kk == k}), np.int64)
        if len(cols):
            ms = matched_scores(sd["S"][k], cols, *args)
            pool_sc[k] = (cols, ms)
    out = {"pool_size": len(pool), "freq": float(sd["freq"]["sae"][j])}
    holds = True
    for cls in classes:
        summ = _per_class(c, "summary", cls)
        si = list(jet_cfg["summaries"]).index(summ)
        r = mine[(cls, o)]
        val_signed = float(r[f"{score}_all"][si, 0])
        val = abs(val_signed) if score == "rho" else val_signed
        vals = []
        for k, (cols, ms) in pool_sc.items():
            pos = {int(x): i for i, x in enumerate(cols)}
            vals += [float(ms[(cls, o)][score][pos[jj]]) for kk, jj in pool if kk == k]
        bar = float(np.percentile(vals, c.get("percentile", 95))) + c.get("margin", 0.05)
        ok = val >= bar
        if score == "rho":
            sign = _per_class(c, "sign", cls)
            ok = ok and (sign is None or np.sign(val_signed) == np.sign(sign))
            out[f"{cls}_signed"] = val_signed
        holds = holds and bool(ok)
        out |= {f"{cls}_score": val, f"{cls}_bar": bar, f"{cls}_holds": bool(ok),
                f"{cls}_summary": summ}
    out["holds"] = holds
    return out


def group(data: SplitData, c: dict, probe_cfg: dict, seed: int) -> dict:
    sd = data.site(c["site"], c.get("random_dict_seeds"))
    sel = np.flatnonzero(data.population(c["population"]))
    y = normal_scores(data.obs[c["observable"]].to_numpy()[sel])
    sets = {k: np.concatenate([S[s][sel] for s in SUMMARIES], axis=1) for k, S in sd["S"].items()}
    k_max = int(c.get("k_max", 4))
    rng = np.random.default_rng(seed)
    curves = {k: [] for k in sets}
    for _ in range(int(c.get("n_draws", probe_cfg.get("n_draws", 3)))):
        perm = rng.permutation(len(sel))
        n_tr = int(probe_cfg.get("train_frac", 0.5) * len(sel))
        tr, te = perm[:n_tr], perm[n_tr:]
        for k, X in sets.items():
            curves[k].append(ksparse_curve(X[tr], y[tr], X[te], y[te], k_max)[0])
    mean = {k: np.nanmean(v, axis=0) for k, v in curves.items()}
    rnd = np.max([v for k, v in mean.items() if k != "sae"], axis=0)
    marg = mean["sae"] - rnd
    kb = int(np.nanargmax(marg))
    return {"best_k": kb + 1, "sae_r2": float(mean["sae"][kb]), "random_r2": float(rnd[kb]),
            "margin": float(marg[kb]), "holds": bool(marg[kb] >= c.get("margin", 0.05))}


def descriptive(data: SplitData, c: dict, probe_cfg: dict, seed: int) -> dict:
    o, pop, stat = c["observable"], c["population"], c["statistic"]
    defined = c.get("jets_defined_for", [o, "logit"] if stat == "logit_rho" else [o])
    T = pd.concat([data.jets[["logit"]].reset_index(drop=True),
                   data.obs.reset_index(drop=True)], axis=1)
    keep = np.isfinite(T[defined].to_numpy()).all(axis=1)
    lab = data.obs["label"].to_numpy()
    sel = keep & (np.ones(len(keep), bool) if POPS[pop] is None else lab == POPS[pop])
    if stat == "logit_rho":
        value = float(spearman(std_ranks(T["logit"].to_numpy()[sel]),
                               std_ranks(T[o].to_numpy()[sel]))[0])
    elif stat == "dense_r2":
        sd = data.base(c["site"])
        off = sd["offsets"]
        acts = np.asarray(sd["acts"], np.float64)
        dense = np.add.reduceat(acts, off[:-1], axis=0) / np.diff(off)[:, None]
        idx = np.flatnonzero(sel)
        y = normal_scores(T[o].to_numpy()[idx])
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(int(probe_cfg.get("n_draws", 3))):
            perm = rng.permutation(len(idx))
            n_tr = len(idx) // 2
            tr, te = perm[:n_tr], perm[n_tr:]
            vals.append(ridge_r2(dense[idx[tr]], y[tr], dense[idx[te]], y[te],
                                 probe_cfg.get("alpha", 1.0)))
        value = float(np.mean(vals))
    else:
        raise ValueError(f"unknown statistic {stat!r}")
    out = {"value": value}
    e = c.get("expect")
    if e:
        out["holds"] = bool(value >= e["value"] if e["op"] == ">=" else value <= e["value"])
    return out


# ── Freeze 2 claim kinds (docs/PREREG.md "Freeze 2") ──────────────────────────────────────


def _ols_r2(X_tr, y_tr, X_te, y_te) -> float:
    """Held-out R² of least squares with an intercept."""
    A = np.column_stack([np.ones(len(X_tr)), X_tr])
    coef = np.linalg.lstsq(A, y_tr, rcond=None)[0]
    pred = np.column_stack([np.ones(len(X_te)), X_te]) @ coef
    return float(1.0 - ((y_te - pred) ** 2).sum() / ((y_te - y_te.mean()) ** 2).sum())


def _nearest_rate(freq_target: float, freq: np.ndarray, n_near: int) -> np.ndarray:
    """The n_near alive latents of a dictionary nearest to freq_target in log firing rate."""
    alive = np.flatnonzero(freq > 0)
    d = np.abs(np.log10(freq[alive]) - np.log10(freq_target))
    return alive[np.argsort(d, kind="stable")[:n_near]]


def group_probe(data: SplitData, c: dict, seed: int) -> dict:
    sd = data.site(c["site"], c.get("random_dict_seeds"))
    lat = [int(x) for x in c["latents"]]
    summ = list(c["summaries"])
    if len(summ) != len(lat):
        raise ValueError("group_probe: one summary per member")
    sel = np.flatnonzero(data.population(c["population"]))
    y = normal_scores(data.obs[c["observable"]].to_numpy()[sel])
    rng = np.random.default_rng([seed, 24])
    perm = rng.permutation(len(sel))
    h = len(sel) // 2
    tr, te = perm[:h], perm[h:]

    def r2_of(S, cols):
        X = np.column_stack([S[s][sel, j] for s, j in zip(summ, cols, strict=True)])
        X = X.astype(np.float64)
        return _ols_r2(X[tr], y[tr], X[te], y[te])

    target = r2_of(sd["S"]["sae"], lat)
    rnames = [k for k in sd["S"] if k != "sae"]
    n_near = int(c.get("n_near", 20))
    n_groups = int(c.get("n_groups", 1000))
    fsae = sd["freq"]["sae"]
    near = {k: [_nearest_rate(fsae[j], sd["freq"][k], n_near) for j in lat] for k in rnames}
    null = []
    for g in range(n_groups):
        k = rnames[g % len(rnames)]
        used, cols = set(), []
        for cand in near[k]:
            free = [x for x in cand if x not in used] or list(cand)
            x = int(free[int(rng.integers(len(free)))])
            used.add(x)
            cols.append(x)
        null.append(r2_of(sd["S"][k], cols))
    null = np.array(null)
    pct = float(c.get("percentile", 95))
    bar = float(np.percentile(null, pct))
    # reported only: rate-matched random groups of SAE latents (members excluded)
    neigh = {j: np.array([x for x in v if x not in lat])
             for j, v in rate_neighbours(fsae).items()}
    sae_null = np.array([r2_of(sd["S"]["sae"], rate_matched(lat, neigh, rng))
                         for _ in range(n_groups)])
    return {"r2": target, "bar": bar, "null_median": float(np.median(null)),
            "percentile_of_target": float(100 * np.mean(null < target)),
            "sae_groups_bar": float(np.percentile(sae_null, pct)),
            "sae_groups_percentile_of_target": float(100 * np.mean(sae_null < target)),
            "n_groups": len(null), "holds": bool(target > bar)}


def _seed_dictionaries(data: SplitData, site: str) -> dict:
    """SAE seeds 0, 1, 2 at a site: unit decoder columns, jet summaries, rates, rate
    neighbours. Seeds 1 and 2 (Freeze 1a check seeds) are encoded from the activation cache."""
    b = data.base(site)
    out = {"s0": {"W": b["sae"].W_dec.detach().numpy().astype(np.float64), "S": b["S_sae"],
                  "freq": b["freq_sae"]}}
    for s in (1, 2):
        sae_s, _ = load_sae(sae_run_dir(site) / "check_seeds" / f"s{s}.pt")
        idx, val = encode_codes(sae_s, b["acts"])
        rc = _Codes(idx, val, b["offsets"], b["codes"].n_latents)
        out[f"s{s}"] = {"W": sae_s.W_dec.detach().numpy().astype(np.float64),
                        "S": jet_summaries(rc, b["pt"]), "freq": token_freq(rc)}
    for d in out.values():
        d["W"] = d["W"] / np.maximum(np.linalg.norm(d["W"], axis=0, keepdims=True), 1e-12)
        d["neigh"] = rate_neighbours(d["freq"])
    return out


def span_reproducibility(data: SplitData, c: dict, seed: int, log=None) -> dict:
    n_lat, n_rand = int(c.get("n_latents", 4)), int(c.get("n_random_groups", 200))
    pct = float(c.get("percentile", 95))
    rows = []
    for si, site in enumerate(c["sites"]):
        D = _seed_dictionaries(data, site)
        L = data.base(site)["codes"].n_latents
        for qi, q in enumerate(c["quantities"]):
            for pi, pop in enumerate(c["populations"]):
                rng = np.random.default_rng([seed, 25, si, qi, pi])
                sel = np.flatnonzero(data.population(pop))
                y = normal_scores(data.obs[q].to_numpy()[sel])
                perm = rng.permutation(len(sel))
                h = len(sel) // 2
                tr, ytr = sel[perm[:h]], y[perm[:h]]
                g = {k: fs_latents(d["S"], tr, ytr, L, n_lat) for k, d in D.items()}
                U0 = orth_basis(D["s0"]["W"], g["s0"])
                r = {"site": site, "quantity": q, "population": pop,
                     "latents_s0": " ".join(map(str, g["s0"]))}
                ov, qs = [], []
                for k in ("s1", "s2"):
                    o = overlap(U0, orth_basis(D[k]["W"], g[k]))
                    rnd = [overlap(
                        orth_basis(D["s0"]["W"], rate_matched(g["s0"], D["s0"]["neigh"], rng)),
                        orth_basis(D[k]["W"], rate_matched(g[k], D[k]["neigh"], rng)))
                        for _ in range(n_rand)]
                    ov.append(o)
                    qs.append(float(np.percentile(rnd, pct)))
                    r |= {f"latents_{k}": " ".join(map(str, g[k])), f"overlap_s0_{k}": o,
                          f"random_q_s0_{k}": qs[-1],
                          f"random_median_s0_{k}": float(np.median(rnd))}
                r |= {"overlap": float(np.mean(ov)), "random_q": float(np.mean(qs))}
                r["above"] = bool(r["overlap"] > r["random_q"])
                rows.append(r)
        if log:
            n_site = sum(x["above"] for x in rows if x["site"] == site)
            log(f"  span reproducibility {site}: {n_site} of "
                f"{len(c['quantities']) * len(c['populations'])} cases above")
        data.release(site)
    T = pd.DataFrame(rows)
    n_above = int(T["above"].sum())
    return {"n_cases": len(T), "n_above": n_above, "median_overlap": float(T.overlap.median()),
            "median_random_q": float(T.random_q.median()),
            "holds": bool(n_above >= int(c["min_cases"])), "_details": T}


def basis_comparison(data: SplitData, c: dict, seed: int, log=None) -> dict:
    k = int(c.get("k", 4))
    signed = list(c.get("raw_summaries", ["mean", "max", "min", "ptw"]))
    sae_summ = list(c.get("sae_summaries", ["mean", "max", "ptw"]))
    rows = []
    for si, site in enumerate(c["sites"]):
        b = data.base(site)
        Sraw = basis_summaries(b["acts"], b["offsets"], b["pt"], None, None, signed)
        sets = {"raw": np.concatenate([Sraw[s] for s in signed], axis=1),
                "sae": np.concatenate([b["S_sae"][s] for s in sae_summ], axis=1)}
        del Sraw
        for qi, q in enumerate(c["quantities"]):
            for pi, pop in enumerate(c["populations"]):
                rng = np.random.default_rng([seed, 26, si, qi, pi])
                sel = np.flatnonzero(data.population(pop))
                y = normal_scores(data.obs[q].to_numpy()[sel])
                vals = {name: [] for name in sets}
                for _ in range(int(c.get("n_draws", 3))):
                    perm = rng.permutation(len(sel))
                    h = len(sel) // 2
                    tr, te = perm[:h], perm[h:]
                    for name, X in sets.items():
                        curve = ksparse_curve(X[sel[tr]], y[tr], X[sel[te]], y[te], k)[0]
                        vals[name].append(float(curve[k - 1]))
                r = {"site": site, "quantity": q, "population": pop,
                     **{f"{name}_k{k}": float(np.mean(v)) for name, v in vals.items()}}
                r["gap"] = r[f"raw_k{k}"] - r[f"sae_k{k}"]
                rows.append(r)
        if log:
            log(f"  basis comparison {site} done")
        data.release(site)
    T = pd.DataFrame(rows)
    n_raw = int((T.gap > 0).sum())
    med = float(T.gap.median())
    return {"n_cases": len(T), "n_raw_better": n_raw, "median_gap": med,
            "holds": bool(n_raw >= int(c["min_cases"]) and med >= float(c["min_median_gap"])),
            "_details": T}


def _dense_r2(dense: np.ndarray, sel: np.ndarray, y: np.ndarray, splits, alpha: float) -> float:
    return float(np.mean([ridge_r2(dense[sel[tr]], y[tr], dense[sel[te]], y[te], alpha)
                          for tr, te in splits]))


def training_contrast(data: SplitData, c: dict, seed: int, log=None) -> dict:
    o, pop = c["observable"], c["population"]
    sel = np.flatnonzero(data.population(pop))
    y = normal_scores(data.obs[o].to_numpy()[sel])
    rng = np.random.default_rng([seed, 27])
    splits = []
    for _ in range(int(c.get("n_draws", 3))):
        perm = rng.permutation(len(sel))
        splits.append((perm[:len(sel) // 2], perm[len(sel) // 2:]))
    alpha = float(c.get("alpha", 1.0))
    rows = []
    for site in c["sites"]:
        b = data.base(site)
        dense = basis_summaries(b["acts"], b["offsets"], b["pt"], None, None, ("mean",))["mean"]
        view = open_site_acts(site, data.split, c["control_part_run"])
        n = b["codes"].n_jets
        if not np.array_equal(view.offsets[:n + 1], b["offsets"]):
            raise RuntimeError(f"{site}: control activation cache has other tokens per jet")
        dense_c = basis_summaries(view.acts[:b["codes"].n_tokens], b["offsets"], b["pt"], None,
                                  None, ("mean",))["mean"]
        rt = _dense_r2(dense.astype(np.float64), sel, y, splits, alpha)
        rc = _dense_r2(dense_c.astype(np.float64), sel, y, splits, alpha)
        rows.append({"site": site, "r2_trained": rt, "r2_control": rc, "ratio": rt / rc})
        if log:
            log(f"  training contrast {site}: {rt:.4f} vs {rc:.4f}")
        data.release(site)
    T = pd.DataFrame(rows)
    return {"min_ratio": float(T.ratio.min()),
            **{f"ratio_{r.site}": float(r.ratio) for r in T.itertuples()},
            "holds": bool((T.ratio >= float(c["min_ratio"])).all()), "_details": T}


def evaluate(data: SplitData, claims: list[dict], jet_cfg: dict, seed: int = 0, log=None
             ) -> pd.DataFrame:
    """One row per claim: its id and kind, the computed values, holds (True/False) and, for
    fields named expect_<x>, the difference <x> − expect_<x>. Per-case tables of multi-case
    claims are in the result's ``attrs["details"]`` ({claim id: DataFrame})."""
    rows, details = [], {}
    for c in claims:
        kind = c["kind"]
        if kind == "single_latent":
            r = single_latent(data, c, jet_cfg)
        elif kind == "group":
            r = group(data, c, jet_cfg["probe"], seed)
        elif kind == "descriptive":
            r = descriptive(data, c, jet_cfg["probe"], seed)
        elif kind == "group_probe":
            r = group_probe(data, c, seed)
        elif kind == "span_reproducibility":
            r = span_reproducibility(data, c, seed, log)
        elif kind == "basis_comparison":
            r = basis_comparison(data, c, seed, log)
        elif kind == "training_contrast":
            r = training_contrast(data, c, seed, log)
        else:
            raise ValueError(f"unknown claim kind {kind!r}")
        if "_details" in r:
            details[c["id"]] = r.pop("_details")
        for k, v in c.items():
            if k.startswith("expect_") and k[7:] in r:
                r[f"diff_{k[7:]}"] = r[k[7:]] - v
        rows.append({"id": c["id"], "kind": kind,
                     **{k: c[k] for k in ("site", "latent", "observable", "score", "population")
                        if k in c}, **r})
        if log:
            log(f"{c['id']}: holds={r.get('holds')}")
    R = pd.DataFrame(rows)
    R.attrs["details"] = details
    return R


__all__ = ["SplitData", "single_latent", "group", "descriptive", "group_probe",
           "span_reproducibility", "basis_comparison", "training_contrast", "evaluate"]
