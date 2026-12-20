"""Rule D1 per latent (jetsae.d1): bars from rate-matched pools and deciding margins, on
hand-checkable cases; matched scores against the stratified Spearman of jetsae.atlas."""

import numpy as np
import pandas as pd

from jetsae.atlas import strata, stratified_spearman
from jetsae.d1 import bars, deciding_margins, matched_scores, pools_for


def test_bars_are_pool_q95_plus_margin_and_pools_skip_own_dictionary():
    freqs = {"a": np.array([0.01, 0.02]), "b": np.array([0.01, 0.03, 0.02]),
             "c": np.array([0.01, 0.02, 0.05])}
    latents = {"a": [0, 1], "b": [0, 1, 2], "c": [0, 1, 2]}
    pools = pools_for(freqs, latents, {"a": ["b", "c"], "b": ["c"], "c": ["b"]}, n_pool=2)
    assert all(d != "b" for d, _ in pools["b"][0])          # never its own dictionary
    assert set(pools["a"][0]) == {("b", 0), ("c", 0)}       # nearest rates
    key = ("top", "x")
    scores = {n: {key: {"rho": np.array(v, float), "eta": np.array(v, float)}}
              for n, v in {"a": [0.5, 0.6], "b": [0.1, 0.2, 0.3], "c": [0.4, 0.5, 0.6]}.items()}
    index = {n: {j: i for i, j in enumerate(latents[n])} for n in latents}
    b = bars(scores, pools, index, 0.05)
    want = np.quantile([0.1, 0.4], 0.95) + 0.05            # pool of a's latent 0: b0, c0
    assert abs(b["a"][(*key, "rho")][0] - want) < 1e-12


def test_deciding_margin_top_only_vs_both_classes():
    sc = {(p, o): {"rho": np.array([0.3, 0.3]), "eta": np.array([0.3, 0.3])}
          for p in ("top", "qcd") for o in ("tau32", "mass")}
    bar = {(p, o, s): np.array([0.2, 0.2]) if p == "top" else np.array([0.4, 0.25])
           for p in ("top", "qcd") for o in ("tau32", "mass") for s in ("rho", "eta")}
    m = deciding_margins(sc, bar, ["tau32", "mass"], top_only=("tau32",))
    np.testing.assert_allclose(m[("tau32", "rho")], [0.1, 0.1])     # top only
    np.testing.assert_allclose(m[("mass", "rho")], [-0.1, 0.05])     # weaker class


def test_candidate_table_full_spec_and_top_only_rule():
    from jetsae.d1 import candidate_table

    rows = []
    for o in ("tau32", "mass"):
        for pop, (r, s) in {"top": (0.30, "max"), "qcd": (0.10, "mean")}.items():
            rows.append({"observable": o, "population": pop, "latent": 7, "freq": 0.01,
                         "rho_m": r, "rho_summary": s, "rho_threshold": 0.2,
                         "rho_pass": r >= 0.2, "eta_m": 0.0, "eta_summary": s,
                         "eta_threshold": 0.2, "eta_pass": False, "rho_m_signed": -r})
    C = candidate_table(pd.DataFrame(rows), "L9")
    assert list(C.observable) == ["tau32"]             # mass fails in QCD jets
    r = C.iloc[0]
    assert (r.classes, r.summary_top, r.summary_qcd, r.sign_top) == ("top", "max", "mean", -1)
    assert abs(r.margin - 0.10) < 1e-12


def test_matched_scores_equal_stratified_spearman():
    rng = np.random.default_rng(0)
    n = 3000
    obs = pd.DataFrame({"mass": rng.gamma(3, 30, n), "multiplicity": rng.poisson(40, n) + 1.0,
                        "jet_pt": rng.normal(600, 30, n), "tau32": rng.random(n)})
    label = (rng.random(n) < 0.5).astype(int)
    z = obs.tau32.to_numpy()[:, None] + rng.normal(size=(n, 4))
    S = {"mean": z.astype(np.float32), "max": (2 * z).astype(np.float32),
         "ptw": rng.normal(size=(n, 4)).astype(np.float32)}
    nuis = {"mass": 5, "multiplicity": 5, "jet_pt": 3}
    out = matched_scores(S, np.array([0, 2]), ["mean", "max", "ptw"], obs, label, ["tau32"],
                         nuis, min_cell=20)
    sel = label == 1
    cells = strata({k: obs[k].to_numpy()[sel] for k in nuis}, nuis)
    want, _ = stratified_spearman(S["mean"][sel][:, [0, 2]], obs.tau32.to_numpy()[sel], cells,
                                  20)
    np.testing.assert_allclose(out[("top", "tau32")]["rho"], np.abs(want), atol=1e-6)
