"""Training-length rule on hand-made curves."""

import pandas as pd

from jetsae.length import choose_length

STEPS = [15, 30, 45, 60, 90, 135]


def frame(site, fvu, count, dce, dauc=None):
    return pd.DataFrame({"site": site, "step": STEPS, "fvu_mean": fvu, "n_qualifying": count,
                         "d_ce_mean": dce, "d_auc_mean": dauc or [0.0] * len(STEPS)})


def test_plateau_picks_first_point_within_tolerances():
    a = frame("L1", [1.10, 1.03, 1.015, 1.005, 1.0, 1.0], [40, 70, 85, 92, 95, 96], [0.0005] * 6)
    r = choose_length(a)
    assert r["step"] == 60    # FVU within 2% of best from 45; count within 10% of 96 from 60


def test_joint_choice_is_shortest_common():
    a = frame("L1", [1.10, 1.03, 1.015, 1.005, 1.0, 1.0], [40, 70, 90, 92, 95, 96], [0.0005] * 6)
    b = frame("L3", [1.10, 1.08, 1.05, 1.01, 1.0, 1.0], [10, 20, 30, 40, 41, 42], [0.0005] * 6)
    r = choose_length(pd.concat([a, b]))
    assert r["eligible"]["L1"][0] == 45 and r["eligible"]["L3"][0] == 60 and r["step"] == 60


def test_fidelity_bar_excludes():
    a = frame("L1", [1.1, 1.0, 1.0, 1.0, 1.0, 1.0], [50] * 6,
              [0.0005, 0.0012, 0.0005, 0.0005, 0.0005, 0.0005],
              [0.0, 0.0, 0.0011, 0.0, 0.0, 0.0])
    assert choose_length(a)["step"] == 60          # 30: dCE > 0.001; 45: dAUC > 0.001


def test_pick_must_precede_fvu_rise():
    a = frame("L1", [1.1, 1.0, 1.001, 1.01, 1.015, 1.019], [50, 50, 50, 60, 60, 60], [0.0005] * 6)
    r = choose_length(a)          # count within 10% of 60 only from 60, but FVU min is at 30
    assert r["step"] is None


def test_still_climbing_stops():
    a = frame("L1", [1.5, 1.4, 1.3, 1.2, 1.1, 1.0], [10, 20, 30, 40, 50, 60], [0.0005] * 6)
    r = choose_length(a)
    assert r["step"] is None and "climb" in r["reason"]
