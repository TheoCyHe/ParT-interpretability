"""The supplement's figure script runs on the committed result tables and writes every PDF.

The figure config (``paper/supplement/figures.yaml``) and the result tables under ``results/``
are kept in the project's working repository and are not part of the public code release, so
this test skips when they are missing."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "paper/supplement/figures.yaml"
NAMES = ["fig_S1_represented", "fig_S2_spans", "fig_S3_causal", "fig_S4_directions",
         "fig_S5_not_packaged", "fig_S6_beyond"]


def _load():
    spec = importlib.util.spec_from_file_location("paper_figures",
                                                  ROOT / "scripts/paper_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _missing_inputs() -> str | None:
    """Why the figure script cannot run in this checkout, or None if everything is there."""
    if not CONFIG.exists():
        return f"{CONFIG.relative_to(ROOT).as_posix()} is missing"
    inputs = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["inputs"]
    absent = [p for p in inputs.values() if not (ROOT / p).exists()]
    if absent:
        return f"{len(absent)} of its results/ inputs are missing, e.g. {absent[0]}"
    return None


def test_figures_from_committed_tables(tmp_path):
    reason = _missing_inputs()
    if reason:
        pytest.skip(f"the figure script's inputs are not in this checkout: {reason}")
    mod = _load()
    assert mod.main(["--config", str(CONFIG), "--out", str(tmp_path)]) == 0
    for name in NAMES:
        pdf = tmp_path / f"{name}.pdf"
        assert pdf.exists() and pdf.stat().st_size > 1000, name
        assert pdf.read_bytes()[:5] == b"%PDF-"
    prov = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert set(prov["plotted"]) == {f.__name__ for f in mod.FIGURES}
    # the worked example quoted in the text: tau32, top jets, layer 4
    t = prov["plotted"]["fig_represented"]["tau32_top_L4"]
    assert round(t["dense"], 3) == 0.635 and round(t["sae_k4"], 3) == 0.393
    assert round(t["random_best_k4"], 3) == 0.467 and round(t["raw_k4"], 3) == 0.542
