from pathlib import Path

from jetsae import paths


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("JETSAE_DATA", str(tmp_path))
    monkeypatch.delenv("JETSAE_SCRATCH", raising=False)
    assert paths.data_root() == tmp_path.resolve()
    assert paths.scratch_root() == tmp_path.resolve() / "scratch"
    assert paths.acts_dir("seed0", "L2", "discovery") == (
        tmp_path.resolve() / "scratch" / "acts" / "seed0" / "L2" / "discovery"
    )


def test_scratch_override(monkeypatch, tmp_path):
    monkeypatch.setenv("JETSAE_SCRATCH", str(tmp_path / "s"))
    assert paths.scratch_root() == Path(tmp_path / "s").resolve()


def test_jet_id():
    assert paths.jet_id("train", 5) == 5
    assert paths.jet_id("val", 5) == 10_000_005
    assert paths.jet_id("test", 0) == 20_000_000
