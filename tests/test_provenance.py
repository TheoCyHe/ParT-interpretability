"""git_info: untracked code counts as dirty; changes in output folders do not."""

import subprocess
from pathlib import Path

import pytest

from jetsae.provenance import git_info


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / ".gitignore").write_text("/data/\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "r.csv").write_text("a\n1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_clean(repo):
    info = git_info(repo)
    assert info["dirty"] is False and len(info["hash"]) == 40


def test_untracked_code_is_dirty(repo):
    (repo / "src" / "new_script.py").write_text("print(1)\n")
    info = git_info(repo)
    assert info["dirty"] is True and info["dirty_paths"] == ["src/new_script.py"]


def test_modified_tracked_is_dirty(repo):
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert git_info(repo)["dirty"] is True


@pytest.mark.parametrize("rel", ["logs/slurm-x-1.out", "results/part/job1/eval.json",
                                 "runs/r/metrics.json", "data/big.npy"])
def test_outputs_and_ignored_are_not_dirty(repo, rel):
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("out\n")
    (repo / "results" / "r.csv").write_text("a\n2\n")  # modified tracked output: still clean
    assert git_info(repo)["dirty"] is False
