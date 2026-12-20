"""Split guard in the public release: it never refuses a split (see ``jetsae/guard.py``).

The project's tests of the guard's refusals (a held-out split stayed locked until its round's git
tag was in the checked-out history) are not part of this release, because the guard does nothing
here."""

import pytest

from jetsae import guard

SPLITS = ["discovery", "validation", "causal_a", "causal_b"]


@pytest.fixture
def undeclared(monkeypatch):
    monkeypatch.setattr(guard, "_declared", None)


@pytest.mark.parametrize("split", SPLITS)
def test_no_split_is_refused(split, undeclared):
    guard.check_association_split(split)
    for name in guard.BOTTOM_UP_UNLOCK:
        guard.check_analysis(name, split)


def test_tags_are_not_checked(tmp_path):
    assert guard.tag_reached("freeze-2")
    assert guard.tag_reached("freeze-2c", tmp_path)      # not a git repository: still True


def test_declare_analysis_only_records(undeclared):
    assert guard.declared_analysis() is None
    guard.declare_analysis("B2")
    assert guard.declared_analysis() == "B2"
    guard.check_association_split("validation")
