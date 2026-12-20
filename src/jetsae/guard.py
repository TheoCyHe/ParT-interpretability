"""Split guard. In this public release it does nothing.

What it did in the project. The claims of the paper were tested on held-out jets in rounds.
Before each round, its claims, thresholds and code were committed and marked with a git tag
(``freeze-2``, ``freeze-3``, ``freeze-2b``, ``freeze-2c``). Until a round's tag was in the
checked-out history, the functions below raised ``SplitLockedError`` whenever analysis code asked
for that round's held-out split (``validation`` or ``causal_a``), so no claim's analysis could
run on held-out jets before the claim was fixed. Every loader in ``jetsae.analysis_data`` called
``check_association_split`` first, and each bottom-up analysis script named itself with
``declare_analysis`` so that its own round's tag was required too. The guard also refused splits
that are not analysis splits and kept bottom-up analyses off ``causal_a``.

Why it does nothing here. This release is a single snapshot without git history or tags, so
there is no tag to check: the original guard would refuse every held-out split and none of the
held-out analyses could be rerun. All rounds are finished. The functions keep their names and
signatures so that the loaders and scripts run unchanged, but they never raise.
``ASSOCIATION_UNLOCK`` and ``BOTTOM_UP_UNLOCK`` are kept as a record of which tag opened which
split and which analysis.

Comments and docstrings elsewhere in the code that say a split "stays locked" describe the
project's working repository, not this release.
"""

from __future__ import annotations

from pathlib import Path

ASSOCIATION_UNLOCK: dict[str, str | None] = {   # record only: split -> tag that opened it
    "discovery": None,          # always open
    "validation": "freeze-2",
    "causal_a": "freeze-3",
    "causal_b": "freeze-3b",    # never tagged: this half of the causal rows was not used
}

NO_BOTTOM_UP = ("causal_a",)     # record only: splits the bottom-up analyses never read

BOTTOM_UP_UNLOCK: dict[str, str] = {    # record only: bottom-up analysis -> tag it needed
    "B1": "freeze-2b",
    "B2": "freeze-2b",
    "B4": "freeze-2b",
    "B3": "freeze-2c",
    "C1": "freeze-2c",
    "C3": "freeze-2c",
}

_declared: str | None = None             # set by declare_analysis; informational only


class SplitLockedError(PermissionError):
    """Raised by the project's guard for a locked split. Never raised in this release."""


def tag_reached(tag: str, root: str | Path | None = None) -> bool:
    """Always True in this release (in the project: whether the git tag was in HEAD's history)."""
    return True


def check_association_split(split: str, root: str | Path | None = None) -> None:
    """Does nothing in this release (in the project: raised unless ``split`` was unlocked)."""


def check_analysis(name: str, split: str, root: str | Path | None = None) -> None:
    """Does nothing in this release (in the project: raised unless bottom-up analysis ``name``
    was allowed to read ``split``)."""


def declare_analysis(name: str) -> None:
    """Record which bottom-up analysis this process is. Nothing is checked in this release."""
    global _declared
    _declared = name


def declared_analysis() -> str | None:
    """The bottom-up analysis this process declared, or None."""
    return _declared


__all__ = ["ASSOCIATION_UNLOCK", "BOTTOM_UP_UNLOCK", "NO_BOTTOM_UP", "SplitLockedError",
           "check_association_split", "check_analysis", "declare_analysis",
           "declared_analysis", "tag_reached"]
