# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the direction families (:mod:`blackboard.families`) of past sessions came to.

:func:`family_stats` adds up the families' outcomes over archived sessions: a session of the same model type counts in
full, another half, one on another framework version half again, and half again for every :data:`AGE_SESSIONS`
archived sessions newer than it; each family's evidence is capped at :data:`MAX_TRIALS` tests, so no rate is ever read
as certain. A family's commit odds (:meth:`FamilyStat.odds`) start at
its layer's base rate (:data:`BASE_RATES`), worth :data:`PRIOR_TRIALS` tests: a family tried once, with one commit,
reads 0.39 at the source layer, not 1.0.

An archived direction keeps the family CLOSE classified from its change; an older one, or one whose mechanism this
version does not know, is classified from its words.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hyperloom_common.kb_store import FRAMEWORK_VERSION_LABEL, MODEL_TYPE_LABEL
from hyperloom.contracts.intent import IntentLayer
from hyperloom.blackboard.families import Family, family_of
from hyperloom.blackboard.rsi.archive import SearchTree, TreeDirection
from hyperloom.blackboard.rsi.history import OTHER_MODEL_WEIGHT
from hyperloom.blackboard.rsi.similarity import TaskConditions

#: The families' commit odds before any evidence: the base rate of their layer.
BASE_RATES: Mapping[IntentLayer | None, float] = {
    IntentLayer.CONFIG: 0.12,
    IntentLayer.SOURCE: 0.24,
    IntentLayer.KERNEL: 0.28,
    None: 0.2,
}
#: How many tests the base rate counts as, and the most a family's evidence counts as.
PRIOR_TRIALS = 4.0
MAX_TRIALS = 10.0
#: How many tests without a commit make a family barren: one tried that often never committed.
BARREN_TRIALS = 2.0
#: A session of another model type weighs :data:`~.history.OTHER_MODEL_WEIGHT`; one on another framework version
#: weighs as much less again.
OTHER_VERSION_WEIGHT = OTHER_MODEL_WEIGHT
#: What a session's evidence keeps for every :data:`AGE_SESSIONS` archived sessions newer than it.
AGE_WEIGHT = OTHER_MODEL_WEIGHT
AGE_SESSIONS = 5


def direction_family(direction: TreeDirection) -> Family:
    """The family of an archived direction: the one CLOSE kept, or one read off its words."""

    if direction.family_target and direction.family_mechanism is not None:
        return Family(direction.family_target, direction.family_mechanism, direction.layer)
    return family_of(direction.target, direction.mechanism, direction.layer)


def base_rate(layer: IntentLayer | None) -> float:
    return BASE_RATES.get(layer, BASE_RATES[None])


@dataclass(frozen=True)
class FamilyStat:
    """A family's evidence: ``tests`` and ``commits``, weighted and capped, and the best gains its commits reached."""

    tests: float = 0.0
    commits: float = 0.0
    gains: tuple[float, ...] = ()

    def odds(self, layer: IntentLayer | None) -> float:
        """The family's commit odds: its evidence over the base rate of ``layer``, worth :data:`PRIOR_TRIALS`
        tests."""

        return (self.commits + base_rate(layer) * PRIOR_TRIALS) / (self.tests + PRIOR_TRIALS)

    @property
    def barren(self) -> bool:
        """Whether the family was tried :data:`BARREN_TRIALS` times or more and never committed."""

        return self.tests >= BARREN_TRIALS and not self.commits


def _weight(tree: SearchTree, like: TaskConditions | None, newer: int) -> float:
    weight = AGE_WEIGHT ** (newer // AGE_SESSIONS)
    if like is None:
        return weight
    theirs, ours = tree.task.labels, like.labels
    if theirs.get(MODEL_TYPE_LABEL) != ours.get(MODEL_TYPE_LABEL):
        weight *= OTHER_MODEL_WEIGHT
    if theirs.get(FRAMEWORK_VERSION_LABEL) != ours.get(FRAMEWORK_VERSION_LABEL):
        weight *= OTHER_VERSION_WEIGHT
    return weight


def family_stats(trees: Sequence[SearchTree], like: TaskConditions | None = None) -> dict[Family, FamilyStat]:
    """Each family's evidence over ``trees``, weighed against ``like``, the conditions of the session to rank for,
    and by how many of ``trees`` started after each, and capped at :data:`MAX_TRIALS` tests a family."""

    tests: dict[Family, float] = {}
    commits: dict[Family, float] = {}
    gains: dict[Family, list[float]] = {}
    starts = sorted(tree.started_at or 0.0 for tree in trees)
    for tree in trees:
        weight = _weight(tree, like, len(starts) - bisect.bisect_right(starts, tree.started_at or 0.0))
        for branch in tree.branches:
            if not branch.steered:
                continue
            for direction in branch.directions:
                family = direction_family(direction)
                tests[family] = tests.get(family, 0.0) + weight * direction.tests
                commits[family] = commits.get(family, 0.0) + weight * direction.commits
                if direction.commits and direction.best_gain_pct is not None:
                    gains.setdefault(family, []).append(direction.best_gain_pct)
    found = {}
    for family, seen in tests.items():
        scale = min(1.0, MAX_TRIALS / seen) if seen else 1.0
        found[family] = FamilyStat(seen * scale, commits[family] * scale, tuple(gains.get(family, ())))
    return found


__all__ = [
    "AGE_SESSIONS",
    "AGE_WEIGHT",
    "BARREN_TRIALS",
    "BASE_RATES",
    "MAX_TRIALS",
    "OTHER_VERSION_WEIGHT",
    "PRIOR_TRIALS",
    "FamilyStat",
    "base_rate",
    "direction_family",
    "family_stats",
]
