# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A snapshot of a session carried on from one node to another, as the readers of two heads ask one: a test double
for what sets a head beside another head or beside the baseline, not a placeholder."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from hyperloom.contracts.blackboard.records import BaselineRecord
from hyperloom.contracts.blackboard.vocab import CommitOrigin

METRIC = "output_throughput"
ROOT = "c-root"
#: The merge bar of the double's baselines, in percent.
BAR = 2.0
#: When the double's commits were made: on the first node, and on the later one; and when the later node took the
#: session up between the two, which is when it measured again what it measured again.
ON_FIRST, CARRIED, ON_LATER = 1.0, 2.0, 3.0


@dataclass(frozen=True)
class CarriedOn:
    """A session whose baseline read ``first`` on the node it began on and ``latest`` on the node it was carried on
    to. ``recorded`` is each commit's value as the judgement that made it recorded it, and ``on_first`` names the
    commits recorded on the first node, at :data:`ON_FIRST`; every other was recorded on the later one, at
    :data:`ON_LATER`. ``again`` is what the later node measured a commit of the first at when it took the session
    up, at :data:`CARRIED`. The root is :data:`ROOT`, and the snapshot's lineage holds it and the commits of
    ``recorded`` alone."""

    first: float
    latest: float
    recorded: Mapping[str, float]
    on_first: frozenset[str] = frozenset()
    again: Mapping[str, float] = field(default_factory=dict)

    @property
    def baselines(self) -> tuple[BaselineRecord, ...]:
        return (_baseline(self.first), _baseline(self.latest))

    @property
    def baseline(self) -> BaselineRecord:
        return _baseline(self.latest)

    @property
    def lineage(self) -> Any:
        return SimpleNamespace(commit=self._commit)

    def _commit(self, commit_id: str) -> Any:
        if commit_id == ROOT:
            return SimpleNamespace(origin=CommitOrigin.ROOT, at=0.0)
        if commit_id not in self.recorded:
            return None
        return SimpleNamespace(origin=CommitOrigin.COMMIT, at=ON_FIRST if commit_id in self.on_first else ON_LATER)

    def _measured_again_by(self, commit_id: str, at: float | None) -> bool:
        return commit_id in self.again and (at is None or at >= CARRIED)

    def value_of(self, commit_id: str, at: float | None = None) -> Mapping[str, float]:
        if commit_id == ROOT:
            return {METRIC: self.latest if at is None or at >= CARRIED else self.first}
        if self._measured_again_by(commit_id, at):
            return {METRIC: self.again[commit_id]}
        return {METRIC: self.recorded[commit_id]} if commit_id in self.recorded else {}

    def baseline_of(self, commit_id: str, at: float | None = None) -> BaselineRecord:
        if self._measured_again_by(commit_id, at):
            return _baseline(self.latest)
        return _baseline(self.first if commit_id in self.on_first else self.latest)


@dataclass(frozen=True)
class OneNode:
    """A session of one baseline, for a reader that must read nothing but the value it is handed: asking its lineage
    or a commit's baseline fails the test."""

    value: float = 1000.0

    @property
    def baselines(self) -> tuple[BaselineRecord, ...]:
        return (_baseline(self.value),)

    @property
    def baseline(self) -> BaselineRecord:
        return _baseline(self.value)

    @property
    def lineage(self) -> Any:
        raise AssertionError("a session of one baseline carries no record")


def _baseline(value: float) -> BaselineRecord:
    return BaselineRecord(ROOT, {METRIC: value}, {}, {METRIC: BAR}, ())
