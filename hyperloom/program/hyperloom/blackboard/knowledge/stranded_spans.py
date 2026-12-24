# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How long each branch's lead over integration stayed stranded in a session, for CLOSE's breakdown.

A lead is stranded while a branch's head leads integration's by more than the merge bar on the session's metric and
one of the branch's commits failed to merge and has not merged since, the view
:mod:`~hyperloom.blackboard.rsi.stranded` gives of one moment. A commit stands failed from its first failed
merge (``CommittedCommit.first_failed_at``) until it merges or a later merge of it does not fail; the snapshot keeps
only its first failure and its last merge, so a retry between two failures counts as failed. Over the session,
each value holds from the commit that recorded it until the next one on its branch, so :func:`stranded_spans` adds up
the minutes such a lead held, until the snapshot was taken, and finds when it peaked: a lead can stay stranded for
hours.

Each lead is read from a pair (:func:`~hyperloom.blackboard.carried.beside`): the branch's commit by its record, and
integration's commit as the session held it when the branch's was made, both worth against the session's latest
baseline; the root is that baseline. A session carried on to another node measures its baseline again there, and
its integration head: a commit of the later leg over the root as the first node read it, or a commit of the earlier
leg over a head measured again on the later node, is a lead no node measured. Read as a pair, a commit of the
earlier leg stands beside the head as that leg recorded it, and a commit of the later leg beside the head as the
later node measured it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hyperloom.blackboard.carried import beside, worth
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import BlackboardSnapshot, CommittedCommit
from hyperloom.contracts.blackboard.vocab import FAILED_MERGES

_MINUTE = 60.0
_PERCENT = 100.0


@dataclass(frozen=True)
class StrandedSpan:
    """A branch whose lead over integration on ``metric`` stayed over the merge bar ``bar_pct`` for ``minutes`` while
    a commit of it stood failed to merge, ``failed_commits`` of its commits failing at some time: from ``first_at``, at
    most ``peak_lead_pct``, at ``peak_at``. Times are the session's clock, as the records' ``at``."""

    branch: str
    metric: str
    bar_pct: float
    first_at: float
    minutes: float
    peak_lead_pct: float
    peak_at: float
    failed_commits: int


@dataclass(frozen=True)
class _Values:
    """Each branch's commits with a value on the metric, by when each was made, the earliest first, each with the
    value the judgement that made it recorded; and how a branch's head reads beside integration's at a time."""

    snapshot: BlackboardSnapshot
    metric: str
    by_branch: Mapping[str, Sequence[tuple[float, str, float]]]
    root: float

    def head(self, branch: str, t: float) -> tuple[str, float] | None:
        """The latest commit of ``branch`` by ``t`` and its recorded value; none before its first."""

        found = None
        for when, commit, recorded in self.by_branch.get(branch, ()):
            if when > t:
                break
            found = (commit, recorded)
        return found

    def lead_pct(self, branch: str, t: float) -> float | None:
        """How far ``branch``'s head led integration's at ``t``, in percent of integration's: the two read as a pair
        (:func:`~hyperloom.blackboard.carried.beside`), and integration's root value before its first commit.
        ``None`` before the branch's first commit, and where either has no value."""

        head, base = self.head(branch, t), self.head(INTEGRATION_BRANCH, t)
        if head is None:
            return None
        if base is None:
            value, against = worth(self.snapshot, head[0], self.metric, head[1]), self.root
        else:
            value, against = beside(self.snapshot, head[0], base[0], self.metric, (head[1], base[1]))
        return (value / against - 1.0) * _PERCENT if value and against else None

    def times(self, branch: str) -> set[float]:
        return {when for when, _commit, _recorded in self.by_branch.get(branch, ())}


def _values(snapshot: BlackboardSnapshot, metric: str, root: float) -> _Values:
    found: dict[str, list[tuple[float, str, float]]] = {}
    for node in sorted(snapshot.lineage.commits, key=lambda item: item.at):
        recorded = snapshot.value_of(node.commit_id, node.at).get(metric)
        if recorded:
            found.setdefault(node.branch, []).append((node.at, node.commit_id, recorded))
    return _Values(snapshot, metric, found, root)


def _failed(commit: CommittedCommit, snapshot: BlackboardSnapshot) -> tuple[float, float] | None:
    """From when until when ``commit`` stood failed to merge, the end infinite while it still does; ``None`` when no
    merge of it failed."""

    if commit.first_failed_at is None:
        return None
    until = math.inf
    last = commit.last_merge
    if last is not None and last.outcome not in FAILED_MERGES:
        until = last.at
    merged = snapshot.lineage.commit(commit.merged_into) if commit.merged_into is not None else None
    if merged is not None:
        until = min(until, merged.at)
    return commit.first_failed_at, until


def _span(
    values: _Values, branch: str, failed: Sequence[tuple[float, float]], end: float, bar: float
) -> tuple[float, float, float, float] | None:
    """When the stranded lead of ``branch`` first held, how many minutes it held, and its peak with when; ``None`` when
    it never held. ``failed`` are from when until when each of its commits stood failed to merge."""

    start = min(since for since, _ in failed)
    bounds = {when for span in failed for when in span}
    times = values.times(branch) | values.times(INTEGRATION_BRANCH) | bounds
    events = sorted(when for when in times if start <= when <= end) or [start]
    first, minutes, peak, peak_at = None, 0.0, 0.0, 0.0
    for when, following in zip(events, [*events[1:], end]):
        if not any(since <= when < until for since, until in failed):
            continue
        lead = values.lead_pct(branch, when)
        if lead is None or lead <= bar:
            continue
        first = when if first is None else first
        minutes += max(following - when, 0.0) / _MINUTE
        if lead > peak:
            peak, peak_at = lead, when
    return None if first is None else (first, minutes, peak, peak_at)


def stranded_spans(snapshot: BlackboardSnapshot, metric: str) -> tuple[StrandedSpan, ...]:
    """Each branch of ``snapshot`` whose lead was stranded on ``metric`` at some time, the longest first; none without
    the baseline's value and bar on ``metric``."""

    baseline = snapshot.baseline
    bar = baseline.threshold_pct.get(metric) if baseline is not None else None
    root = baseline.values.get(metric) if baseline is not None else None
    if bar is None or not root:
        return ()
    values = _values(snapshot, metric, root)
    failed: dict[str, list[tuple[float, float]]] = {}
    for commit in snapshot.committed:
        held = _failed(commit, snapshot)
        if held is not None:
            failed.setdefault(commit.branch, []).append(held)
    spans = []
    for branch, held_by in failed.items():
        found = _span(values, branch, held_by, snapshot.taken_at, bar)
        if found is not None:
            first, minutes, peak, peak_at = found
            spans.append(StrandedSpan(branch, metric, bar, first, minutes, peak, peak_at, len(held_by)))
    return tuple(sorted(spans, key=lambda span: -span.minutes))


__all__ = ["StrandedSpan", "stranded_spans"]
