# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A commit's value, carried to the session's latest baseline, and two commits' values set beside each other.

A recorded value is a node's: it was measured there, against that node's baseline. A session whose tests run on the
cards of the machine that submits them may be carried from one node to another between two legs, and each leg on a
new node measures the baseline again there, and the integration head. From then on two commits' values, or a
commit's value and the baseline, compare only when both are read against one baseline: a head an earlier leg
recorded and the integration head this leg measured again differ by what the two nodes differ by, whatever either
gained.

:func:`carried_value` is the reading: a value the session held of a commit, times the latest baseline over the
baseline that value was read against. Which value is told by a time: the commit's record, as the session held it
when the commit was made; or what the session held of it at another time, which for the integration head is its
latest measurement by then. :func:`worth` is what a reader calls: in a session of one baseline it is the value as it
is recorded.

:func:`beside` reads a pair: a commit's record, and another commit as the session held it when the first was made.
Where one node measured both, the two are that node's own values, a branch of an earlier leg beside the head as that
leg recorded it and a branch of the later leg beside the head as the later node measured it again; only where no node
measured both are two values of two nodes compared, each carried.

They are read where a head is set beside another head or beside the baseline: what FINAL holds a candidate to and
ranks the branches by (:mod:`~hyperloom.scheduling.final_nodes`, each head's own record), a branch's lead over the
integration head (:mod:`~hyperloom.blackboard.rsi.stranded`, :mod:`~hyperloom.blackboard.knowledge.stranded_spans`,
:mod:`~hyperloom.specialist.following`) and how far a branch lies behind it (:mod:`~hyperloom.scheduling.events`),
each a pair, and the frontier score's points over the baseline (:mod:`~hyperloom.blackboard.rsi.frontier`, a head
as the session holds it now).
"""

from __future__ import annotations

import math

from hyperloom.contracts.blackboard.records import BlackboardSnapshot, BranchProgress
from hyperloom.contracts.blackboard.vocab import CommitOrigin

#: The time to read a commit at for the value the session holds of it now: its latest measurement.
NOW = math.inf


def carried_value(snapshot: BlackboardSnapshot, commit_id: str, metric: str, at: float | None = None) -> float | None:
    """What a value of ``commit_id`` on ``metric`` is worth against the latest baseline of ``snapshot``: the value,
    times the latest baseline over the baseline it was read against. The value is the commit's record, the one the
    judgement that made the commit recorded as the session held it then; with ``at``, the value the session held of
    the commit at that time, which is its latest measurement by then for a commit measured again, and its record
    for a commit made later. Where the tests do not tell which baseline a value was read against, it is the latest,
    and the value is carried as it is. The root is the reference, and is worth the latest baseline.

    ``None`` for a commit the snapshot's lineage does not hold, for one with no value on ``metric``, and where the
    latest baseline or the value's own has none: nothing carries such a value.
    """

    made = snapshot.lineage.commit(commit_id)
    if made is None:
        return None
    latest = snapshot.baseline.values.get(metric) if snapshot.baseline is not None else None
    if not latest:
        return None
    if made.origin is CommitOrigin.ROOT:
        return latest
    when = made.at if at is None else at
    value = snapshot.value_of(commit_id, when).get(metric)
    own = snapshot.baseline_of(commit_id, when)
    against = own.values.get(metric) if own is not None else None
    return value * latest / against if value and against else None


def worth(
    snapshot: BlackboardSnapshot, commit_id: str, metric: str, recorded: float | None, at: float | None = None
) -> float | None:
    """What ``recorded``, the value on ``metric`` a reader holds for ``commit_id``, is worth against the latest
    baseline of ``snapshot``: the commit's carried value (:func:`carried_value`, which says what ``at`` reads), and
    ``recorded`` itself where nothing carries it. In a session of one baseline it is ``recorded``, and nothing else
    is read."""

    if len(snapshot.baselines) < 2:
        return recorded
    found = carried_value(snapshot, commit_id, metric, at)
    return recorded if found is None else found


def head_worth(snapshot: BlackboardSnapshot, row: BranchProgress, metric: str, at: float | None = None) -> float | None:
    """What the head of the branch ``row`` is worth on ``metric`` against the latest baseline of ``snapshot``
    (:func:`worth`); ``None`` for a head with no value on it."""

    return worth(snapshot, row.head_commit, metric, row.head_value.get(metric), at)


def beside(
    snapshot: BlackboardSnapshot, commit_id: str, other: str, metric: str, held: tuple[float | None, float | None]
) -> tuple[float | None, float | None]:
    """The values on ``metric`` of ``commit_id`` and of ``other`` for a comparison of the two, each worth against the
    latest baseline of ``snapshot``: the record of ``commit_id``, and ``other`` as the session held it when
    ``commit_id`` was made. ``held`` are the values a reader holds of the two, in that order, which is what a
    session of one baseline reads, and nothing else.

    Where one node measured both, the two are that node's: a commit of an earlier leg stands beside ``other`` as that
    leg recorded it, and a commit of the later leg beside ``other`` as the later node measured it again. A commit
    made after ``commit_id`` had no value by then, and is read by its record: the two are then of two nodes where
    two nodes recorded them, each carried."""

    if len(snapshot.baselines) < 2:
        return held
    # A TRIAL of the rule the review of 2026-12-22 proposes, not a mend: both commits as the session held them
    # when the LATER of the two was made.
    made = [node.at for node in (snapshot.lineage.commit(commit_id), snapshot.lineage.commit(other)) if node]
    when = max(made) if made else None
    return worth(snapshot, commit_id, metric, held[0], when), worth(snapshot, other, metric, held[1], when)


def heads_beside(
    snapshot: BlackboardSnapshot, row: BranchProgress, other: BranchProgress, metric: str
) -> tuple[float | None, float | None]:
    """The head of the branch ``row`` and the head of ``other`` on ``metric``, for a comparison of the two
    (:func:`beside`)."""

    held = (row.head_value.get(metric), other.head_value.get(metric))
    return beside(snapshot, row.head_commit, other.head_commit, metric, held)


__all__ = ["NOW", "beside", "carried_value", "head_worth", "heads_beside", "worth"]
