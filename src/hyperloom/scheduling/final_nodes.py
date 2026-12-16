# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What FINAL reads a recorded value against, in a session that ran on more than one node.

A recorded value is a node's: it was measured there, against that node's baseline. A session whose tests run on the
cards of the machine that submits them may be carried from one node to another between two legs, and each leg on a
new node measures the baseline again there. FINAL then meets heads whose values were recorded on a node it does not
run on:

Both of FINAL's questions are then asked of a head's record carried to the node FINAL runs on
(:attr:`Anchor.carried`): the value the judgement that made the commit recorded, times this node's baseline over the
baseline that value was read against. On one node that is the record itself.

- **Which single branch stands for the session's single-branch work** is asked of every branch's head. Two heads
  recorded on two nodes are compared by what each record is worth here, which is what each gained over the
  baseline of its own node, and not by their values, which the nodes' difference is in.
- **A candidate is held to its record carried here.** A head recorded on another node is held to what its record
  is worth on this one, and so is the integration head a leg measured again on its node: what that measure
  recorded is what the leg's tests are judged against, and it is not what FINAL holds the head to
  (:class:`~hyperloom.scheduling.final.FinalSelector`).

A session of one node has one baseline, and none of this is read: an :class:`Anchor` with nothing but the baseline
ranks heads by their values and holds each to its record, as they always were.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from hyperloom.contracts.blackboard import Blackboard
from hyperloom.contracts.blackboard.interfaces import NotRecorded
from hyperloom.contracts.blackboard.records import BaselineRecord, BlackboardSnapshot, BranchProgress
from hyperloom.contracts.blackboard.vocab import CommitOrigin


@dataclass(frozen=True)
class Anchor:
    """The session's ``baseline``, the latest the rule gate wrote; and, where the session measured its baseline more
    than once, ``nodes``, the node each head's recorded value was measured on, and ``carried``, what each head's
    record of the primary metric is worth against ``baseline``: the value the judgement that made the head
    recorded, times ``baseline`` over the baseline that value was read against. Both are empty for a session of one
    baseline."""

    baseline: BaselineRecord
    nodes: Mapping[str, str] = field(default_factory=dict)
    carried: Mapping[str, float] = field(default_factory=dict)

    def worth(self, commit: str, value: float) -> float:
        """What ``value``, recorded for ``commit``, is worth against ``baseline``: its carried record, and ``value``
        itself where nothing carries it, as in a session of one baseline."""

        return self.carried.get(commit, value)


async def session_anchor(blackboard: Blackboard, progress: Sequence[BranchProgress], metric: str) -> Anchor:
    """The anchor of the session ``blackboard`` records, for the heads of ``progress``: which node each head's
    recorded value was measured on, read from the tests it comes from, and what each head's record is worth against
    the latest baseline. A session with one baseline reads none of them."""

    baselines = await blackboard.baselines()
    if len(baselines) < 2:
        return Anchor(await blackboard.baseline())
    carried = _carried(await blackboard.snapshot(), progress, metric, baselines[-1].values[metric])
    nodes: dict[str, str] = {}
    for row in progress:
        try:
            recorded = await blackboard.recorded_value(row.head_commit)
        except NotRecorded:
            continue
        node = await _node(blackboard, recorded.request_ids)
        if node is not None:
            nodes[row.head_commit] = node
    return Anchor(baselines[-1], nodes, carried)


def _carried(
    snapshot: BlackboardSnapshot, progress: Sequence[BranchProgress], metric: str, latest: float
) -> dict[str, float]:
    """What the record of each head of ``progress`` is worth against the baseline ``latest``: the value the judgement
    that made the head recorded, as the session held it when the commit was made, times ``latest`` over the baseline
    that value was read against. Where the tests do not tell which baseline that was, it is the latest, and the
    record is carried as it is. The root has no entry: it is the reference."""

    found: dict[str, float] = {}
    for row in progress:
        made = snapshot.lineage.commit(row.head_commit)
        if made is None or made.origin is CommitOrigin.ROOT:
            continue
        value = snapshot.value_of(row.head_commit, made.at).get(metric)
        own = snapshot.baseline_of(row.head_commit, made.at)
        against = own.values.get(metric) if own is not None else None
        if value and against:
            found[row.head_commit] = value * latest / against
    return found


async def _node(blackboard: Blackboard, request_ids: Sequence[str]) -> str | None:
    """The node the first of the tests ``request_ids`` that names one ran on."""

    for request_id in request_ids:
        result = (await blackboard.record(request_id)).result
        if result is not None and result.sandbox is not None and result.sandbox.node_name:
            return result.sandbox.node_name
    return None


__all__ = ["Anchor", "session_anchor"]
