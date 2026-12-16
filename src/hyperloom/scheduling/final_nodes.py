# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What FINAL reads a recorded value against, in a session that ran on more than one node.

A recorded value is a node's: it was measured there, against that node's baseline. A session whose tests run on the
cards of the machine that submits them may be carried from one node to another between two legs, and each leg on a
new node measures the baseline again there. FINAL then meets heads whose values were recorded on a node it does not
run on:

- **Which single branch stands for the session's single-branch work** is asked of every branch's head. Two heads
  recorded on two nodes are compared by what each gained over the baseline of its own node (:meth:`Anchor.gain`),
  not by their values, which the nodes' difference is in.
- **A candidate is held to its record carried to the node FINAL runs on** (:attr:`Anchor.carried`): the value the
  judgement that made the commit recorded, times this node's baseline over the baseline that value was read
  against. On one node that is the record itself. A head recorded on another node is held to what its record is
  worth here, and so is the integration head a leg measured again on its node: what that measure recorded is what
  the leg's tests are judged against, and it is not what FINAL holds the head to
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
    than once, ``nodes``, the node each head's recorded value was measured on, ``by_node``, each node's baseline of
    the primary metric, and ``carried``, what each head's record of that metric is worth against ``baseline``: the
    value the judgement that made the head recorded, times ``baseline`` over the baseline that value was read
    against. All three are empty for a session of one baseline."""

    baseline: BaselineRecord
    nodes: Mapping[str, str] = field(default_factory=dict)
    by_node: Mapping[str, float] = field(default_factory=dict)
    carried: Mapping[str, float] = field(default_factory=dict)

    def gain(self, commit: str, value: float, metric: str) -> float:
        """``value``, recorded for ``commit``, over the baseline of the node it was measured on; over the session's
        baseline where that node, or its baseline, is not known."""

        own = self.by_node.get(self.nodes.get(commit, ""), self.baseline.values[metric])
        return value / own


async def session_anchor(blackboard: Blackboard, progress: Sequence[BranchProgress], metric: str) -> Anchor:
    """The anchor of the session ``blackboard`` records, for the heads of ``progress``: which node each head's
    recorded value and each baseline were measured on, read from the tests they come from, and what each head's
    record is worth against the latest baseline. A session with one baseline reads none of them."""

    baselines = await blackboard.baselines()
    if len(baselines) < 2:
        return Anchor(await blackboard.baseline())
    carried = _carried(await blackboard.snapshot(), progress, metric, baselines[-1].values[metric])
    by_node: dict[str, float] = {}
    for record in baselines:
        node = await _node(blackboard, record.request_ids)
        if node is not None:
            by_node[node] = record.values[metric]
    nodes: dict[str, str] = {}
    for row in progress:
        try:
            recorded = await blackboard.recorded_value(row.head_commit)
        except NotRecorded:
            continue
        node = await _node(blackboard, recorded.request_ids)
        if node is not None:
            nodes[row.head_commit] = node
    return Anchor(baselines[-1], nodes, by_node, carried)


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
