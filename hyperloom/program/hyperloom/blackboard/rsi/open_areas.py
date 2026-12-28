# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The open areas the judge reads every round: where a new branch could open, and whether one should open at all.

:func:`open_areas` lists the ops of the integration head's profile, or of the nearest commit it builds on that was
profiled, with the largest Amdahl ceilings, leaving out the ops a running branch works on (its focus, an op a direction
of the agent map it holds names, or an op of the family of a claim it holds or of its last explore test, which is all a
branch opened without a focus shows) and the spent ones: those :data:`FAILED_OP_LIMIT` branches opened on
the integration head as it stands were focused on and stopped without a commit, whoever stopped them, and those a
branch focused on them gave up on at that head, its give-up quoting an EXHAUSTED record that finds no ceiling above the
bar or every idea tested or claimed there; a commit of the integration head's recipe counts as that head. A branch whose
specialist gave up after crashes before any test of it was judged explored nothing of its op and counts only toward
:data:`CRASHED_OUT_FACTOR` times the limit. A record alone spends nothing, nor does one
that waits on a tool or a capability, nor one of a branch the judge or the session's end stopped: only a give-up quoting
it does. A spent op
opens again once the integration head moves, and an op of a direction of the map once its agent branch stops. With too
little of EXPLORE left for a new branch's first commit, the median time a new branch took to it, it says that no branch should open. Shares taken from a commit the head builds on are named as that commit's, beside
the head's. Without shares, a head (or a commit it builds on) whose recipe a PROFILE test measured reads as unknown,
not as unprofiled: neither is a profile out of ops. The direction families' odds are the specialists' menu
(:mod:`rsi.menu`), not the judge's: a family has too few tests to rank ops by.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.exhausted import Exhausted, ExhaustedWhy, latest_exhausted
from hyperloom.contracts.measurement import TestKind, Validity
from hyperloom.contracts.blackboard.records import (
    BlackboardSnapshot,
    BranchNode,
    MapDirection,
    amdahl_ceiling_pct,
)
from hyperloom.contracts.blackboard.vocab import ClaimStatus
from hyperloom.blackboard.families import direction_names_op, family_of, op_family
from hyperloom.blackboard.families import record_family
from hyperloom.blackboard.rsi.archive import SearchTree
from hyperloom.blackboard.rsi.history import session_stall_odds
from hyperloom.blackboard.rsi.menu import profiled_commit

#: How many ops the open areas list at most.
OPEN_OPS = 5
#: How many branches focused on an op, opened on the integration head as it stands, that ended without a commit and
#: did not crash out, spend the op.
FAILED_OP_LIMIT = 2
#: How many times :data:`FAILED_OP_LIMIT` branches that crashed out (their specialist gave up after crashes before any
#: test of them was judged) spend their focus op: they explored nothing of it.
CRASHED_OUT_FACTOR = 2
_MINUTE = 60.0
#: The reasons of an EXHAUSTED record that, quoted by a focused branch's give-up, say its op is done on the record's head.
_DONE = frozenset({ExhaustedWhy.NO_CEILING_ABOVE_BAR, ExhaustedWhy.ALL_TESTED_OR_CLAIMED})


@dataclass(frozen=True)
class OpenOp:
    """An op of the profile: its op family, ``None`` for one of none, its share of GPU time and its Amdahl ceiling."""

    op: str
    family: str | None
    share_pct: float

    @property
    def ceiling_pct(self) -> float:
        return amdahl_ceiling_pct(self.share_pct)


@dataclass(frozen=True)
class FocusHistory:
    """The branches this session opened on one op as their focus: how many, how many of them stopped without a
    commit, the commits they made and the best gain among those; ``exhausted`` is the record that spent the op when
    one of them gave up on it on a commit of the integration head's recipe quoting it. ``crashed_out`` counts the
    branches that stopped without a commit because their specialist gave up after crashes before any test of them was
    judged; ``ended_without_commit`` leaves them out."""

    opened: int
    ended_without_commit: int
    commits: int = 0
    best_gain_pct: float | None = None
    exhausted: Exhausted | None = None
    crashed_out: int = 0

    def render(self) -> str:
        made = "no commit" if self.best_gain_pct is None else f"commits {self.commits}, best {self.best_gain_pct:+.1f}%"
        crashed = f", crashed out before a judged test {self.crashed_out}" if self.crashed_out else ""
        return f"opened {self.opened}, ended without a commit {self.ended_without_commit}{crashed}, {made}"


@dataclass(frozen=True)
class OpenAreas:
    """Where a new branch could open: the ``ops`` of the profile of ``profiled`` left open, the ops left out because
    running branches work on them (``covered``, by op, the branches, an agent branch with the ids of the directions of
    its map that name the op) or they are spent (``spent``, by op, the history of the branches focused on it), the
    minutes left of EXPLORE and those a new branch takes to its first commit. ``head`` is the integration head; a
    ``profiled`` commit other than it is one it builds on, because no commit of the head's recipe was profiled.
    ``unanalysed`` is, without a ``profiled`` commit, the head or the nearest commit it builds on whose recipe a
    PROFILE test measured, its trace not analysed into op shares."""

    profiled: str = ""
    ops: tuple[OpenOp, ...] = ()
    covered: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    spent: Mapping[str, FocusHistory] = field(default_factory=dict)
    minutes_left: float | None = None
    first_commit_minutes: float | None = None
    head: str = ""
    unanalysed: str = ""

    @property
    def too_late(self) -> bool:
        """Whether a branch opened now would not reach its first commit before EXPLORE ends."""

        left, needed = self.minutes_left, self.first_commit_minutes
        return left is not None and needed is not None and left < needed

    @property
    def exhausted(self) -> bool:
        """Whether a profile is known and leaves no op open for a new branch."""

        return bool(self.profiled) and not self.ops

    def render(self) -> str:
        if self.profiled:
            source = self.profiled
            if self.head and self.head != self.profiled:
                source += (
                    f", which the integration head {self.head} builds on: the head's own recipe has no profile, so its "
                    "shares may differ"
                )
            lines = [f"Open areas for a new branch, from the profile of {source}:"]
            lines += [
                f"- {item.op} ({item.family or 'no op family'}): {item.share_pct:.1f}% of GPU time, at most "
                f"+{item.ceiling_pct:.1f}%"
                for item in self.ops
            ] or ["- none: every large op is worked on or spent"]
        elif self.unanalysed:
            source = (
                "The integration head" if self.unanalysed == self.head else "A commit the integration head builds on"
            )
            lines = [
                f"Open areas for a new branch: unknown. {source} {self.unanalysed} is profiled, but its analysis left "
                "no op shares (a trace not analysed, or dispatch totals of the whole session), so no op is known."
            ]
        else:
            lines = ["Open areas for a new branch: neither the integration head nor a commit it builds on is profiled."]
        if self.covered:
            worked = "; ".join(f"{op}, worked on by {', '.join(branches)}" for op, branches in self.covered.items())
            lines.append(f"Left out: {worked}.")
        ended = {op: history for op, history in self.spent.items() if history.exhausted is None}
        if ended:
            lines.append(
                "Spent focus, left out until the integration head moves: the branches focused on it here ended "
                "without a commit. Open one again only on an angle they did not take:"
            )
            lines += [f"- {op}: {history.render()}" for op, history in ended.items()]
        exhausted = [(op, history, history.exhausted) for op, history in self.spent.items() if history.exhausted]
        if exhausted:
            lines.append(
                "Spent focus, exhausted here and left out until the integration head moves: a branch focused on it "
                "gave up on this head for the reason shown. Open one again only when its 'worth again if' holds:"
            )
            lines += [f"- {op}: {record.summary()} ({history.render()})" for op, history, record in exhausted]
        if self.too_late:
            lines.append(
                f"Time left: {self.minutes_left:.0f} min, short of the {self.first_commit_minutes:.0f} min a new "
                "branch takes to its first commit: open no new branch."
            )
        return "\n".join(lines)


def _unanalysed(snapshot: BlackboardSnapshot, head: str) -> str:
    """``head`` or the nearest commit it builds on whose recipe a PROFILE test measured; empty when none was."""

    lineage = snapshot.lineage
    measured = {
        record.request.parent_commit
        for record in snapshot.records
        if record.request.kind is TestKind.PROFILE
        and record.result is not None
        and record.result.validity is Validity.SUCCEEDED
    }
    return next(
        (
            item
            for item in (head, *lineage.ancestry(head))
            if any(lineage.same_recipe(item, commit) for commit in measured)
        ),
        "",
    )


def _working(snapshot: BlackboardSnapshot) -> dict[str, set[str]]:
    """The families the running specialist branches work on, each with the branches: a claim held, or the last
    explore test."""

    running = {row.branch for row in snapshot.progress if row.running and row.branch != INTEGRATION_BRANCH}
    working: dict[str, set[str]] = {}
    for claim in snapshot.claims:
        if claim.status is ClaimStatus.HELD and claim.holder in running:
            intent = claim.intent
            working.setdefault(family_of(intent.target, intent.mechanism, intent.layer).target, set()).add(claim.holder)
    latest = {}
    for record in sorted(snapshot.records, key=lambda item: item.requested_at):
        if record.request.branch in running and (family := record_family(record, snapshot.intents)) is not None:
            latest[record.request.branch] = family.target
    for branch, target in latest.items():
        working.setdefault(target, set()).add(branch)
    return working


def _held(snapshot: BlackboardSnapshot) -> dict[str, list[MapDirection]]:
    """The directions of the agent map each running agent branch holds, by the branch."""

    holders = snapshot.map_holders()
    held: dict[str, list[MapDirection]] = {}
    for item in snapshot.agent_map:
        if item.id in holders:
            held.setdefault(holders[item.id], []).append(item)
    return held


def _covering(op: str, running: set[str], held: Mapping[str, Sequence[MapDirection]]) -> tuple[str, ...]:
    """The ``running`` branches that work on ``op``, and each agent branch that holds a direction naming it, named
    with the ids of those directions."""

    shown = {branch: branch for branch in running}
    for branch, directions in held.items():
        ids = [item.id for item in directions if direction_names_op(item, op)]
        if ids:
            shown[branch] = f"{branch} (agent map, {', '.join(ids)})"
    return tuple(shown[branch] for branch in sorted(shown))


def _focused(snapshot: BlackboardSnapshot) -> dict[str, list[BranchNode]]:
    """The specialist branches this session opened with a focus, by the op they focus on."""

    focused: dict[str, list[BranchNode]] = {}
    for node in snapshot.lineage.branches:
        if node.focus and node.branch != INTEGRATION_BRANCH:
            focused.setdefault(node.focus, []).append(node)
    return focused


@dataclass(frozen=True)
class StoppedOnFocus:
    """A stopped branch opened on a focus, with its latest EXHAUSTED record that is not refused."""

    node: BranchNode
    exhausted: Exhausted | None

    @property
    def gave_up_on(self) -> Exhausted | None:
        """The record the branch's give-up quotes as its last words, ``None`` when it stopped any other way: by the
        judge, at the session's end, after crashes, or giving up without a record."""

        record = self.exhausted
        return record if record is not None and (self.node.stop_reason or "").endswith(record.summary()) else None


def stopped_on_focus(snapshot: BlackboardSnapshot, focus: str) -> tuple[StoppedOnFocus, ...]:
    """The stopped branches whose ``OPEN`` named ``focus``, newest first, each with its latest EXHAUSTED record."""

    stopped = [node for node in snapshot.lineage.branches if node.stop_reason is not None and node.focus == focus]
    stopped.sort(key=lambda node: node.stopped_at or 0.0, reverse=True)
    return tuple(
        StoppedOnFocus(node, latest_exhausted(record.entry for record in snapshot.branch_logs.get(node.branch, ())))
        for node in stopped
    )


def _crashed_out(snapshot: BlackboardSnapshot, ended: Sequence[BranchNode]) -> list[BranchNode]:
    """The ``ended`` branches that crashed out: their specialist gave up after crashes before any test of them was
    judged."""

    judged = {record.request.branch for record in snapshot.records if record.judged}
    return [node for node in ended if node.crashed_out and node.branch not in judged]


def _spent(snapshot: BlackboardSnapshot, op: str, focused: Sequence[BranchNode], head: str) -> FocusHistory | None:
    """The history of the ``focused`` branches of ``op`` when one gave up on it on a commit of ``head``'s recipe, or
    :data:`FAILED_OP_LIMIT` of those opened on one stopped without a commit, or :data:`CRASHED_OUT_FACTOR` times that
    many of them crashed out, else ``None``.
    A branch crashed out when its specialist gave up after crashes before any test of it was judged: it explored
    nothing of ``op``, so it counts only toward the higher limit, which keeps a session whose specialists crash at every
    launch from refilling the same op until EXPLORE ends."""

    lineage = snapshot.lineage
    record = next(
        (
            quoted
            for item in stopped_on_focus(snapshot, op)
            if (quoted := item.gave_up_on) is not None
            and quoted.why in _DONE
            and lineage.same_recipe(quoted.head, head)
        ),
        None,
    )
    committed = {commit.branch for commit in snapshot.committed}
    ended = [node for node in focused if node.stopped_at is not None and node.branch not in committed]
    crashed = _crashed_out(snapshot, ended)
    bare = [node for node in ended if node not in crashed]
    here = [sum(1 for node in nodes if lineage.same_recipe(node.start_commit, head)) for nodes in (bare, crashed)]
    if record is None and here[0] < FAILED_OP_LIMIT and here[1] < CRASHED_OUT_FACTOR * FAILED_OP_LIMIT:
        return None
    branches = {node.branch for node in focused}
    gains = [commit.gain_pct for commit in snapshot.committed if commit.branch in branches]
    return FocusHistory(len(focused), len(bare), len(gains), max(gains, default=None), record, len(crashed))


def open_areas(
    snapshot: BlackboardSnapshot,
    *,
    seconds_left: float,
    first_commit_minutes: float | None,
) -> OpenAreas:
    """The open areas of the session as it stands, with ``seconds_left`` of EXPLORE: ``first_commit_minutes`` is the
    median time a new branch took to its first commit."""

    integration = next((node for node in snapshot.lineage.branches if node.branch == INTEGRATION_BRANCH), None)
    head = integration.head_commit if integration is not None else ""
    profiled = profiled_commit(snapshot, head) if head else ""
    shares = snapshot.op_shares[profiled].largest(len(snapshot.op_shares[profiled].shares)) if profiled else ()
    ops = [OpenOp(op, op_family(op), share) for op, share in shares if share > 0]
    focused = _focused(snapshot)
    working = _working(snapshot)
    held = _held(snapshot)
    covered: dict[str, tuple[str, ...]] = {}
    spent: dict[str, FocusHistory] = {}
    for item in ops:
        nodes = focused.get(item.op, [])
        running = {node.branch for node in nodes if node.stopped_at is None} | working.get(item.family or "", set())
        if covering := _covering(item.op, running, held):
            covered[item.op] = covering
        elif (history := _spent(snapshot, item.op, nodes, head)) is not None:
            spent[item.op] = history
    left = max(0.0, seconds_left) / _MINUTE
    open_ops = tuple(item for item in ops if item.op not in covered and item.op not in spent)[:OPEN_OPS]
    unanalysed = _unanalysed(snapshot, head) if head and not profiled else ""
    return OpenAreas(profiled, open_ops, covered, spent, left, first_commit_minutes, head, unanalysed)


def judge_open_areas(
    snapshot: BlackboardSnapshot,
    history: Sequence[SearchTree],
    metric: str,
    *,
    seconds_left: float,
) -> OpenAreas:
    """Where a new branch could open this round, for the judge (:mod:`rsi.open_areas`), and whether one should open at
    all in the ``seconds_left`` of EXPLORE: the time a new branch takes to its first commit is the median the stall
    odds of the archived ``history`` read, and unknown without it. Pass the scoring's own history, as to
    :func:`judge_history`."""

    odds = session_stall_odds(snapshot, history, metric) if history else None
    first_commit = odds.first_commit_minutes if odds is not None else None
    return open_areas(snapshot, seconds_left=seconds_left, first_commit_minutes=first_commit)


__all__ = [
    "CRASHED_OUT_FACTOR",
    "FAILED_OP_LIMIT",
    "FocusHistory",
    "OPEN_OPS",
    "OpenAreas",
    "OpenOp",
    "StoppedOnFocus",
    "judge_open_areas",
    "open_areas",
    "stopped_on_focus",
]
