# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One ``hyperloom run`` session directory as the Inspector reads it, through the readers of the modules that write it.

Every path comes from :class:`~hyperloom_multibranch.scheduling.layout.SessionLayout`; the run's facts from
:func:`~hyperloom_multibranch.scheduling.manifest.read_manifest`; the blackboard from an observer handle on it, which can
write nothing; the scheduler's decisions and the judge's calls from their JSONL logs, tailed. What the page shows of the
blackboard is projected onto the small view models here: tests, branches, measured rounds, commits' graded gains and
LLM spend. Nothing here writes into the session directory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from hyperloom.agent_runtime.reap_watch import PROCESS_LOG_NAME
from hyperloom.contracts.measurement import FailureClass, Validity
from hyperloom_common.jsonio import read_json_strict
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.knowledge.breakdown import agent_resources
from hyperloom_multibranch.blackboard.local.blackboard import CLAIMS_DIR, SEGMENTS_DIR
from hyperloom_multibranch.blackboard.local.segments import SEGMENT_SUFFIX
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import (
    BaselineRecord,
    BlackboardSnapshot,
    BranchNode,
    Claim,
    CommittedCommit,
    LineageView,
    LlmUsage,
    LlmUsageRecord,
    TestRecord,
    priced_usd,
)
from hyperloom_multibranch.contracts.blackboard.vocab import UsageSource
from hyperloom_multibranch.contracts.llm_prices import TokenCounts
from hyperloom_multibranch.scheduling.decisions import DecisionKind, stopped_at
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.manifest import SessionManifest, read_manifest
from hyperloom_multibranch.scheduling.processes import SchedulerState, SchedulerStatus, newest_scheduler
from hyperloom_multibranch.specialist.agent_session import SPECIALIST_LOST_AFTER_S
from hyperloom_multibranch.specialist.model_sessions import SESSION_DIR

log = logging.getLogger(__name__)

#: The name the Inspector's observer handle on the blackboard reads as.
INSPECTOR = "inspector"


@dataclass
class JsonlTail:
    """Yields only complete, new JSONL records; restarts if the file shrinks. ``skipped`` counts the complete lines
    that were no JSON object, each logged once."""

    path: Path
    offset: int = 0
    skipped: int = 0

    def read_new(self) -> list[dict]:
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return []
        if size < self.offset:
            self.offset = self.skipped = 0
        if size == self.offset:
            return []
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            chunk = fh.read(size - self.offset)
        end = chunk.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        out = []
        for line in chunk[: end + 1].splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                rec = None
            if isinstance(rec, dict):
                out.append(rec)
            else:
                self.skipped += 1
                log.warning("inspector: skipping a line of %s that is no JSON object", self.path)
        return out


class RequestState(str, Enum):
    """Where a test stands: requested and not yet measured, measured, judged by the gate, or withdrawn unmeasured."""

    IN_FLIGHT = "in_flight"
    MEASURED = "measured"
    JUDGED = "judged"
    WITHDRAWN = "withdrawn"

    @classmethod
    def of(cls, record: TestRecord) -> RequestState:
        if record.withdrawn_at is not None:
            return cls.WITHDRAWN
        if record.result is None:
            return cls.IN_FLIGHT
        return cls.MEASURED if record.judged_at is None else cls.JUDGED


class TestHealth(str, Enum):
    """How a test went: still running, measured the candidate, withdrawn, or failed, by the candidate or by the
    measurement's infrastructure, or for a reason the toolbox could not tell."""

    __test__ = False

    RUNNING = "running"
    OK = "ok"
    WITHDRAWN = "withdrawn"
    CANDIDATE_FAILED = "candidate_failed"
    INFRA_FAILED = "infra_failed"
    UNCLEAR = "unclear"

    @classmethod
    def of(cls, record: TestRecord) -> TestHealth:
        result = record.result
        if record.withdrawn_at is not None:
            return cls.WITHDRAWN
        if result is None:
            return cls.RUNNING
        if result.validity is Validity.SUCCEEDED:
            return cls.OK
        if result.validity is Validity.CANDIDATE_FAILED:
            return cls.CANDIDATE_FAILED
        return cls.INFRA_FAILED if result.failure_class is FailureClass.INFRA else cls.UNCLEAR


@dataclass(frozen=True)
class TestEntry:
    """One test as the page lists it."""

    __test__ = False

    request_id: str
    branch: str
    kind: str
    purpose: str
    parent_commit: str
    state: RequestState
    requested_at: float
    measured_at: float | None
    judged_at: float | None
    withdrawn_at: float | None
    withdrawal_reason: str
    validity: str | None
    failure_class: str | None
    failure_reason: str | None
    health: TestHealth
    conclusion: str | None
    commit_id: str | None

    @classmethod
    def of(cls, record: TestRecord) -> TestEntry:
        request, result = record.request, record.result
        return cls(
            request_id=record.request_id,
            branch=request.branch_id,
            kind=request.kind.value,
            purpose=request.purpose.value,
            parent_commit=request.parent_commit,
            state=RequestState.of(record),
            requested_at=record.requested_at,
            measured_at=record.measured_at,
            judged_at=record.judged_at,
            withdrawn_at=record.withdrawn_at,
            withdrawal_reason=record.withdrawal_reason,
            validity=None if result is None else result.validity.value,
            failure_class=None if result is None or result.failure_class is None else result.failure_class.value,
            failure_reason=None if result is None else result.failure_reason,
            health=TestHealth.of(record),
            conclusion=None if record.conclusion is None else record.conclusion.value,
            commit_id=record.commit_id,
        )


@dataclass(frozen=True)
class ClaimEntry:
    """A claim in force as its holder sees it."""

    holder: str
    parent_commit: str
    status: str
    request_id: str | None
    acquired_at: float
    expires_at: float

    @classmethod
    def of(cls, claim: Claim) -> ClaimEntry:
        key, status = claim.key, claim.status.value
        return cls(claim.holder, key.parent_commit, status, claim.request_id, claim.acquired_at, claim.expires_at)


#: The roles that write the blackboard besides the branches' specialists, drawn as fixed nodes of the branch graph.
WRITERS = (Role.SCHEDULER, Role.GATE, Role.INTEGRATOR, Role.TOOLBOX)


@dataclass(frozen=True)
class BranchEntry:
    """A branch as the page draws it, its lane and its health: whether and why it stopped, whether its specialist gave
    up after crashing again and again, how many stalls it was held through, and, live, whether its specialist's log has
    been silent longer than the runtime gives a session before it counts as lost."""

    branch: str
    origin: str
    opened_at: float
    stopped_at: float | None
    stop_reason: str | None
    crashed_out: bool
    probations: int
    head_commit: str
    silent: bool

    @classmethod
    def of(cls, node: BranchNode, silent: frozenset[str]) -> BranchEntry:
        return cls(
            branch=node.branch,
            origin=node.origin.value,
            opened_at=node.opened_at,
            stopped_at=node.stopped_at,
            stop_reason=node.stop_reason,
            crashed_out=node.crashed_out,
            probations=len(node.probations),
            head_commit=node.head_commit,
            silent=node.branch in silent,
        )


class EdgeKind(str, Enum):
    FORK = "fork"
    MERGE = "merge"


@dataclass(frozen=True)
class BranchEdge:
    """``target`` forked from ``source`` at ``commit``, or ``source``'s ``commit`` merged into ``target``, at ``at``."""

    source: str
    target: str
    kind: EdgeKind
    commit: str
    at: float


def branch_edges(lineage: LineageView, committed: Sequence[CommittedCommit]) -> tuple[BranchEdge, ...]:
    """The forks and merges of the branch tree, in time order. A branch opened on a commit forks from the branch that
    made the commit, unless its opening names another."""
    by_id = {node.commit_id: node for node in lineage.commits}
    edges = []
    for branch in lineage.branches:
        start = by_id.get(branch.start_commit)
        source = branch.from_branch or (start.branch if start is not None else "")
        if source and source != branch.branch:
            edges.append(BranchEdge(source, branch.branch, EdgeKind.FORK, branch.start_commit, branch.opened_at))
    for commit in committed:
        if commit.merged_into is not None:
            merge = by_id[commit.merged_into]
            edges.append(BranchEdge(commit.branch, merge.branch, EdgeKind.MERGE, commit.commit_id, merge.at))
    return tuple(sorted(edges, key=lambda edge: edge.at))


@dataclass(frozen=True)
class RoundPoint:
    """One measured round of a test that succeeded: the concurrency it ran at and its report's metrics, under the
    report's own names (:class:`~hyperloom.contracts.measurement.RoundValue`)."""

    request_id: str
    branch: str
    concurrency: int | None
    metrics: Mapping[str, float]

    @classmethod
    def all_of(cls, records: Sequence[TestRecord]) -> tuple[RoundPoint, ...]:
        return tuple(
            cls(record.request_id, record.request.branch_id, measured.concurrency, dict(measured.metrics))
            for record in records
            if record.result is not None and record.result.validity is Validity.SUCCEEDED
            for measured in record.result.rounds
            if measured.phase == "measure"
        )


@dataclass(frozen=True)
class CommitGain:
    """A commit and the gain over its parent commit, in percent, the gate graded its test with at ``at``."""

    commit_id: str
    branch: str
    parent_commit: str
    request_id: str
    gain_pct: float
    merged_into: str | None
    at: float

    @classmethod
    def all_of(cls, committed: Sequence[CommittedCommit], records: Sequence[TestRecord]) -> tuple[CommitGain, ...]:
        judged = {record.request_id: record.judged_at for record in records}
        gains = []
        for commit in committed:
            at = judged[commit.request_id]
            assert at is not None  # nosec B101 - a commit is recorded by the judgement of its test
            gains.append(
                cls(
                    commit.commit_id,
                    commit.branch,
                    commit.parent_commit,
                    commit.request_id,
                    commit.gain_pct,
                    commit.merged_into,
                    at,
                )
            )
        return tuple(sorted(gains, key=lambda gain: gain.at))


@dataclass(frozen=True)
class GradedGain:
    """What the gate grades on: the session's metric, the root's baseline in it (``None`` until PRELUDE measured it)
    and each commit's graded gain."""

    metric: str
    baseline: float | None
    commits: tuple[CommitGain, ...]

    @classmethod
    def of(cls, board: BoardView, metric: str) -> GradedGain:
        """The manifest's metric is the key the gate writes the baseline under."""
        baseline = None if board.baseline is None else board.baseline.values[metric]
        return cls(metric, baseline, board.gains)


@dataclass(frozen=True)
class UsageTotal:
    """What the LLM of one source spent for one branch (``""`` for the scheduler's own): the tokens of every row, the
    dollars of the priced ones and how many rows were of a model the price sheet does not list, which add no dollars."""

    branch: str
    source: UsageSource
    rows: int
    unpriced_rows: int
    cost_usd: float
    tokens: TokenCounts

    @classmethod
    def all_of(cls, usage: Sequence[LlmUsageRecord]) -> tuple[UsageTotal, ...]:
        groups: dict[tuple[str, UsageSource], list[LlmUsage]] = {}
        for record in usage:
            groups.setdefault((record.usage.branch, record.usage.source), []).append(record.usage)
        return tuple(
            cls(
                branch,
                source,
                len(rows),
                sum(row.cost_usd is None for row in rows),
                priced_usd(rows),
                sum((row.tokens for row in rows), TokenCounts()),
            )
            for (branch, source), rows in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1].value))
        )


@dataclass(frozen=True)
class BoardView:
    """What the page shows of the blackboard as it stood at ``at``. ``claims`` is ``None`` for a view of the past: the
    claim files keep only each claim's current generation. Two views of the same facts are equal whenever they were
    taken."""

    at: float = field(compare=False)
    tests: tuple[TestEntry, ...]
    claims: tuple[ClaimEntry, ...] | None
    branches: tuple[BranchEntry, ...]
    edges: tuple[BranchEdge, ...]
    baseline: BaselineRecord | None
    commits: tuple[CommittedCommit, ...]
    points: tuple[RoundPoint, ...]
    gains: tuple[CommitGain, ...]
    usage: tuple[UsageTotal, ...]
    llm_usd: float
    gpu_hours: float
    held_card_hours: float

    @classmethod
    def now(cls, snapshot: BlackboardSnapshot, silent: frozenset[str]) -> BoardView:
        return cls._of(snapshot, tuple(ClaimEntry.of(claim) for claim in snapshot.claims), silent)

    @classmethod
    def past(cls, snapshot: BlackboardSnapshot) -> BoardView:
        return cls._of(snapshot, None, frozenset())

    @classmethod
    def _of(
        cls, snapshot: BlackboardSnapshot, claims: tuple[ClaimEntry, ...] | None, silent: frozenset[str]
    ) -> BoardView:
        return cls(
            at=snapshot.taken_at,
            tests=tuple(TestEntry.of(record) for record in snapshot.records),
            claims=claims,
            branches=tuple(BranchEntry.of(node, silent) for node in snapshot.lineage.branches),
            edges=branch_edges(snapshot.lineage, snapshot.committed),
            baseline=snapshot.baseline,
            commits=snapshot.committed,
            points=RoundPoint.all_of(snapshot.records),
            gains=CommitGain.all_of(snapshot.committed, snapshot.records),
            usage=UsageTotal.all_of(snapshot.llm_usage),
            llm_usd=snapshot.llm_usd,
            gpu_hours=snapshot.gpu_hours,
            held_card_hours=snapshot.held_card_hours,
        )


@dataclass(frozen=True)
class TestBar:
    """A test on its branch's lane, from its request to its measurement or withdrawal, or to ``clock`` while it runs."""

    __test__ = False

    request_id: str
    branch: str
    start: float
    end: float
    health: TestHealth

    @classmethod
    def at(cls, test: TestEntry, clock: float) -> TestBar:
        end = test.measured_at if test.measured_at is not None else test.withdrawn_at
        return cls(test.request_id, test.branch, test.requested_at, clock if end is None else end, test.health)


@dataclass(frozen=True)
class PhaseBand:
    """A phase the scheduler entered at ``start``, until the next one began; ``end`` is ``None`` for the current one."""

    phase: str
    start: float
    end: float | None

    @classmethod
    def all_of(cls, decisions: Sequence[Mapping]) -> tuple[PhaseBand, ...]:
        phases = [(row["reason"], float(row["at"])) for row in decisions if row["kind"] == DecisionKind.PHASE.value]
        return tuple(
            cls(phase, start, phases[i + 1][1] if i + 1 < len(phases) else None)
            for i, (phase, start) in enumerate(phases)
        )


@dataclass(frozen=True)
class AgentResources:
    """What the agent runner sampled: a row per specialist run, and the container's last reading (``None`` while there
    is none), as :func:`~hyperloom_multibranch.blackboard.knowledge.breakdown.agent_resources` reads them."""

    specialists: tuple[Mapping, ...] = ()
    container: Mapping | None = None

    def at(self, clock: float) -> AgentResources:
        """What had been written by ``clock``."""
        container = self.container if self.container is not None and self.container["ts_unix"] <= clock else None
        return AgentResources(tuple(row for row in self.specialists if row["ts_unix"] <= clock), container)


def run_ended_at(scheduler: SchedulerStatus | None, decisions: Sequence[Mapping], report: dict | None) -> float | None:
    """When the run ended, live, or ``None`` while it runs or nobody can tell.

    A stop or a report of an earlier leg stays on disk while a resumed leg runs, so only those after the newest
    scheduler's start end the run, as that scheduler's end does; a scheduler that cannot be answered from here ends
    nothing. A session that records no scheduler has ended once its report is written.
    """
    closed = float(report["closed_at"]) if report is not None else None
    if scheduler is None:
        return closed
    if scheduler.state not in (SchedulerState.RUNNING, SchedulerState.ENDED):
        return None
    started = scheduler.started_at
    assert started is not None  # nosec B101 - only a damaged pid file gives no start, and its state is unknown
    after = [t for t in (stopped_at(decisions), closed) if t is not None and t > started]
    if after:
        return max(after)
    if scheduler.state is SchedulerState.ENDED:
        return max([started, *(float(row["at"]) for row in decisions[-1:])])
    return None


class RunSession:
    """The readers of one session directory. Only one thread may use an instance: the blackboard handle's fold and its
    segment cache are not locked."""

    def __init__(self, root: Path) -> None:
        self.layout = SessionLayout(Path(root))
        self._board = LocalBlackboard(self.layout.blackboard, Writer(Role.OBSERVER, INSPECTOR))
        self._decisions = JsonlTail(self.layout.decisions)
        self._judge = JsonlTail(self.layout.judge)
        self._unreadable: dict[str, str] = {}

    def manifest(self) -> SessionManifest:
        """The run's manifest; raises as :func:`read_manifest` does."""

        return read_manifest(self.layout.manifest)

    def new_decisions(self) -> list[dict]:
        """The scheduler's decisions written since the last call."""

        return self._decisions.read_new()

    def new_judge_calls(self) -> list[dict]:
        """The judge's exchanges written since the last call."""

        return self._judge.read_new()

    def report(self) -> dict | None:
        """``MB-report.json`` once CLOSE has written it."""

        if not self.layout.report.is_file():
            return None
        return read_json_strict(self.layout.report, require_dict=True)

    def board_now(self) -> BoardView:
        """The blackboard as it stands, claims and silent branches included."""

        snapshot = asyncio.run(self._board.snapshot())
        return BoardView.now(snapshot, self._silent(snapshot.lineage.branches))

    def _silent(self, branches: Sequence[BranchNode]) -> frozenset[str]:
        """The open branches whose specialist's log has not grown for longer than a session may stay silent."""
        now, silent = time.time(), set()
        for node in branches:
            log_path = self.layout.branch_dir(node.branch) / SESSION_DIR / PROCESS_LOG_NAME
            try:
                quiet = now - log_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if node.stopped_at is None and quiet > SPECIALIST_LOST_AFTER_S:
                silent.add(node.branch)
        return frozenset(silent)

    def scheduler(self) -> SchedulerStatus | None:
        """The newest scheduler the session recorded, as this environment can answer for it."""

        return newest_scheduler(self.layout.pids)

    def agent_resources(self) -> AgentResources:
        """What the agent runner sampled so far."""

        found = agent_resources(self.layout.logs)
        specialists = found.get("specialist_resources", [])
        container = found.get("container_resources")
        # The reader types its values as ``object``; they are the rows it read.
        assert isinstance(specialists, list) and (container is None or isinstance(container, dict))  # nosec B101
        return AgentResources(tuple(specialists), container)

    def board_at(self, at: float) -> BoardView:
        """The blackboard as it stood at ``at``."""

        return BoardView.past(asyncio.run(self._board.snapshot_at(at)))

    @property
    def board_last_entry_at(self) -> float | None:
        """When the blackboard's latest entry was written; ``None`` while it holds none."""

        return self._board.last_entry_at

    @property
    def skipped_rows(self) -> int:
        """Rows of the blackboard and of the two logs that could not be read and are not shown."""

        return self._board.skipped_rows + self._decisions.skipped + self._judge.skipped

    def unreadable(self) -> tuple[str, ...]:
        """Why parts of the blackboard cannot be read, one sentence per path, from opening every segment and listing the
        claims folder. The blackboard reads a segment it cannot open as empty and keeps that until the file changes, so
        a path once found stays reported for the life of this reader."""

        for error in _open_failures(self.layout.blackboard):
            self._unreadable.setdefault(
                str(error.filename),
                f"cannot read {error.filename}: {error.strerror}; what it holds is not shown. Fix its permissions and "
                "restart the Inspector.",
            )
        return tuple(self._unreadable.values())


def _open_failures(blackboard: Path) -> Iterator[OSError]:
    segments = blackboard / SEGMENTS_DIR
    try:
        names = sorted(name for name in os.listdir(segments) if name.endswith(SEGMENT_SUFFIX))
    except FileNotFoundError:
        names = []
    except OSError as exc:
        yield exc
        names = []
    for name in names:
        try:
            with (segments / name).open("rb"):
                pass
        except OSError as exc:
            yield exc
    try:
        os.listdir(blackboard / CLAIMS_DIR)
    except FileNotFoundError:
        return  # no claim has been taken yet
    except OSError as exc:
        yield exc


__all__ = [
    "INSPECTOR",
    "WRITERS",
    "AgentResources",
    "BoardView",
    "BranchEdge",
    "BranchEntry",
    "ClaimEntry",
    "CommitGain",
    "EdgeKind",
    "GradedGain",
    "JsonlTail",
    "PhaseBand",
    "RequestState",
    "RoundPoint",
    "RunSession",
    "TestBar",
    "TestEntry",
    "TestHealth",
    "UsageTotal",
    "branch_edges",
    "run_ended_at",
]
