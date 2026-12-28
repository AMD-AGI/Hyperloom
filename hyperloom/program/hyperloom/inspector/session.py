# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One ``hyperloom run`` session directory as the Inspector reads it, through the readers of the modules that write it.

Every path comes from :class:`~hyperloom.session.layout.SessionLayout`; the run's facts from
:func:`~hyperloom.session.manifest.read_manifest`; the blackboard from an observer handle on it, which can
write nothing; the scheduler's decisions and the judge's calls from their JSONL logs, tailed. What the page shows of the
blackboard is projected onto the small view models here: tests, branches, measured rounds, the metric and baseline the
gate grades in, and LLM spend. Nothing here writes into the session directory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.changes import describe_change
from hyperloom.blackboard.knowledge.breakdown import agent_resources
from hyperloom.blackboard.knowledge.lessons import direction
from hyperloom.blackboard.local.blackboard import CLAIMS_DIR, SEGMENTS_DIR
from hyperloom.blackboard.local.segments import SEGMENT_SUFFIX
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.blackboard.records import (
    RESOURCES_RELATIVE_PATH,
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
from hyperloom.contracts.blackboard.vocab import UsageSource
from hyperloom.contracts.judgement import Judgement
from hyperloom.contracts.llm_prices import TokenCounts
from hyperloom.contracts.measurement import FailureClass, Validity
from hyperloom.rulegate.decision import Action, decide
from hyperloom.scheduling.decisions import DecisionKind, stopped_at
from hyperloom.session.layout import SessionLayout
from hyperloom.session.manifest import SessionManifest, read_manifest
from hyperloom.session.processes import SchedulerState, SchedulerStatus, newest_scheduler
from hyperloom.specialist.launch.reap_watch import newest_activity, specialist_activity_paths
from hyperloom.specialist.model_sessions import SESSION_DIR
from hyperloom_common.jsonio import read_json_strict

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
    """How a test went: in flight (requested and not measured yet: queued or running, which the session does not
    record), unfinished because the run ended before it was measured, measured the candidate, withdrawn, or failed, by
    the candidate or by the measurement's infrastructure, or for a reason the toolbox could not tell."""

    __test__ = False

    IN_FLIGHT = "in_flight"
    UNFINISHED = "unfinished"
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
            return cls.IN_FLIGHT
        if result.validity is Validity.SUCCEEDED:
            return cls.OK
        if result.validity is Validity.CANDIDATE_FAILED:
            return cls.CANDIDATE_FAILED
        return cls.INFRA_FAILED if result.failure_class is FailureClass.INFRA else cls.UNCLEAR


@dataclass(frozen=True)
class TestEntry:
    """One test as the page lists it. ``started_at`` and ``finished_at`` are when its measurement ran, as its result
    says (``None`` before the result, or when the result does not say); nothing the session records tells when a test
    in flight left the queue. ``change`` is what it changes in the recipe, then what for: a list cuts the end.
    ``judgement`` is the gate's and ``action`` what its commit table asks for on it (``None`` before it judged the
    test); what was done can differ, as ``conclusion`` says. ``retest_of`` is the test a retest repeats."""

    __test__ = False

    request_id: str
    branch: str
    kind: str
    purpose: str
    parent_commit: str
    change: str
    state: RequestState
    requested_at: float
    started_at: float | None
    finished_at: float | None
    measured_at: float | None
    judged_at: float | None
    withdrawn_at: float | None
    withdrawal_reason: str
    validity: str | None
    failure_class: str | None
    failure_reason: str | None
    health: TestHealth
    retest_of: str | None
    judgement: Judgement | None
    action: Action | None
    conclusion: str | None
    commit_id: str | None

    @classmethod
    def of(cls, record: TestRecord, snapshot: BlackboardSnapshot) -> TestEntry:
        request, result, judgement = record.request, record.result, record.judgement
        return cls(
            request_id=record.request_id,
            branch=request.branch_id,
            kind=request.kind.value,
            purpose=request.purpose.value,
            parent_commit=request.parent_commit,
            change=f"{describe_change(request.delta)}, for {direction(record, snapshot)}",
            state=RequestState.of(record),
            requested_at=record.requested_at,
            started_at=None if result is None else result.started_at,
            finished_at=None if result is None else result.finished_at,
            measured_at=record.measured_at,
            judged_at=record.judged_at,
            withdrawn_at=record.withdrawn_at,
            withdrawal_reason=record.withdrawal_reason,
            validity=None if result is None else result.validity.value,
            failure_class=None if result is None or result.failure_class is None else result.failure_class.value,
            failure_reason=None if result is None else result.failure_reason,
            health=TestHealth.of(record),
            retest_of=request.retest_of,
            judgement=judgement,
            action=None if judgement is None else decide(judgement),
            conclusion=None if record.conclusion is None else record.conclusion.value,
            commit_id=record.commit_id,
        )

    @property
    def done_at(self) -> float | None:
        """When its result or its withdrawal was recorded; ``None`` while it has neither."""
        return self.measured_at if self.measured_at is not None else self.withdrawn_at

    def ended_by(self, run_ended_at: float | None) -> TestEntry:
        """This test once the run has ended at *run_ended_at* (``None`` while it runs): one requested by then and still
        in flight is unfinished, as no result will come for it. One requested later, by the concurrency sweep after the
        close, in the same process or a ``conc-sweep`` started from a second one, stays in flight."""
        if run_ended_at is None or self.health is not TestHealth.IN_FLIGHT or self.requested_at > run_ended_at:
            return self
        return replace(self, health=TestHealth.UNFINISHED)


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
    up after crashing again and again, how many stalls it was held through, and, live while it is open, when its
    specialist last wrote its process log or its ``dsh`` session log."""

    branch: str
    origin: str
    opened_at: float
    stopped_at: float | None
    stop_reason: str | None
    crashed_out: bool
    probations: int
    head_commit: str
    last_output_at: float | None

    @classmethod
    def of(cls, node: BranchNode, last_output: Mapping[str, float]) -> BranchEntry:
        return cls(
            branch=node.branch,
            origin=node.origin.value,
            opened_at=node.opened_at,
            stopped_at=node.stopped_at,
            stop_reason=node.stop_reason,
            crashed_out=node.crashed_out,
            probations=len(node.probations),
            head_commit=node.head_commit,
            last_output_at=last_output.get(node.branch),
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
class GradedGain:
    """What the gate grades on: the session's metric and the root's baseline in it (``None`` until PRELUDE measured
    it)."""

    metric: str
    baseline: float | None

    @classmethod
    def of(cls, board: BoardView, metric: str) -> GradedGain:
        """The manifest's metric is the key the gate writes the baseline under."""
        baseline = None if board.baseline is None else board.baseline.values[metric]
        return cls(metric, baseline)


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
    usage: tuple[UsageTotal, ...]
    llm_usd: float
    gpu_hours: float
    held_card_hours: float

    @classmethod
    def now(cls, snapshot: BlackboardSnapshot, last_output: Mapping[str, float]) -> BoardView:
        return cls._of(snapshot, tuple(ClaimEntry.of(claim) for claim in snapshot.claims), last_output)

    @classmethod
    def past(cls, snapshot: BlackboardSnapshot) -> BoardView:
        return cls._of(snapshot, None, {})

    @classmethod
    def _of(
        cls, snapshot: BlackboardSnapshot, claims: tuple[ClaimEntry, ...] | None, last_output: Mapping[str, float]
    ) -> BoardView:
        return cls(
            at=snapshot.taken_at,
            tests=tuple(TestEntry.of(record, snapshot) for record in snapshot.records),
            claims=claims,
            branches=tuple(BranchEntry.of(node, last_output) for node in snapshot.lineage.branches),
            edges=branch_edges(snapshot.lineage, snapshot.committed),
            baseline=snapshot.baseline,
            commits=snapshot.committed,
            points=RoundPoint.all_of(snapshot.records),
            usage=UsageTotal.all_of(snapshot.llm_usage),
            llm_usd=snapshot.llm_usd,
            gpu_hours=snapshot.gpu_hours,
            held_card_hours=snapshot.held_card_hours,
        )


@dataclass(frozen=True)
class TestBar:
    """A test on its branch's lane, waiting from its request (``queued``) to ``start``, then running to ``end``. A
    measured test runs from its measurement's start to its finish; one whose result does not say, or that was
    withdrawn, from its request to its measurement or withdrawal; one without a result from its request to *until*."""

    __test__ = False

    request_id: str
    branch: str
    queued: float
    start: float
    end: float
    health: TestHealth

    @classmethod
    def at(cls, test: TestEntry, until: float) -> TestBar:
        """*until* is the clock for a test in flight, and the run's end for one it left unfinished."""
        end = test.finished_at if test.finished_at is not None else test.done_at
        start = test.started_at if test.started_at is not None else test.requested_at
        return cls(test.request_id, test.branch, test.requested_at, start, until if end is None else end, test.health)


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
    is none), as :func:`~hyperloom.blackboard.knowledge.breakdown.agent_resources` reads them; ``unreadable`` says why
    there are none when the runner's file is there and cannot be read."""

    specialists: tuple[Mapping, ...] = ()
    container: Mapping | None = None
    unreadable: str | None = None

    def at(self, clock: float) -> AgentResources:
        """What had been written by ``clock``."""
        container = self.container if self.container is not None and self.container["ts_unix"] <= clock else None
        return replace(
            self, specialists=tuple(row for row in self.specialists if row["ts_unix"] <= clock), container=container
        )


@dataclass(frozen=True)
class RunEnd:
    """How the run ended: at the time a stop decision or the report recorded, or the last result or withdrawal of the
    tests requested after it once each has one (``recorded``, :func:`_recorded_end`); or, for a scheduler that exited
    without either, at no recorded time; ``at`` is then its last activity: the session's latest record, or the
    scheduler's start if that is later."""

    at: float
    recorded: bool


def run_end(
    scheduler: SchedulerStatus | None,
    decisions: Sequence[Mapping],
    report: dict | None,
    last_activity: float | None,
    tests: Sequence[TestEntry],
) -> RunEnd | None:
    """How the run ended, live, or ``None`` while it runs or nobody can tell; *last_activity* is when the session
    last recorded anything.

    A stop or a report of an earlier leg stays on disk while a resumed leg runs, so only those after the newest
    scheduler's start end the run, as that scheduler's end does. Those end it too when the scheduler cannot be answered
    from here, as one in another environment, which ends nothing else; a damaged pid file names no newest scheduler and
    ends nothing. A session that records no scheduler has ended once its report is written.

    *tests* requested after the stop or the report, by the concurrency sweep after the close or a ``conc-sweep``
    started from a second process (which records no scheduler), still belong to the run: while the scheduler runs, one
    of them in flight keeps the run going, and the run ends at the latest of the stop or report and their results or
    withdrawals (:func:`_recorded_end`).
    """
    closed = float(report["closed_at"]) if report is not None else None
    if scheduler is None:
        return None if closed is None else _recorded_end(closed, tests)
    started = scheduler.started_at
    if started is None:
        return None
    after = [t for t in (stopped_at(decisions), closed) if t is not None and t > started]
    if after:
        recorded = max(after)
        running = scheduler.state is SchedulerState.RUNNING
        if running and any(t.requested_at > recorded and t.health is TestHealth.IN_FLIGHT for t in tests):
            return None
        return _recorded_end(recorded, tests)
    if scheduler.state is SchedulerState.ENDED:
        return RunEnd(started if last_activity is None else max(started, last_activity), recorded=False)
    return None


def _recorded_end(recorded: float, tests: Sequence[TestEntry]) -> RunEnd:
    """The end of a run whose stop or report was recorded at *recorded*: then, or, once every one of *tests* requested
    after it has been measured or withdrawn, when the last of them was. While one is in flight its end stays at
    *recorded*, so the others requested after it stay in flight too."""
    later = [test.done_at for test in tests if test.requested_at > recorded]
    done = [at for at in later if at is not None]
    return RunEnd(recorded if len(done) < len(later) else max([recorded, *done]), recorded=True)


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
        """The blackboard as it stands, claims and the open branches' last output included."""

        snapshot = asyncio.run(self._board.snapshot())
        return BoardView.now(snapshot, self._last_output(snapshot.lineage.branches))

    def _last_output(self, branches: Sequence[BranchNode]) -> dict[str, float]:
        """When each open branch's specialist last wrote what the runtime reads as its activity."""
        found = {}
        for node in branches:
            if node.stopped_at is None:
                workspace = self.layout.branch_dir(node.branch) / SESSION_DIR
                if (at := newest_activity(specialist_activity_paths(workspace))) is not None:
                    found[node.branch] = at
        return found

    def scheduler(self) -> SchedulerStatus | None:
        """The newest scheduler the session recorded, as this environment can answer for it."""

        return newest_scheduler(self.layout.pids)

    def agent_resources(self) -> AgentResources:
        """What the agent runner sampled so far. The shared reader takes a file it cannot open for no samples; the runner
        writes its file with mode 0600, which another account of the session's group cannot open, so that is told apart
        here."""

        path = self.layout.logs / RESOURCES_RELATIVE_PATH
        try:
            path.open("rb").close()
        except FileNotFoundError:
            return AgentResources()
        except OSError as exc:
            return AgentResources(
                unreadable=f"cannot read {path}: {exc.strerror}; what the agent runner sampled is not shown."
            )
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
    "EdgeKind",
    "GradedGain",
    "JsonlTail",
    "PhaseBand",
    "RequestState",
    "RoundPoint",
    "RunEnd",
    "RunSession",
    "TestBar",
    "TestEntry",
    "TestHealth",
    "UsageTotal",
    "branch_edges",
    "run_end",
]
