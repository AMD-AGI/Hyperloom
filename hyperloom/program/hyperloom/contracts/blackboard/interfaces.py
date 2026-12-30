# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The blackboard as the other multi-branch modules call it: one protocol per interface.

The modules are written in parallel against these protocols. The local blackboard implements all of them and is the
fake the end-to-end skeleton runs on; the blackboard server's client will be the second implementation. Every method is
a coroutine, so callers keep their code when the blackboard moves behind a server.

A write checks the role of the caller's :class:`~hyperloom.contracts.blackboard.records.Writer` and raises
:class:`WriterNotAllowed` when that role does not own the state; reads are open to every role.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from hyperloom.contracts.recipe import RecipeDelta

from hyperloom.contracts.branch_log import BranchLogEntry, BranchLogType
from hyperloom.contracts.intent import Intent
from hyperloom.contracts.measurement import TestRequest, TestResult
from hyperloom.contracts.blackboard.records import (
    BaselineRecord,
    BranchLogRecord,
    BranchProgress,
    BuildNotice,
    CardHold,
    Claim,
    ClaimKey,
    CommittedCommit,
    DedupAnswer,
    InboxPage,
    JudgementWrite,
    Learning,
    LearningRecord,
    LeaseEnd,
    LeaseStart,
    LineageEvent,
    LlmUsage,
    LlmUsageRecord,
    ManifestFingerprint,
    MapDirection,
    MergeAttempt,
    BlackboardSnapshot,
    OpShares,
    OwnMerge,
    QuarantineEvent,
    RecordedValue,
    RegressionCase,
    SearchHit,
    SessionProfile,
    StartupBrief,
    TestRecord,
    ToolResultPointer,
    Withdrawal,
)


class BlackboardError(Exception):
    """Base of every error the blackboard raises."""


class WriterNotAllowed(BlackboardError, PermissionError):
    """The caller's role, or its branch, does not own the state it tried to write."""


class _DedupRefusal(BlackboardError):
    def __init__(self, answer: DedupAnswer) -> None:
        super().__init__(f"{answer.status.value}: {answer.key.intent_fingerprint} on {answer.key.parent_commit}")
        self.answer = answer


class ClaimHeld(_DedupRefusal):
    """Someone holds the key, or the same action is in progress on the state, or another branch is testing the intent
    on its own state; ``answer`` says who."""


class AlreadyTested(_DedupRefusal):
    """The action was measured on the state, or the intent was and no reason to repeat it was given."""


class CeilingTooLow(BlackboardError):
    """The intent's Amdahl ceiling is below the rule gate's bar: no speedup of its target alone could be kept.

    ``profiled`` is the op shares the blackboard holds on the intent's parent commit, if any, to pick a larger target.
    """

    def __init__(self, intent: Intent, ceiling_pct: float, bar_pct: float, profiled: OpShares | None) -> None:
        super().__init__(
            f"a target worth {intent.target_share_pct:.2f}% of GPU time on {intent.parent_commit} can gain at most "
            f"{ceiling_pct:.2f}%, below the bar of {bar_pct:.2f}%"
        )
        self.intent = intent
        self.ceiling_pct = ceiling_pct
        self.bar_pct = bar_pct
        self.profiled = profiled


class ClaimLost(BlackboardError):
    """The claim is no longer the caller's to renew, attach to or release."""


class UnknownRequest(BlackboardError, LookupError):
    """No test request has this ``request_id``."""


class ConflictingWrite(BlackboardError):
    """What the blackboard already holds says something else: the request, result or withdrawal of this ``request_id``,
    the recipe digest of this commit, or the start or stop of this branch."""


class NotRecorded(BlackboardError, LookupError):
    """The blackboard holds no such commit, baseline or record."""


class TestRecordSink(Protocol):
    """The toolbox: one row per test, written when it accepts the test and when the final result is in, or when it
    takes the test back unmeasured."""

    async def write_request(self, request: TestRequest) -> TestRecord: ...

    async def write_result(self, result: TestResult) -> TestRecord:
        """Store the final outcome; the claim the request measures is completed by it. A withdrawn test takes none."""

    async def write_withdrawal(self, withdrawal: Withdrawal) -> TestRecord:
        """Settle an unmeasured test and release the claim it carried; a measured test is not withdrawn."""

    async def notify_tool_result(self, pointer: ToolResultPointer) -> None:
        """Push a pointer to an asynchronous tool's result to the branch that asked for it."""

    async def notify_build(self, notice: BuildNotice) -> None:
        """Push a build's outcome to the branch of the test waiting on it, as that branch's ``build`` inbox item.

        Raises :class:`UnknownRequest` for a request the blackboard does not hold, and ``ValueError`` for a notice
        without its build's key or component or with another state than ``ready`` or ``failed``.
        """


class NodeHealth(Protocol):
    """The cards the toolbox recorded as lost, and their return to service, stored in the blackboard."""

    async def record_quarantine(self, event: QuarantineEvent) -> None: ...

    async def quarantined(self) -> tuple[QuarantineEvent, ...]:
        """Every node and GPU set taken out of service and not returned since."""


class LeaseSink(Protocol):
    """The toolbox's leases of cards outside the tests, stored in the blackboard: the one record of the card time they
    hold, which counts against the session's GPU budget."""

    async def record_lease_start(self, start: LeaseStart) -> None:
        """Keep a lease's grant, before the lease is handed out.

        Raises ``ValueError`` for a branch the lineage has not opened, a lease id already started, cards that do not
        add up, or a tool named for a lease that is not a tool's job, or none for one that is.
        """

    async def record_lease_end(self, end: LeaseEnd) -> None:
        """Keep cards of a lease going back to the pool; a card returned again keeps its first return.

        Raises ``ValueError`` for a lease never started or a card that is not the lease's.
        """

    async def card_holds(self) -> tuple[CardHold, ...]:
        """Every lease started, open or closed, in the order they started."""

    async def toolbox_seen_at(self) -> float | None:
        """When the toolbox last wrote to the blackboard, ``None`` before it ever did: a restarted toolbox closes the
        leases its predecessor left open at this time, ``toolbox_lost``."""


class JudgementSink(Protocol):
    """The rule gate for specialist branches and the integrator for the integration branch."""

    async def write_judgement(self, write: JudgementWrite) -> TestRecord:
        """Append a judgement; the latest one of a request is in force, earlier ones stay in the history.

        A commit keeps the recipe digest it was first recorded with; a judgement other than ``COMMITTED`` that names
        what it retracts is refused (``ValueError``).
        """

    async def record_merge_attempt(self, attempt: MergeAttempt) -> None: ...


class GateRecords(Protocol):
    """What the rule gate stores besides judgements."""

    async def write_baseline(self, record: BaselineRecord) -> None: ...

    async def write_remeasured(self, value: RecordedValue) -> None:
        """Record ``value`` as what its commit is worth where the session's tests run now: the commit's recorded value
        from here on, in place of the one the judgement that made it recorded.

        A session carried on to another node measures there the commits its next tests are judged against. The root
        is measured again as a baseline (:meth:`write_baseline`, whose latest record is the root's value), so the root
        is refused here (``ValueError``); a commit the blackboard does not hold raises ``NotRecorded``.
        """

    async def add_regression_case(self, case: RegressionCase) -> None: ...


class LineageSink(Protocol):
    """Branch starts and stops (the scheduler), splits (the rule gate) and re-roots (the specialist runtime)."""

    async def record_lineage(self, event: LineageEvent) -> None:
        """Start a branch once (``ROOT``, ``OPEN`` or ``SPLIT``) and stop it once; the same event again is a no-op.

        A split starts its branch, so the branch takes no ``OPEN`` after it. Another start of a started branch, another
        stop of a stopped one or a second root raises :class:`ConflictingWrite`; stopping a branch that never started
        raises :class:`NotRecorded`. A running branch may be re-rooted (``REROOT``) as often as its runtime moves it,
        by that runtime alone and onto an integration commit the blackboard recorded: re-rooting a stopped branch raises
        :class:`ConflictingWrite`, one that never started or onto another commit :class:`NotRecorded`.
        """


class ClaimService(Protocol):
    """Same-state deduplication: the specialist runtime claims and renews, and the toolbox hands the claim to a test,
    whose record decides it from then on."""

    async def lookup(self, key: ClaimKey, action_fingerprint: str) -> DedupAnswer: ...

    async def acquire(self, intent: Intent, action_fingerprint: str, *, ttl_seconds: float, reason: str = "") -> Claim:
        """Claim ``intent`` for the caller's branch; ``reason`` overrides a suspected duplicate.

        Raises :class:`ClaimHeld` or :class:`AlreadyTested` with the answer that refused it, and :class:`CeilingTooLow`
        when the intent gives its target's share and the ceiling it puts on the gain is below the smallest
        ``threshold_pct`` of the baseline. Before a baseline there is no bar, and no intent is refused for its ceiling.
        """

    async def renew(self, key: ClaimKey, *, ttl_seconds: float) -> Claim:
        """Extend the caller's branch's claim no test carries yet; ``ClaimLost`` for any other claim."""

    async def attach_request(self, key: ClaimKey, request_id: str) -> Claim:
        """Hand the claim to the test ``request_id``; from then on the claim follows that test's record, held while the
        test is in flight, completed by its result, released by its withdrawal or a failed measurement, and nobody
        renews, releases or changes it. Attaching it to the same test again changes nothing.

        ``ClaimLost`` refuses an explore whose change another branch asked first to explore on the same commit, while
        that test is in flight or once it is measured; the claim stays with the request, and the toolbox then withdraws
        the request, which releases the claim.
        """

    async def release(self, key: ClaimKey) -> Claim:
        """Let go of the caller's branch's claim no test carries yet; ``ClaimLost`` for any other claim, a claim a test
        carries among them: it ends with that test."""

    async def release_branch(self, branch: str) -> tuple[Claim, ...]:
        """Release every claim a stopped branch holds that no test carries yet, and return them; a claim a test carries
        stays with that test, which may run on after the stop."""


class BranchLogStore(Protocol):
    """The specialist runtime's long-term memory; only a branch's own runtime appends to it."""

    async def append_branch_log(self, entry: BranchLogEntry) -> BranchLogRecord: ...

    async def branch_log(
        self, branch: str, *, kinds: frozenset[BranchLogType] = frozenset(), after: str = ""
    ) -> tuple[BranchLogRecord, ...]:
        """The branch's entries, oldest first, of ``kinds`` (all when empty), after the entry ``after``."""


class LearningStore(Protocol):
    """What the specialists learnt: a branch's own runtime appends its learnings, and every branch reads them all in
    the snapshot.

    An append raises ``ValueError`` for a learning too short, too long or too generic to help a later decision, and
    :class:`NotRecorded` when it cites a test or supersedes a learning the blackboard does not hold.
    """

    async def append_learning(self, learning: Learning) -> LearningRecord: ...


class AgentRecords(Protocol):
    """What an autonomous branch's runtime records of the third-party agent that drives it."""

    async def record_agent_manifest(self, branch: str, document: Mapping[str, object]) -> None:
        """Keep the manifest ``document`` of the agent driving ``branch``, once its preflight passed; only the branch's
        own runtime records it, and the blackboard drops every credential from it first."""


class UsageSink(Protocol):
    """What the LLMs cost: a branch's specialist runtime records each launch's spend, the scheduler its own."""

    async def record_llm_usage(self, usage: LlmUsage) -> LlmUsageRecord:
        """Keep one launch's or call's cost; a specialist runtime records only its own branch's, the scheduler only its
        own, with no branch."""


class Inbox(Protocol):
    """Pointers pushed to one branch; the tool layer turns polling into pushes."""

    async def poll(self, branch: str, cursor: str = "") -> InboxPage: ...


class ProgressQuery(Protocol):
    """What the scheduler reads."""

    async def progress(self) -> tuple[BranchProgress, ...]: ...


class CommitQuery(Protocol):
    """What the integrator and the rule gate read about commits."""

    async def committed(self) -> tuple[CommittedCommit, ...]:
        """Specialist commits, foundation fixes first, then by their own gain."""

    async def own_merges(self, commit_id: str) -> tuple[OwnMerge, ...]:
        """The merge attempts made for ``commit_id`` itself, alone or in a bundle, the latest last; none of those that
        carried it for a commit built on it."""

    async def recorded_value(self, commit_id: str) -> RecordedValue: ...

    async def baseline(self) -> BaselineRecord: ...

    async def baselines(self) -> tuple[BaselineRecord, ...]:
        """Every baseline the rule gate wrote, the oldest first: PRELUDE's, and each one a later leg measured again
        on the node it ran on. The last is :meth:`baseline`."""

    async def regression_cases_for(self, commit_id: str) -> tuple[RegressionCase, ...]:
        """The reproduction cases of every fix ``commit_id`` builds on."""


class StartupBriefProvider(Protocol):
    async def startup_brief(self, start_commit: str) -> StartupBrief: ...


@runtime_checkable
class DirectionNotes(Protocol):
    """A brief provider that says what is known of the family a claimed direction falls in, for the claim's reply; an
    empty note says nothing."""

    async def direction_note(self, intent: Intent, delta: RecipeDelta) -> str: ...


class SessionRecords(Protocol):
    """What the session is, what it ran with and the agent map of its directions; the scheduler writes all three, the
    profile once at PRELUDE."""

    async def write_session_profile(self, profile: SessionProfile) -> None: ...

    async def session_profile(self) -> SessionProfile:
        """The latest profile; raises :class:`NotRecorded` before PRELUDE wrote one."""

    async def write_manifest_fingerprint(self, fingerprint: ManifestFingerprint) -> None: ...

    async def write_agent_map(self, directions: Sequence[MapDirection]) -> None:
        """Keep the agent map, its ``directions`` in the map's order; the latest map written is in force. Raises
        ``ValueError`` for a direction without an id or with the id of another."""


class SnapshotQuery(Protocol):
    """Everything at once, for the blackboard owner's own consumers: the RSI and the exports."""

    async def snapshot(self) -> BlackboardSnapshot: ...


class RecordSearch(Protocol):
    """Record lookups a specialist makes through the tool layer."""

    async def search(self, query: str, *, limit: int = 20) -> tuple[SearchHit, ...]:
        """Entries matching ``query``: ``,`` separates alternatives, ``&`` joins terms that must all appear."""

    async def record(self, request_id: str) -> TestRecord: ...

    async def profiles(self, commit_id: str) -> tuple[TestRecord, ...]:
        """The profile tests of ``commit_id``'s recipe that produced an artifact: its own, and those of another commit
        of the same recipe digest that changed nothing."""

    async def op_shares(self, commit_id: str) -> OpShares | None:
        """The latest op shares a tool reported on ``commit_id``, else on a commit of the same recipe digest,
        which runs the same ops; ``None`` when no commit of its recipe was analysed."""

    async def baseline(self) -> BaselineRecord:
        """The PRELUDE baseline the rule gate measured; raises :class:`NotRecorded` before it wrote one."""


class Blackboard(
    TestRecordSink,
    NodeHealth,
    LeaseSink,
    JudgementSink,
    GateRecords,
    LineageSink,
    ClaimService,
    BranchLogStore,
    LearningStore,
    AgentRecords,
    UsageSink,
    Inbox,
    ProgressQuery,
    CommitQuery,
    StartupBriefProvider,
    RecordSearch,
    SessionRecords,
    SnapshotQuery,
    Protocol,
):
    """Every interface at once: what one blackboard handle offers."""


__all__ = [
    "AgentRecords",
    "AlreadyTested",
    "BranchLogStore",
    "CeilingTooLow",
    "ClaimHeld",
    "ClaimLost",
    "ClaimService",
    "CommitQuery",
    "ConflictingWrite",
    "DirectionNotes",
    "GateRecords",
    "Inbox",
    "JudgementSink",
    "LearningStore",
    "LeaseSink",
    "LineageSink",
    "NodeHealth",
    "NotRecorded",
    "Blackboard",
    "BlackboardError",
    "ProgressQuery",
    "RecordSearch",
    "SessionRecords",
    "SnapshotQuery",
    "StartupBriefProvider",
    "TestRecordSink",
    "UnknownRequest",
    "UsageSink",
    "WriterNotAllowed",
]
