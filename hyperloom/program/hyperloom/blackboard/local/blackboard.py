# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One participant's handle on a session's blackboard directory, implementing every blackboard protocol.

The directory holds ``segments/`` (one append-only file per handle) and ``claims/`` (claim generations), and works the
same on a local disk and on a shared NFS folder. A handle writes as one :class:`Writer`, and each write checks that the
writer's role owns the state it writes: test requests, results and withdrawals the toolbox, specialist-branch
judgements the rule gate, integration-branch judgements and merge attempts the integrator, branch starts and stops the
scheduler, claims, branch logs and learnings the specialist runtime of that branch. The toolbox attaches a claim to a
test, and the test's record decides the claim from then on; the scheduler releases a stopped branch's claims no test
carries yet.
"""

from __future__ import annotations

import bisect
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

from hyperloom.contracts.recipe import DIGEST_PREFIX, RecipeDelta
from hyperloom.contracts.intent import Intent, intent_fingerprint
from hyperloom.contracts.blackboard.interfaces import (
    AlreadyTested,
    BranchLogStore,
    CeilingTooLow,
    ClaimHeld,
    ClaimLost,
    ClaimService,
    CommitQuery,
    ConflictingWrite,
    GateRecords,
    Inbox,
    JudgementSink,
    LearningStore,
    LeaseSink,
    LineageSink,
    NodeHealth,
    BlackboardError,
    NotRecorded,
    ProgressQuery,
    RecordSearch,
    SessionRecords,
    SnapshotQuery,
    StartupBriefProvider,
    TestRecordSink,
    UsageSink,
    WriterNotAllowed,
)
from hyperloom.contracts.branch_log import BranchLogEntry, BranchLogType
from hyperloom.contracts.measurement import Purpose, TestRequest, TestResult, Validity
from hyperloom.contracts.blackboard.records import (
    JudgementWrite,
    LESSON_ID,
    REPLAY_TARGET,
    AgentManifestRecord,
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
    Writer,
    amdahl_ceiling_pct,
    is_lesson_id,
)
from hyperloom.contracts.blackboard.vocab import (
    COMMITTING,
    INTEGRATION_BRANCH,
    INTEGRATION_CONCLUSIONS,
    LINEAGE_STARTS,
    LINEAGE_WRITERS,
    BranchDriver,
    BuildOutcome,
    ClaimStatus,
    CommitOrigin,
    Conclusion,
    DedupStatus,
    LeaseEndReason,
    LeaseKind,
    LineageKind,
    MergeOutcome,
    Role,
    UsageSource,
)
from hyperloom.blackboard import codec
from hyperloom.blackboard.local import feeds, views
from hyperloom.blackboard.local.agent_manifest import SOURCE_FIELD, sanitized_manifest
from hyperloom.blackboard.local.feeds import BriefTriggers
from hyperloom.blackboard.local.claims import LeaseStore, LeaseTaken, effective
from hyperloom.blackboard.local.segments import (
    Entry,
    EntryKind,
    SegmentReader,
    SegmentWriter,
    clip_summary,
    make_writer_id,
    require_token,
)
from hyperloom.blackboard.local.state import AgentMapWrite, ClaimDecision, BlackboardState
from hyperloom.blackboard.local.unfinished import refused_replays, unfinished_leads

SEGMENTS_DIR = "segments"
CLAIMS_DIR = "claims"
_COMMIT_ID = "commit_id"
_FROM_COMMIT = "from_commit"
#: The fields each lineage event must name.
_LINEAGE_FIELDS: dict[LineageKind, tuple[str, ...]] = {
    LineageKind.ROOT: (_COMMIT_ID,),
    LineageKind.OPEN: (_FROM_COMMIT,),
    LineageKind.SPLIT: (_COMMIT_ID, _FROM_COMMIT, "from_branch"),
    LineageKind.STOP: (),
    LineageKind.REROOT: (_COMMIT_ID, _FROM_COMMIT),
    LineageKind.PROBATION: (),
    LineageKind.REOPEN: (),
}
#: The events that stop a branch and take it up again; the latest of them says whether it runs.
_STOP_TURNS = frozenset({LineageKind.STOP, LineageKind.REOPEN})
_RECIPE_DIGEST = re.compile(re.escape(DIGEST_PREFIX) + "[0-9a-f]{64}")
#: What a merge attempt without a test may say of itself.
_SKIPPED_OUTCOMES = (MergeOutcome.CONFLICT_SKIPPED, MergeOutcome.ALREADY_ON_HEAD)
LEARNING_MIN_CHARS = 20
LEARNING_MAX_CHARS = 600
#: Learnings too generic for a later decision to use.
GENERIC_LEARNINGS = frozenset(
    {"improve performance", "improve throughput", "optimize", "optimization", "test", "try", "it works", "no gain"}
)


def _check_learning(learning: Learning, state: BlackboardState) -> Learning:
    """``learning`` with its text trimmed and its direction, when it names none, its first cited test's; raises
    ``ValueError`` or :class:`NotRecorded` for what the store refuses."""

    content = " ".join(learning.content.split())
    if len(content) < LEARNING_MIN_CHARS or content.lower().rstrip(".") in GENERIC_LEARNINGS:
        raise ValueError(f"a learning says what was learnt, in at least {LEARNING_MIN_CHARS} characters: {content!r}")
    if len(content) > LEARNING_MAX_CHARS:
        raise ValueError(f"a learning is at most {LEARNING_MAX_CHARS} characters, got {len(content)}")
    unknown = [request_id for request_id in learning.request_ids if request_id not in state.requests]
    if unknown:
        raise NotRecorded(f"no test request {', '.join(unknown)}")
    _check_references(learning, state)
    trimmed = replace(learning, content=content, target=learning.target.strip(), mechanism=learning.mechanism.strip())
    return _directed(trimmed, state)


def _check_references(learning: Learning, state: BlackboardState) -> None:
    """What ``learning`` replaces or retires: its own branch's learning or a past session's lesson, the lesson only
    with this session's tests cited and never both at once."""

    if learning.retires is not None and not is_lesson_id(learning.retires):
        raise ValueError(f"retires names a past session's lesson, {LESSON_ID.pattern}, not {learning.retires!r}")
    if learning.retires is not None and learning.supersedes is not None:
        raise ValueError("a learning revises one lesson or retires one, not both")
    pooled = is_lesson_id(learning.supersedes) or learning.retires is not None
    if pooled and not learning.request_ids:
        raise ValueError("revising or retiring a past session's lesson cites this session's tests in request_ids")
    own = {record.entry_id for record in state.learnings if record.learning.branch == learning.branch}
    if learning.supersedes is not None and not pooled and learning.supersedes not in own:
        raise NotRecorded(f"branch {learning.branch} has no learning {learning.supersedes}")


def _directed(learning: Learning, state: BlackboardState) -> Learning:
    """``learning`` about its first cited test's direction when it names none of its own, so a learning a branch
    wrote about a test is found by the next claim of that direction."""

    if learning.target or learning.mechanism or not learning.request_ids:
        return learning
    intent = state.intents.get(state.requests[learning.request_ids[0]].intent_fingerprint)
    if intent is None:
        return learning
    return replace(learning, target=intent.target, mechanism=intent.mechanism, layer=learning.layer or intent.layer)


#: The action of a claim made before its change is written, as the role asks; it names no action, so two such claims
#: on one commit meet only by intent.
_NO_ACTION = RecipeDelta().fingerprint()


def _same_action(one: str | None, other: str | None) -> bool:
    return one == other and one != _NO_ACTION


def _claims_here(key: ClaimKey, action_fingerprint: str, live: Sequence[Claim]) -> list[Claim]:
    """The claims of ``live`` on ``key``'s commit, of ``key`` or of the same action, ``key``'s own first."""

    return sorted(
        (
            claim
            for claim in live
            if claim.key.parent_commit == key.parent_commit
            and (claim.key == key or _same_action(claim.action_fingerprint, action_fingerprint))
        ),
        key=lambda claim: claim.key != key,
    )


def _elsewhere(
    state: BlackboardState, key: ClaimKey, branch: str, live: Sequence[Claim]
) -> tuple[Claim | None, tuple[TestRecord, ...]]:
    """Another branch's claim of ``live`` on the intent of ``key`` and the other branches' tests of it in flight, on
    other states; what happens on the state of ``key`` itself the other answers say."""

    if _replays(state, key):
        return None, ()
    held = (
        claim
        for claim in live
        if claim.holder != branch
        and claim.key.intent_fingerprint == key.intent_fingerprint
        and claim.key.parent_commit != key.parent_commit
    )
    running = tuple(
        record
        for record in state.records()
        if record.in_flight
        and record.request.branch != branch
        and record.request.intent_fingerprint == key.intent_fingerprint
        and record.request.parent_commit != key.parent_commit
    )
    return next(held, None), running


def _same_change_tests(
    state: BlackboardState, parent_commit: str, action_fingerprint: str, branch: str
) -> list[TestRecord]:
    """Other branches' explores of the change ``action_fingerprint`` names on ``parent_commit``, in the order they were
    requested: one measurement of a change on a state answers them all, whatever intent each was claimed for."""

    return [
        record
        for record in state.records()
        if record.request.parent_commit == parent_commit
        and record.request.branch != branch
        and record.request.purpose is Purpose.EXPLORE
        and _same_action(record.request.action_fingerprint, action_fingerprint)
    ]


@dataclass(frozen=True)
class _Measured:
    """The measured tests a claim's answer reads: of its action on its commit, of its intent on its commit, and of its
    intent on other commits."""

    exact: tuple[TestRecord, ...]
    same_intent: tuple[TestRecord, ...]
    elsewhere: tuple[TestRecord, ...]


def _measured_for(state: BlackboardState, key: ClaimKey, action_fingerprint: str) -> _Measured:
    measured = [
        record for record in state.records() if record.measured and record.request.intent_fingerprint is not None
    ]
    here = [record for record in measured if record.request.parent_commit == key.parent_commit]
    return _Measured(
        tuple(record for record in here if _same_action(record.request.action_fingerprint, action_fingerprint)),
        tuple(record for record in here if record.request.intent_fingerprint == key.intent_fingerprint),
        tuple(
            record
            for record in measured
            if record.request.intent_fingerprint == key.intent_fingerprint
            and record.request.parent_commit != key.parent_commit
        ),
    )


def _tested_first(state: BlackboardState, request: TestRequest) -> list[TestRecord]:
    """Other branches' explores of ``request``'s change on its commit, requested before it and in flight or measured;
    none for a request that is not an explore."""

    if request.purpose is not Purpose.EXPLORE:
        return []
    position = {request_id: n for n, request_id in enumerate(state.requests)}
    mine = position[str(request.request_id)]
    same = _same_change_tests(state, request.parent_commit, request.action_fingerprint, request.branch)
    return [record for record in same if position[record.request_id] < mine and (record.in_flight or record.measured)]


def _refusal(answer: DedupAnswer, reason: str) -> BlackboardError | None:
    if answer.status in (DedupStatus.IN_PROGRESS, DedupStatus.TESTING_ELSEWHERE):
        return ClaimHeld(answer)
    if answer.status is DedupStatus.TESTED or (answer.status is DedupStatus.SUSPECTED and not reason.strip()):
        return AlreadyTested(answer)
    return None


def _replays(state: BlackboardState, key: ClaimKey) -> bool:
    known = state.intents.get(key.intent_fingerprint)
    return known is not None and known.fingerprint == intent_fingerprint(REPLAY_TARGET, known.mechanism, known.layer)


def _holders(answer: DedupAnswer) -> tuple[str, ...]:
    if answer.status is not DedupStatus.TESTING_ELSEWHERE:
        return ()
    held = (answer.claim.holder,) if answer.claim is not None else ()
    return tuple(sorted({*held, *(record.request.branch for record in answer.records)}))


def _bar_pct(state: BlackboardState) -> float | None:
    """The smallest gain the rule gate keeps, from the latest baseline; ``None`` before there is one."""

    return state.baselines[-1].bar_pct if state.baselines else None


def _ceiling_pct(intent: Intent) -> float | None:
    return amdahl_ceiling_pct(intent.target_share_pct) if intent.target_share_pct is not None else None


def _ceiling_refusal(state: BlackboardState, intent: Intent, bar_pct: float | None) -> CeilingTooLow | None:
    ceiling = _ceiling_pct(intent)
    if ceiling is None or bar_pct is None or ceiling >= bar_pct:
        return None
    return CeilingTooLow(intent, ceiling, bar_pct, state.shares_of(intent.parent_commit))


def _own_lease(claim: Claim) -> bool:
    """Whether ``claim`` is still its holder's own lease, to renew or release: held, and carried by no test yet."""

    return claim.status is ClaimStatus.HELD and claim.request_id is None


def _check_own_lease(claim: Claim) -> None:
    if claim.request_id is not None:
        raise ClaimLost(
            f"test {claim.request_id} carries the claim on {claim.key.parent_commit}; it ends with that test"
        )
    if not _own_lease(claim):
        raise ClaimLost(f"the claim on {claim.key.parent_commit} is {claim.status.value}")


def _released(claim: Claim, now: float) -> Claim:
    _check_own_lease(claim)
    return replace(claim, status=ClaimStatus.RELEASED, heartbeat_at=now)


def _check_lineage(event: LineageEvent) -> None:
    missing = [name for name in _LINEAGE_FIELDS[event.kind] if not getattr(event, name)]
    if missing:
        raise ValueError(f"a {event.kind.value} event needs {', '.join(missing)}")
    if event.kind in LINEAGE_STARTS and (event.kind is LineageKind.ROOT) != (event.branch == INTEGRATION_BRANCH):
        raise ValueError(f"the root commit, and only it, starts the {INTEGRATION_BRANCH} branch")
    if event.kind is LineageKind.REROOT and event.branch == INTEGRATION_BRANCH:
        raise ValueError(f"the {INTEGRATION_BRANCH} branch moves by its merges, never by a re-root")
    if event.kind is LineageKind.PROBATION and event.branch == INTEGRATION_BRANCH:
        raise ValueError(f"the {INTEGRATION_BRANCH} branch is never held on probation")
    if (event.kind is LineageKind.PROBATION) != (event.tests > 0):
        raise ValueError("a probation event, and only it, gives its branch tests, one at least")
    if event.recipe_digest is not None and event.kind is not LineageKind.ROOT:
        raise ValueError("only the root event names its commit's recipe digest; judgements name the others'")
    if event.driver is not BranchDriver.SPECIALIST and event.kind is not LineageKind.OPEN:
        raise ValueError(f"only an open event names who drives its branch, not a {event.kind.value} event")
    if event.focus and event.kind is not LineageKind.OPEN:
        raise ValueError(f"only an open event names its branch's focus, not a {event.kind.value} event")


def _new_lineage(state: BlackboardState, event: LineageEvent) -> bool:
    """Whether ``event`` adds to the lineage, unless :func:`_already_recorded`; raises when its branch already started,
    never began, or does not run as the event needs (:func:`_check_running`)."""

    recorded = [item for item in state.lineage if item.branch == event.branch]
    if _already_recorded(recorded, event):
        return False
    started = [item for item in recorded if item.kind in LINEAGE_STARTS]
    if event.kind in LINEAGE_STARTS:
        if started:
            raise ConflictingWrite(f"branch {event.branch} already started with a {started[0].kind.value} event")
    elif not started:
        raise NotRecorded(f"branch {event.branch} never started")
    else:
        _check_running(recorded, event)
    return True


def _already_recorded(recorded: list[LineageEvent], event: LineageEvent) -> bool:
    """Whether ``recorded``, its branch's events, already holds ``event``: a stop or a reopen as the latest turn, a
    probation as one on the same commit (once a stall), any other event at all."""

    if event.kind in _STOP_TURNS:
        turns = [item for item in recorded if item.kind in _STOP_TURNS]
        return bool(turns) and turns[-1] == event
    if event.kind is LineageKind.PROBATION:
        return any(item.kind is LineageKind.PROBATION and item.commit_id == event.commit_id for item in recorded)
    return event in recorded


def _check_running(recorded: list[LineageEvent], event: LineageEvent) -> None:
    """Raise unless ``event`` fits whether its started branch runs: a reopen needs it stopped, any other event running."""

    turns = [item for item in recorded if item.kind in _STOP_TURNS]
    stopped = bool(turns) and turns[-1].kind is LineageKind.STOP
    if event.kind is LineageKind.REOPEN and not stopped:
        raise ConflictingWrite(f"branch {event.branch} is not stopped, so it is not reopened")
    if event.kind is not LineageKind.REOPEN and stopped:
        raise ConflictingWrite(f"branch {event.branch} is already stopped")


def _check_on_integration(state: BlackboardState, commit_id: str) -> None:
    node = views.lineage_view(state).commit(commit_id)
    if node is None or node.branch != INTEGRATION_BRANCH:
        raise NotRecorded(f"{INTEGRATION_BRANCH} has recorded no commit {commit_id} to re-root onto")


def _check_recipe_digest(state: BlackboardState, commit_id: str | None, digest: str | None) -> None:
    """Refuse a malformed digest, one without a commit, or another digest than ``commit_id`` was recorded with."""

    if digest is None:
        return
    if commit_id is None:
        raise ValueError("a recipe digest names the recipe of the commit a write makes")
    if not _RECIPE_DIGEST.fullmatch(digest):
        raise ValueError(f"a recipe digest is {DIGEST_PREFIX} and 64 hex digits, got {digest!r}")
    known = views.lineage_view(state).commit(commit_id)
    if known is not None and known.recipe_digest not in (None, digest):
        raise ConflictingWrite(f"commit {commit_id} was recorded with recipe {known.recipe_digest}")


class LocalBlackboard(
    TestRecordSink,
    NodeHealth,
    LeaseSink,
    JudgementSink,
    GateRecords,
    LineageSink,
    ClaimService,
    BranchLogStore,
    LearningStore,
    UsageSink,
    Inbox,
    ProgressQuery,
    CommitQuery,
    StartupBriefProvider,
    RecordSearch,
    SessionRecords,
    SnapshotQuery,
):
    """A handle on the blackboard in ``root``, writing as ``writer``; ``clock`` gives Unix seconds.

    It is a :class:`~hyperloom.contracts.blackboard.interfaces.Blackboard`: it implements each interface it lists.
    With ``briefs``, the inbox it polls also holds ``brief`` items (:class:`~feeds.BriefTriggers`); the handles the
    specialists poll through want them, the others need nothing.
    """

    def __init__(
        self,
        root: Path,
        writer: Writer,
        *,
        clock: Callable[[], float] = time.time,
        briefs: BriefTriggers | None = None,
    ) -> None:
        require_token(writer.name, "writer name")
        if writer.branch:
            require_token(writer.branch, "branch")
        elif writer.role is Role.SPECIALIST_RUNTIME:
            raise ValueError("a specialist runtime writes for its branch; give its writer one")
        self.root = Path(root)
        self.writer = writer
        self._clock = clock
        self._briefs = briefs
        self._segment = SegmentWriter(self.root / SEGMENTS_DIR, make_writer_id(writer.role, writer.name))
        self._reader = SegmentReader(self.root / SEGMENTS_DIR)
        self._leases = LeaseStore(self.root / CLAIMS_DIR)
        self._lock = threading.Lock()
        self._folded: BlackboardState | None = None
        self._past: tuple[int, BlackboardState] | None = None

    @property
    def skipped_rows(self) -> int:
        """How many rows of the blackboard as it stands are skipped: lines that are not a JSON object, a line still
        being written among them until it is whole, rows that are not an entry, and entries this build cannot
        decode."""

        state = self._state()
        return self._reader.skipped_rows + state.undecodable

    @property
    def last_entry_at(self) -> float | None:
        """When the latest entry was written; ``None`` while the blackboard holds none."""

        entries = self._state().entries
        return entries[-1].at if entries else None

    # --- plumbing -------------------------------------------------------------------------------------------------

    def _require(self, *roles: Role) -> None:
        if self.writer.role not in roles:
            owners = ", ".join(role.value for role in roles)
            raise WriterNotAllowed(f"{self.writer.role.value} may not write this; it belongs to {owners}")

    def _own_branch(self, branch: str) -> None:
        if branch != self.writer.branch:
            raise WriterNotAllowed(f"{self.writer.name} writes for {self.writer.branch or 'no branch'}, not {branch}")

    def _state(self) -> BlackboardState:
        entries = self._reader.entries()
        folded = self._folded
        if folded is None or len(folded.entries) != len(entries):
            folded = self._folded = BlackboardState(entries)
        return folded

    def _append(self, kind: EntryKind, payload: object, *, branch: str, parent: str, summary: str) -> Entry:
        detail = codec.encode(payload)
        writer = self._segment.writer

        def build(seq: int) -> Entry:
            return Entry(
                entry_id=f"{writer}:{seq}",
                seq=seq,
                at=self._clock(),
                writer=writer,
                role=self.writer.role,
                actor=self.writer.name,
                kind=kind,
                branch=branch,
                parent=parent,
                summary=clip_summary(summary),
                detail=detail,
            )

        with self._lock:
            return self._segment.append(build)

    def _claims(self, state: BlackboardState, now: float) -> list[Claim]:
        """The claims in force as their holders see them at ``now``, the tests they carry read from ``state``."""

        return [effective(claim, now, state) for claim in self._leases.all_current()]

    def _check_holds(self, claim: Claim) -> None:
        """Raise ``ClaimLost`` unless the caller's branch holds ``claim``."""

        if claim.holder != self.writer.branch:
            raise ClaimLost(f"the claim on {claim.key.parent_commit} is not {self.writer.name}'s to change")

    # --- test records ---------------------------------------------------------------------------------------------

    async def write_request(self, request: TestRequest) -> TestRecord:
        self._require(Role.TOOLBOX)
        if request.request_id is None:
            raise ValueError("the blackboard stores accepted requests: the toolbox sets request_id when it accepts one")
        require_token(request.request_id, "request_id")
        existing = self._state().requests.get(request.request_id)
        if existing is None:
            summary = f"{request.kind.value} {request.request_id} on {request.branch} at {request.parent_commit}"
            self._append(
                EntryKind.REQUEST, request, branch=request.branch, parent=request.parent_commit, summary=summary
            )
        elif existing != request:
            raise ConflictingWrite(f"request {request.request_id} was written with other content")
        return self._state().record(request.request_id)

    async def write_result(self, result: TestResult) -> TestRecord:
        self._require(Role.TOOLBOX)
        state = self._state()
        request = state.record(result.request_id).request
        if result.request_id in state.withdrawals:
            raise ConflictingWrite(f"request {result.request_id} was withdrawn; it takes no result")
        existing = state.results.get(result.request_id)
        if existing is None:
            failure = f": {result.failure.value} {result.failure_reason or ''}" if result.failure is not None else ""
            summary = f"{result.validity.value} {result.request_id} on {request.branch}{failure}"
            self._append(EntryKind.RESULT, result, branch=request.branch, parent=request.parent_commit, summary=summary)
        elif existing != result:
            raise ConflictingWrite(f"the result of {result.request_id} was written with other content")
        return self._state().record(result.request_id)

    async def write_withdrawal(self, withdrawal: Withdrawal) -> TestRecord:
        self._require(Role.TOOLBOX)
        state = self._state()
        request = state.record(withdrawal.request_id).request
        if withdrawal.request_id in state.results:
            raise ConflictingWrite(f"request {withdrawal.request_id} was measured; a measured test is not withdrawn")
        existing = state.withdrawals.get(withdrawal.request_id)
        if existing is None:
            summary = f"withdrawn {withdrawal.request_id} on {request.branch}: {withdrawal.reason}"
            self._append(
                EntryKind.WITHDRAWAL, withdrawal, branch=request.branch, parent=request.parent_commit, summary=summary
            )
        elif existing != withdrawal:
            raise ConflictingWrite(f"request {withdrawal.request_id} was withdrawn for another reason")
        return self._state().record(withdrawal.request_id)

    async def notify_tool_result(self, pointer: ToolResultPointer) -> None:
        self._require(Role.TOOLBOX)
        summary = f"tool {pointer.job_id}: {pointer.summary}"
        self._append(EntryKind.TOOL_RESULT, pointer, branch=pointer.branch, parent="", summary=summary)

    async def notify_build(self, notice: BuildNotice) -> None:
        self._require(Role.TOOLBOX)
        if not notice.key or not notice.component:
            raise ValueError("a build notice names its build's key and component")
        stored = replace(notice, state=BuildOutcome(notice.state))
        request = self._state().record(notice.request_id).request
        why = f": {notice.detail}" if notice.detail else ""
        summary = f"build {notice.component} {notice.key} {stored.state.value} for {notice.request_id}{why}"
        self._append(EntryKind.BUILD, stored, branch=request.branch, parent=request.parent_commit, summary=summary)

    # --- node health ----------------------------------------------------------------------------------------------

    async def record_quarantine(self, event: QuarantineEvent) -> None:
        self._require(Role.TOOLBOX)
        gpus = f" GPUs {','.join(map(str, event.gpu_ids))}" if event.gpu_ids else ""
        summary = f"{event.action.value} {event.node}{gpus}: {event.reason}"
        self._append(EntryKind.QUARANTINE, event, branch="", parent="", summary=summary)

    async def quarantined(self) -> tuple[QuarantineEvent, ...]:
        return views.quarantined(self._state())

    # --- card leases ----------------------------------------------------------------------------------------------

    async def record_lease_start(self, start: LeaseStart) -> None:
        self._require(Role.TOOLBOX)
        state = self._state()
        if start.branch_id not in {node.branch for node in views.lineage_view(state).branches}:
            raise ValueError(f"lease {start.lease_id}: the lineage has not opened branch {start.branch_id!r}")
        if start.lease_id in state.lease_starts:
            raise ValueError(f"lease {start.lease_id} already started")
        if start.cards < 1 or (start.gpu_ids and len(set(start.gpu_ids)) != start.cards):
            raise ValueError(f"lease {start.lease_id} holds {start.cards} cards but names GPUs {start.gpu_ids}")
        stored = replace(start, kind=LeaseKind(start.kind))
        if (stored.kind is LeaseKind.TOOL_JOB) != bool(stored.tool):
            raise ValueError(f"lease {start.lease_id}: a tool's job names its tool, and only a tool's job does")
        held = ",".join(map(str, start.gpu_ids)) or start.sandbox_id
        summary = (
            f"lease {start.lease_id}: {start.cards} cards ({held}) to {start.holder}, charged to {start.branch_id}"
        )
        self._append(EntryKind.LEASE_START, stored, branch=start.branch_id, parent="", summary=summary)

    async def record_lease_end(self, end: LeaseEnd) -> None:
        self._require(Role.TOOLBOX)
        start = self._state().lease_starts.get(end.lease_id)
        if start is None:
            raise ValueError(f"lease {end.lease_id} never started")
        strangers = sorted(set(end.gpu_ids) - set(start.card_ids))
        if strangers:
            raise ValueError(f"lease {end.lease_id} holds no card {strangers}")
        stored = replace(end, end_reason=LeaseEndReason(end.end_reason))
        cards = ",".join(map(str, end.gpu_ids)) or "every card still out"
        summary = f"lease {end.lease_id} gave back {cards}: {stored.end_reason.value}"
        self._append(EntryKind.LEASE_END, stored, branch=start.branch_id, parent="", summary=summary)

    async def card_holds(self) -> tuple[CardHold, ...]:
        return views.card_holds(self._state())

    async def toolbox_seen_at(self) -> float | None:
        return self._state().toolbox_seen_at

    # --- judgements and gate records -------------------------------------------------------------------------------

    async def write_judgement(self, write: JudgementWrite) -> TestRecord:
        state = self._state()
        request_id, conclusion, judgement = write.request_id, write.conclusion, write.judgement
        request = state.record(request_id).request
        integration = request.branch == INTEGRATION_BRANCH
        self._require(Role.INTEGRATOR if integration else Role.GATE)
        if (conclusion in INTEGRATION_CONCLUSIONS) != integration:
            raise WriterNotAllowed(f"{conclusion.value} is no conclusion for a test on {request.branch}")
        if request_id not in state.results:
            raise NotRecorded(f"request {request_id} has no result to judge")
        if state.results[request_id].validity is Validity.MEASUREMENT_FAILED:
            raise NotRecorded(f"the measurement of {request_id} failed; there is nothing to judge")
        if (conclusion in COMMITTING or conclusion is Conclusion.MERGED) != (write.commit_id is not None):
            raise ValueError(f"a {conclusion.value} judgement names a commit exactly when it makes one")
        if write.retracts is not None and conclusion is not Conclusion.COMMITTED:
            raise ValueError(f"only a committed retraction names what it retracts, not a {conclusion.value} judgement")
        _check_recipe_digest(state, write.commit_id, write.recipe_digest)
        summary = f"{conclusion.value}: {judgement.verdict.value} {judgement.gain_pct:+.2f}% on {request_id}"
        self._append(EntryKind.JUDGEMENT, write, branch=request.branch, parent=request.parent_commit, summary=summary)
        return self._state().record(request_id)

    async def record_merge_attempt(self, attempt: MergeAttempt) -> None:
        self._require(Role.INTEGRATOR)
        if attempt.request_id is not None:
            if self._state().record(attempt.request_id).request.branch != INTEGRATION_BRANCH:
                raise ValueError(f"a merge is tested on the {INTEGRATION_BRANCH} branch; {attempt.request_id} is not")
        elif not attempt.skipped_reason:
            raise ValueError("a merge attempt without a test says why it was skipped")
        elif attempt.resolved_patches:
            raise ValueError("a merge skipped untested carries no model-written patch: nothing measured it")
        if attempt.skipped_outcome not in _SKIPPED_OUTCOMES:
            names = " or ".join(outcome.value for outcome in _SKIPPED_OUTCOMES)
            raise ValueError(f"a merge is skipped as {names}, not {attempt.skipped_outcome.value}")
        tested = f"tested by {attempt.request_id}" if attempt.request_id else f"skipped: {attempt.skipped_reason}"
        summary = f"merge {', '.join(attempt.source_commits)} onto {attempt.integration_head}, {tested}"
        self._append(
            EntryKind.MERGE_ATTEMPT,
            attempt,
            branch=INTEGRATION_BRANCH,
            parent=attempt.integration_head,
            summary=summary,
        )

    async def write_baseline(self, record: BaselineRecord) -> None:
        self._require(Role.GATE)
        values = ", ".join(f"{metric} {value:g}" for metric, value in sorted(record.values.items()))
        summary = f"baseline of {record.root_commit}: {values}"
        self._append(EntryKind.BASELINE, record, branch=INTEGRATION_BRANCH, parent=record.root_commit, summary=summary)

    async def write_remeasured(self, value: RecordedValue) -> None:
        self._require(Role.GATE)
        state = self._state()
        node = views.lineage_view(state).commit(value.commit_id)
        if node is None:
            raise NotRecorded(f"no commit {value.commit_id}")
        if node.origin is CommitOrigin.ROOT:
            raise ValueError(f"{value.commit_id} is the root: its value is the baseline's, measured again as one")
        values = ", ".join(f"{metric} {amount:g}" for metric, amount in sorted(value.values.items()))
        summary = f"{value.commit_id} measured again: {values}"
        self._append(EntryKind.REMEASURED, value, branch=node.branch, parent=value.commit_id, summary=summary)

    async def add_regression_case(self, case: RegressionCase) -> None:
        self._require(Role.GATE)
        self._state().record(case.request_id)
        summary = f"regression case {case.case_ref} of fix {case.fix_commit}"
        self._append(EntryKind.REGRESSION, case, branch="", parent=case.fix_commit, summary=summary)

    async def record_lineage(self, event: LineageEvent) -> None:
        self._require(LINEAGE_WRITERS[event.kind])
        _check_lineage(event)
        state = self._state()
        if event.kind is LineageKind.REROOT:
            self._own_branch(event.branch)
            _check_on_integration(state, event.commit_id)
        _check_recipe_digest(state, event.commit_id, event.recipe_digest)
        if not _new_lineage(state, event):
            return
        start = event.commit_id or event.from_commit
        summary = f"{event.kind.value} {event.branch} at {start or 'its head'}: {event.reason}"
        self._append(EntryKind.LINEAGE, event, branch=event.branch, parent=event.from_commit, summary=summary)

    # --- claims ---------------------------------------------------------------------------------------------------

    async def lookup(self, key: ClaimKey, action_fingerprint: str) -> DedupAnswer:
        return self._answer(self._state(), key, action_fingerprint, self._clock(), self.writer.branch)

    def _answer(
        self, state: BlackboardState, key: ClaimKey, action_fingerprint: str, now: float, branch: str
    ) -> DedupAnswer:
        found = _measured_for(state, key, action_fingerprint)
        elsewhere = found.elsewhere
        if found.exact:
            return DedupAnswer(key, action_fingerprint, DedupStatus.TESTED, records=found.exact, elsewhere=elsewhere)
        live = [claim for claim in self._claims(state, now) if claim.status is ClaimStatus.HELD]
        here = _claims_here(key, action_fingerprint, live)
        if here:
            return DedupAnswer(key, action_fingerprint, DedupStatus.IN_PROGRESS, claim=here[0], elsewhere=elsewhere)
        held, running = _elsewhere(state, key, branch, live)
        same_change = _same_change_tests(state, key.parent_commit, action_fingerprint, branch)
        running += tuple(record for record in same_change if record.in_flight)
        if held is not None or running:
            testing = DedupStatus.TESTING_ELSEWHERE
            return DedupAnswer(key, action_fingerprint, testing, claim=held, records=running, elsewhere=elsewhere)
        status = DedupStatus.SUSPECTED if found.same_intent else DedupStatus.FREE
        return DedupAnswer(key, action_fingerprint, status, records=found.same_intent, elsewhere=elsewhere)

    async def acquire(self, intent: Intent, action_fingerprint: str, *, ttl_seconds: float, reason: str = "") -> Claim:
        self._require(Role.SPECIALIST_RUNTIME)
        self._own_branch(intent.branch)
        now = self._clock()
        key = ClaimKey(intent.parent_commit, intent.fingerprint)
        state = self._state()
        answer = self._answer(state, key, action_fingerprint, now, intent.branch)
        bar = _bar_pct(state)
        too_low = _ceiling_refusal(state, intent, bar)
        refusal = _refusal(answer, reason) or too_low
        claim: Claim | None = None
        if refusal is None:
            wanted = Claim(
                key,
                intent.branch,
                intent,
                action_fingerprint,
                ttl_seconds,
                now,
                now,
                now + ttl_seconds,
                ClaimStatus.HELD,
            )
            try:
                claim = self._leases.acquire(wanted, now, state)
            except LeaseTaken as taken:
                answer = replace(answer, status=DedupStatus.IN_PROGRESS, claim=taken.claim)
                refusal = ClaimHeld(answer)
        matched = tuple(record.request_id for record in answer.records)
        holders = _holders(answer)
        acquired = claim is not None
        decision = ClaimDecision(
            intent, action_fingerprint, answer.status, acquired, reason, matched, _ceiling_pct(intent), bar, holders
        )
        found = answer.status.value
        if too_low is not None and refusal is too_low:
            found = f"ceiling {too_low.ceiling_pct:.2f}% below the bar of {too_low.bar_pct:.2f}%"
        elif holders:
            found = f"being tested by {', '.join(holders)}"
        outcome = "claimed" if claim is not None else f"refused ({found})"
        summary = f"{outcome} {intent.target} / {intent.mechanism} on {intent.parent_commit}"
        self._append(EntryKind.CLAIM, decision, branch=intent.branch, parent=intent.parent_commit, summary=summary)
        if claim is None:
            raise refusal or ClaimHeld(answer)
        return claim

    async def renew(self, key: ClaimKey, *, ttl_seconds: float) -> Claim:
        self._require(Role.SPECIALIST_RUNTIME)
        now = self._clock()

        def renewed(claim: Claim) -> Claim:
            self._check_holds(claim)
            _check_own_lease(claim)
            return replace(claim, heartbeat_at=now, expires_at=now + ttl_seconds)

        return effective(self._leases.change(key, renewed), now, self._state())

    async def attach_request(self, key: ClaimKey, request_id: str) -> Claim:
        self._require(Role.TOOLBOX)
        state = self._state()
        request = state.record(request_id).request
        if request.intent_fingerprint is None:
            raise ConflictingWrite(f"request {request_id} names no intent, so it carries no claim")
        if ClaimKey(request.parent_commit, request.intent_fingerprint) != key:
            raise ConflictingWrite(f"request {request_id} measures another claim")
        now = self._clock()

        def attached(claim: Claim) -> Claim:
            if claim.status is not ClaimStatus.HELD or claim.holder != request.branch or claim.request_id is not None:
                raise ClaimLost(f"the claim on {key.parent_commit} is not the one {request_id} measures")
            return replace(claim, request_id=request_id, heartbeat_at=now)

        claim = self._leases.current(key)
        if claim is None or claim.request_id != request_id:
            claim = self._leases.change(key, attached)
        self._refuse_a_change_tested_first(state, key, request)
        return effective(claim, now, state)

    def _refuse_a_change_tested_first(self, state: BlackboardState, key: ClaimKey, request: TestRequest) -> None:
        """Raise ``ClaimLost`` for an explore of a change another branch asked first to explore on the same commit, while
        that test is in flight or once it is measured; most claims are made before their change is written, so this is
        where the change meets the other branches' tests. A measured one answers first. The refusal is recorded as the
        claim's, so a test in flight hands its outcome to this branch's inbox when it ends."""

        first = _tested_first(state, request)
        if not first:
            return
        measured = tuple(record for record in first if record.measured)
        running = () if measured else tuple(first)
        shown = measured or running
        testers = ", ".join(sorted({record.request.branch for record in shown}))
        tests = ", ".join(record.request_id for record in shown)
        self._log_change_refusal(state, key, request, shown, running)
        if running:
            raise ClaimLost(
                f"{testers} is testing the same change on {request.parent_commit} as {tests}; its outcome comes to "
                "your inbox when that test ends"
            )
        raise ClaimLost(
            f"{testers} already measured the same change on {request.parent_commit} as {tests}; blackboard_lookup with "
            "this change says how it went"
        )

    def _log_change_refusal(
        self,
        state: BlackboardState,
        key: ClaimKey,
        request: TestRequest,
        shown: tuple[TestRecord, ...],
        running: tuple[TestRecord, ...],
    ) -> None:
        """The refusal of ``request``'s change, recorded as its branch's claim on ``key`` when the branch holds it:
        ``shown`` are the tests that answer first, ``running`` those of them still in flight."""

        claim = self._leases.current(key)
        if claim is None or claim.holder != request.branch:
            return
        found = DedupStatus.TESTING_ELSEWHERE if running else DedupStatus.TESTED
        holders = tuple(sorted({record.request.branch for record in running}))
        matched = tuple(record.request_id for record in shown)
        ceiling = _ceiling_pct(claim.intent)
        decision = ClaimDecision(
            claim.intent, request.action_fingerprint, found, False, "", matched, ceiling, _bar_pct(state), holders
        )
        testers = ", ".join(sorted({record.request.branch for record in shown}))
        doing = "being tested" if running else "measured"
        summary = f"refused (the same change {doing} by {testers}) {claim.intent.target} / {claim.intent.mechanism}"
        self._append(EntryKind.CLAIM, decision, branch=request.branch, parent=request.parent_commit, summary=summary)

    async def release(self, key: ClaimKey) -> Claim:
        self._require(Role.SPECIALIST_RUNTIME)
        now = self._clock()

        def released(claim: Claim) -> Claim:
            self._check_holds(claim)
            return _released(claim, now)

        return self._leases.change(key, released)

    async def release_branch(self, branch: str) -> tuple[Claim, ...]:
        self._require(Role.SCHEDULER)
        now = self._clock()
        released = []
        for claim in self._leases.all_current():
            if claim.holder == branch and _own_lease(claim):
                with suppress(ClaimLost):
                    released.append(self._leases.change(claim.key, lambda current: _released(current, now)))
        return tuple(released)

    # --- branch logs and inbox ------------------------------------------------------------------------------------

    async def append_branch_log(self, entry: BranchLogEntry) -> BranchLogRecord:
        self._require(Role.SPECIALIST_RUNTIME)
        self._own_branch(entry.branch)
        known = {record.entry_id for record in self._state().branch_logs.get(entry.branch, [])}
        if entry.supersedes is not None and entry.supersedes not in known:
            raise NotRecorded(f"branch {entry.branch} has no log entry {entry.supersedes}")
        summary = f"{entry.kind.value}: {entry.content}"
        written = self._append(EntryKind.BRANCH_LOG, entry, branch=entry.branch, parent="", summary=summary)
        return BranchLogRecord(written.entry_id, written.at, entry)

    async def branch_log(
        self, branch: str, *, kinds: frozenset[BranchLogType] = frozenset(), after: str = ""
    ) -> tuple[BranchLogRecord, ...]:
        records = self._state().branch_logs.get(branch, [])
        ids = [record.entry_id for record in records]
        if after and after not in ids:
            raise NotRecorded(f"branch {branch} has no log entry {after}")
        start = ids.index(after) + 1 if after else 0
        return tuple(record for record in records[start:] if not kinds or record.entry.kind in kinds)

    async def append_learning(self, learning: Learning) -> LearningRecord:
        self._require(Role.SPECIALIST_RUNTIME)
        self._own_branch(learning.branch)
        checked = _check_learning(learning, self._state())
        summary = f"learning/{checked.kind.value}: {checked.content}"
        written = self._append(EntryKind.LEARNING, checked, branch=checked.branch, parent="", summary=summary)
        return LearningRecord(written.entry_id, written.at, checked)

    async def record_agent_manifest(self, branch: str, document: Mapping[str, object]) -> None:
        self._require(Role.SPECIALIST_RUNTIME)
        self._own_branch(branch)
        record = AgentManifestRecord(branch, sanitized_manifest(document))
        summary = f"agent manifest: {record.manifest.get(SOURCE_FIELD, '')}"
        self._append(EntryKind.AGENT_MANIFEST, record, branch=branch, parent="", summary=summary)

    async def poll(self, branch: str, cursor: str = "") -> InboxPage:
        if self._briefs is None:
            return feeds.poll(self._state(), branch, cursor)
        state = self._state()
        held = [
            claim
            for claim in self._claims(state, self._clock())
            if claim.holder == branch and claim.status is ClaimStatus.HELD
        ]
        return feeds.poll(state, branch, cursor, self._briefs, held)

    async def record_llm_usage(self, usage: LlmUsage) -> LlmUsageRecord:
        self._require(Role.SPECIALIST_RUNTIME, Role.SCHEDULER)
        if self.writer.role is Role.SPECIALIST_RUNTIME:
            self._own_branch(usage.branch)
            if usage.source is not UsageSource.SPECIALIST:
                raise WriterNotAllowed(f"a specialist runtime records its specialist's spend, not the {usage.source}'s")
        elif usage.branch or usage.source is UsageSource.SPECIALIST:
            raise WriterNotAllowed("the scheduler records its own LLMs' spend (judge, resolver), with no branch")
        tokens = usage.tokens
        cost = "unpriced" if usage.cost_usd is None else f"${usage.cost_usd:.4f}"
        summary = (
            f"llm usage/{usage.source.value}: {cost}, {tokens.input} in + {tokens.output} out + {tokens.cache_read} "
            f"cache read + {tokens.cache_write + tokens.cache_write_1h} cache write tokens"
        )
        written = self._append(EntryKind.LLM_USAGE, usage, branch=usage.branch, parent="", summary=summary)
        return LlmUsageRecord(written.entry_id, written.at, usage)

    # --- queries --------------------------------------------------------------------------------------------------

    async def progress(self) -> tuple[BranchProgress, ...]:
        state = self._state()
        return views.progress(state, views.lineage_view(state), self._clock())

    async def committed(self) -> tuple[CommittedCommit, ...]:
        state = self._state()
        return views.committed(state, views.lineage_view(state))

    async def own_merges(self, commit_id: str) -> tuple[OwnMerge, ...]:
        return views.own_merges(self._state(), commit_id)

    async def recorded_value(self, commit_id: str) -> RecordedValue:
        state = self._state()
        return views.recorded_value(state, views.lineage_view(state), commit_id)

    async def baseline(self) -> BaselineRecord:
        baselines = self._state().baselines
        if not baselines:
            raise NotRecorded("the rule gate has not written a baseline yet")
        return baselines[-1]

    async def baselines(self) -> tuple[BaselineRecord, ...]:
        return tuple(self._state().baselines)

    async def regression_cases_for(self, commit_id: str) -> tuple[RegressionCase, ...]:
        state = self._state()
        return views.regression_cases_for(state, views.lineage_view(state), commit_id)

    async def startup_brief(self, start_commit: str) -> StartupBrief:
        state = self._state()
        view = views.lineage_view(state)
        claims = self._claims(state, self._clock())
        held = {claim.key.intent_fingerprint for claim in claims if claim.status is ClaimStatus.HELD}
        refused = refused_replays(claims, view, start_commit)
        unfinished = unfinished_leads(state, held, refused)
        return replace(views.startup_brief(state, view, start_commit), unfinished=unfinished)

    async def search(self, query: str, *, limit: int = 20) -> tuple[SearchHit, ...]:
        return feeds.search(self._state(), query, limit)

    async def record(self, request_id: str) -> TestRecord:
        return self._state().record(request_id)

    async def profiles(self, commit_id: str) -> tuple[TestRecord, ...]:
        return feeds.profiles(self._state(), commit_id)

    async def op_shares(self, commit_id: str) -> OpShares | None:
        return self._state().shares_of(commit_id)

    # --- session records and snapshots ----------------------------------------------------------------------------

    async def write_session_profile(self, profile: SessionProfile) -> None:
        self._require(Role.SCHEDULER)
        require_token(profile.session_id, "session_id")
        summary = f"session {profile.session_id}: {profile.model} on {profile.hardware}, TP {profile.tp}"
        self._append(EntryKind.SESSION_PROFILE, profile, branch="", parent="", summary=summary)

    async def session_profile(self) -> SessionProfile:
        profiles = self._state().profiles
        if not profiles:
            raise NotRecorded("PRELUDE has not written the session profile yet")
        return profiles[-1]

    async def write_manifest_fingerprint(self, fingerprint: ManifestFingerprint) -> None:
        self._require(Role.SCHEDULER)
        prompts, policies = len(fingerprint.prompt_versions), len(fingerprint.policy_versions)
        summary = f"manifest of {fingerprint.activity}: {prompts} prompts, {policies} policies"
        self._append(EntryKind.MANIFEST, fingerprint, branch="", parent="", summary=summary)

    async def write_agent_map(self, directions: Sequence[MapDirection]) -> None:
        self._require(Role.SCHEDULER)
        written = AgentMapWrite(tuple(directions))
        ids = [item.id for item in written.directions]
        if "" in ids or len(set(ids)) < len(ids):
            raise ValueError(f"each direction of the agent map has an id, and one no other direction has: {ids}")
        opened = sum(1 for item in written.directions if item.open)
        summary = f"the agent map: {len(ids)} directions, {opened} open"
        self._append(EntryKind.AGENT_MAP, written, branch="", parent="", summary=summary)

    async def snapshot(self) -> BlackboardSnapshot:
        now = self._clock()
        state = self._state()
        return views.snapshot(state, tuple(self._claims(state, now)), now)

    async def snapshot_at(self, at: float) -> BlackboardSnapshot:
        """The blackboard as it stood at ``at``: every view over the entries written by then. It holds no claims: the
        claim files keep only each claim's current generation, so no past view of them exists."""

        state = self._state()
        cut = bisect.bisect_right(state.entries, at, key=lambda entry: entry.at)
        return views.snapshot(state if cut == len(state.entries) else self._past_state(state.entries, cut), (), at)

    def _past_state(self, entries: list[Entry], cut: int) -> BlackboardState:
        """The fold of ``entries[:cut]``, kept for the next call while no entry is added: the entries are ordered by
        time, so the same count and cut are the same prefix."""

        past = self._past
        if past is None or past[0] != len(entries) or len(past[1].entries) != cut:
            past = self._past = (len(entries), BlackboardState(entries[:cut]))
        return past[1]


__all__ = [
    "CLAIMS_DIR",
    "GENERIC_LEARNINGS",
    "LEARNING_MAX_CHARS",
    "LEARNING_MIN_CHARS",
    "SEGMENTS_DIR",
    "LocalBlackboard",
]
