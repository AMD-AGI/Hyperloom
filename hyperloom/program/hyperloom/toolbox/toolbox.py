# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The real toolbox: acceptance, queue, attempts, quarantine and results into the blackboard.

``submit_test`` accepts synchronously: when it returns the request is in the submit log, in the blackboard (its request
row, with the claim handed over) and in the queue. Execution is behind the :class:`~.attempts.Executor` seam, so the
fake executor and the hosted one run the same queue and retry code. The outcome of a test is logged before it is
written to the blackboard and settled after, so a crash loses neither a request nor a result and renumbers nothing.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from hyperloom.contracts.toolbox import RejectionCode
from hyperloom.contracts.measurement import (
    AttachmentRef,
    FailureClass,
    Purpose,
    TestKind,
    TestRequest,
    TestResult,
    Validity,
)
from hyperloom.contracts.recipe import KernelArtifact, KernelKind
from hyperloom.contracts.blackboard.interfaces import (
    BlackboardError,
    ClaimLost,
    ClaimService,
    ConflictingWrite,
    LeaseSink,
    NodeHealth,
    RecordSearch,
    TestRecordSink,
    UnknownRequest,
)
from hyperloom.contracts.blackboard.records import BuildNotice, ClaimKey, Withdrawal
from hyperloom.contracts.toolbox import (
    BranchLease,
    CancelOutcome,
    LeaseCharge,
    MeasurementCapacity,
    QueueState,
    RequestRejected,
    TestProgress,
    TestWithdrawn,
    ToolboxError,
    UnknownTestRequest,
)
from hyperloom.contracts.gate import ResultUnverified
from hyperloom.toolbox.analysis import ANALYSIS_TOOLS, AnalysisAsk, analysis_request
from hyperloom.toolbox.acceptance import Acceptance, AcceptanceSetup, check_kind
from hyperloom.toolbox.attachments import store_attachment
from hyperloom.toolbox.attempts import (
    DEFAULT_MAX_INFRA_RETRIES,
    INFRA_BACKOFF_SECONDS,
    AttemptRunner,
    Executor,
    InfraBackoff,
    TestJob,
)
from hyperloom.toolbox.kernel_artifacts import KernelVariables
from hyperloom.toolbox.pending_builds import (
    BuildDriver,
    BuildEnd,
    BuildHooks,
    BuildNeed,
    PendingBuilds,
    build_failure_result,
    longest_test_seconds,
    median_test_seconds,
)
from hyperloom.toolbox.quarantine import Quarantine
from hyperloom.toolbox.queue import QueuedTest, QueuePolicy, State, WorkQueue
from hyperloom.toolbox.resume_guard import MeasuredOn
from hyperloom.toolbox.submission_log import LogEntry, SubmissionLog
from hyperloom.toolbox.tools.base import JobStatus, ToolJobs, ToolRequest
from hyperloom.toolbox.tools.op_shares import PROFILE_REQUEST_PARAM

logger = logging.getLogger(__name__)

#: How often :meth:`RealToolbox.tick` runs while the toolbox is started.
TICK_SECONDS = 200.0
WRITE_RETRIES = 3
#: How long a native build that failed for the machine waits before it is tried again.
BUILD_RETRY_SECONDS = 30.0


def _same_commit_and_delta(entry: LogEntry, request: TestRequest) -> bool:
    """Whether a logged request is of ``request``'s commit with the same delta: how a profile was keyed before the log
    recorded the digest of the recipe it measures."""
    if entry.request.get("parent_commit") != request.parent_commit:
        return False
    return TestRequest.from_document(entry.request).delta.fingerprint() == request.delta.fingerprint()


@dataclass(frozen=True)
class ToolboxStores:
    """Where the toolbox keeps what it must not lose: the submit log and the blackboard's ports.

    ``sink`` takes the requests, results and withdrawals, ``health`` keeps the cards lost for good, ``claims`` hands the
    claim of a request over, ``records`` is searched when a restart recovers unfinished tests (both may be ``None``).
    ``builds`` drives the native build store; without one no test waits for a build. ``leases`` keeps the leases of
    cards outside the tests; without it no lease is recorded.
    """

    log: SubmissionLog
    sink: TestRecordSink
    health: NodeHealth
    claims: ClaimService | None = None
    records: RecordSearch | None = None
    builds: BuildDriver | None = None
    leases: LeaseSink | None = None


@dataclass(frozen=True)
class ToolboxTuning:
    """The queue policy, the infrastructure retries (of tests and of native builds) and the waits before a test's
    (``infra_backoff_seconds``, :class:`~.attempts.InfraBackoff`), the time between two ticks, the clock and the sleep;
    the defaults are the real ones."""

    policy: QueuePolicy | None = None
    max_infra_retries: int = DEFAULT_MAX_INFRA_RETRIES
    tick_seconds: float = TICK_SECONDS
    clock: Callable[[], float] = time.time
    build_retry_seconds: float = BUILD_RETRY_SECONDS
    infra_backoff_seconds: tuple[float, ...] = INFRA_BACKOFF_SECONDS
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


class RealToolbox:
    """Implements :class:`~hyperloom.contracts.toolbox.Toolbox`; call :meth:`start` before use.

    ``trace_root`` is the directory a PROFILE record's relative ``profile_location`` is read from (the session
    directory of a builder that lands test output there); ``None`` passes the location on as recorded.
    """

    trace_root: Path | None = None
    #: The session's blob store (``put``/``get``) that ``put_attachment`` writes to; ``None``: attachments unsupported.
    blobs: Any = None
    #: Where the tests run, recorded when the first baseline test is accepted so a resume can tell whether the baseline
    #: still holds (:mod:`~hyperloom.toolbox.resume_guard`); ``None``: nothing is recorded.
    measured_on: MeasuredOn | None = None
    #: What a process of this machine runs the base build of the tests' server with, over its own environment: the
    #: runner variable naming the base builds' executables and the mask of one of the session's cards. Empty for a
    #: toolbox that lays no base build.
    base_probe_env: Mapping[str, str] = MappingProxyType({})

    def __init__(
        self,
        stores: ToolboxStores,
        executor: Executor,
        acceptance: AcceptanceSetup,
        *,
        tools: ToolJobs | None = None,
        tuning: ToolboxTuning = ToolboxTuning(),
    ) -> None:
        self._log, self._sink, self._claims, self._records = stores.log, stores.sink, stores.claims, stores.records
        self._lease_sink = stores.leases
        self._executor = executor
        self._queue = WorkQueue(tuning.policy or QueuePolicy())
        self._quarantine = Quarantine(stores.health)
        self._acceptance = Acceptance(
            acceptance,
            is_accepted=self._is_accepted,
            live_profile=self._live_profile,
        )
        self._runner = AttemptRunner(
            executor,
            on_node_failure=self._node_failed,
            max_infra_retries=tuning.max_infra_retries,
            backoff=InfraBackoff(
                tuning.infra_backoff_seconds, self._latest_retry_start, clock=tuning.clock, sleep=tuning.sleep
            ),
        )
        self._tick_seconds, self._clock = tuning.tick_seconds, tuning.clock
        self._tools, self._repo, self._kinds = tools, acceptance.repo, acceptance.supported_kinds
        self._closed = False
        self._tool_jobs: dict[str, list[str]] = {}
        self._kernel_variables = KernelVariables()
        self._lock = asyncio.Lock()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._outcome_events: dict[str, asyncio.Event] = {}
        self._ticker: asyncio.Task[None] | None = None
        self._failure: BaseException | None = None
        hooks = BuildHooks(ready=self._builds_ready, ended=self._builds_ended, notify=self._notify_build)
        self._builds = PendingBuilds(
            stores.builds, hooks, max_infra_retries=tuning.max_infra_retries, retry_seconds=tuning.build_retry_seconds
        )

    # --- lifecycle ---------------------------------------------------------------------------------------------

    async def start(self) -> None:
        """Recover what the log says is unfinished, and start ticking."""

        await self.recover()
        self._ticker = self._spawn(self._tick_loop())

    async def close(self) -> None:
        """Stop without withdrawing anything: running tests are picked up from the log by the next start.

        Tool jobs are not recoverable, so they are cancelled, and their child processes ended, before this returns.
        """

        self._closed = True
        tasks = [*self._tasks.values(), *([self._ticker] if self._ticker else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._builds.close()
        self._tasks.clear()
        self._ticker = None
        if self._tools is not None:
            await self._tools.close()

    def _spawn(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(work)
        task.add_done_callback(self._keep_failure)
        return task

    def _keep_failure(self, task: asyncio.Task[None]) -> None:
        """Keep the first error that ended a test's task or the tick loop: ``submit_test`` and ``queue_state`` raise it
        from then on, as without them a result may go unwritten, a refused outcome unretried, or a freed card unreturned.
        ``close`` does not, so a subclass still tears down its leases and sandboxes."""
        if task.cancelled() or (error := task.exception()) is None:
            return
        logger.error("a toolbox task ended on an error; the toolbox now refuses every call", exc_info=error)
        self._failure = self._failure or error

    def _raise_failure(self) -> None:
        if self._failure is not None:
            raise ToolboxError(
                f"the toolbox stopped: {type(self._failure).__name__}: {self._failure}"
            ) from self._failure

    async def drain(self) -> None:
        """Wait until nothing is building, queued or running (for tests and orderly shutdown)."""

        while self._tasks or self._builds.busy or any(item.state is not State.RUNNING for item in self._queue.items()):
            if self._tasks:
                await asyncio.gather(*list(self._tasks.values()), return_exceptions=True)
            elif self._builds.busy:
                await self._builds.settle()
            else:
                await asyncio.sleep(0)
                self._pump()

    # --- the Toolbox interface -----------------------------------------------------------------------------------

    async def submit_test(self, request: TestRequest) -> str:
        self._raise_failure()
        check_kind(request, self._kinds)
        async with self._lock:
            request = self._acceptance.with_required_accuracy(request)
            prepared = await self._acceptance.prepare(request)
            self._queue.check_branch_listed(request)
            self._queue.check_backpressure(request)
            needs = self._builds.plan(request, prepared.environment)
            deadline = self._queue.policy.branch_deadline.get(request.branch_id, 0.0)
            self._check_deadline(request, needs, self._clock(), deadline)
            if request.purpose is Purpose.BASELINE:
                await self._record_measured_on()
            priority = self._queue.policy.priority_of(request)
            sequence = self._log.next_sequence(request.branch_id)
            accepted = request.accepted(self._log.request_id(request.branch_id, sequence))
            entry = LogEntry(
                accepted.request_id or "",
                request.branch_id,
                sequence,
                accepted.to_document(),
                priority,
                self._clock(),
                recipe_digest=prepared.recipe_digest,
            )
            self._log.accept(entry)
            await self._publish(entry, accepted)
            self._enqueue(entry, accepted, prepared.environment, needs)
        self._pump()
        return entry.request_id

    async def _record_measured_on(self) -> None:
        """Record what the session's baseline is measured on, once, before its first test is accepted. A record that
        cannot be written is said at WARNING and the test goes on."""

        if self.measured_on is None:
            return
        try:
            await asyncio.to_thread(self.measured_on.record)
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("what the baseline is measured on cannot be recorded: %s", exc)

    def _latest_retry_start(self, request: TestRequest) -> float | None:
        """When an infrastructure retry of ``request`` must start at the latest: a typical test of its kind before its
        branch's exploration ends; ``None`` when that is not set."""
        branch_end = self._queue.policy.branch_deadline.get(request.branch_id, 0.0)
        if not branch_end:
            return None
        return branch_end - median_test_seconds(self._log.entries(), request.kind)

    def _check_deadline(
        self, request: TestRequest, needs: tuple[BuildNeed, ...], start: float, deadline: float
    ) -> None:
        """Refuse ``request`` when its builds ``needs`` and one run of its kind, begun at ``start``, would end past
        ``deadline``; 0 is no deadline."""
        if deadline:
            test_seconds = median_test_seconds(self._log.entries(), request.kind)
            self._builds.check_deadline(needs, deadline, test_seconds, start)

    async def cancel(self, request_id: str) -> CancelOutcome:
        entry = self._log.get(request_id)
        if entry is None or entry.aborted:
            raise UnknownTestRequest(request_id)
        await self._withdraw(entry, "cancelled by the submitter")
        return CancelOutcome.WITHDRAWN if "withdrawal" in (entry.outcome or {}) else CancelOutcome.FINISHED

    async def queue_state(self) -> QueueState:
        self._raise_failure()
        return replace(self._queue.state(self._parallel_limit()), builds=self._builds.ledger())

    async def progress(self, request_id: str) -> TestProgress | None:
        item = self._queue.get(request_id)
        if item is None:
            return None
        if item.state is State.PENDING_BUILD:
            return TestProgress("pending_build", builds=self._builds.statuses(request_id))
        if item.state is State.QUEUED:
            return TestProgress("queued", queued_ahead=self._queue.queued_ahead(request_id))
        running = None if item.started_at is None else max(0.0, self._clock() - item.started_at)
        ago, line = await self._last_output(request_id) or (None, None)
        return TestProgress("running", running_seconds=running, last_output_seconds_ago=ago, last_line=line)

    async def measurement_capacity(self) -> MeasurementCapacity:
        """The cards this toolbox can measure on; a toolbox with no card pool of its own reports it as unknown."""

        return MeasurementCapacity.unknown()

    def lease_shares(self) -> bool:
        """Only an opted-in local toolbox can lend its sole measurement card."""
        return False

    async def lease_branch_sandbox(
        self,
        branch_id: str,
        cards: int,
        *,
        wait_sec: float | None = None,
        charge: LeaseCharge | None = None,
        lifetime_sec: float | None = None,
    ) -> BranchLease:
        """Hold ``cards`` of the toolbox's cards and a working directory of their own for ``branch_id``'s agent.

        ``branch_id`` is the holder: a branch, or ``tool:<job id>`` for a tool's job. The blackboard records the grant
        and each return of cards as ``charge`` says; ``None`` is a ``dev`` lease charged to the holder.

        The cards leave the measurement pool until :meth:`release_branch_sandbox` or :meth:`close`; see
        :class:`~hyperloom.contracts.toolbox.BranchLease`. This toolbox has no cards of its own to lease and refuses
        with ``unsupported_kind``; one that leases its cards (:class:`~hyperloom.toolbox.leased_toolbox.LeasedToolbox`)
        raises ``lease_exists`` and ``lease_leaves_no_measurement`` as :class:`RequestRejected`, and ``invalid_request``
        for fewer than one card or a ``wait_sec`` below zero.

        While running tests hold the cards the lease waits for them to be given back, as long as ``wait_sec`` says:
        ``None`` as long as a measurement sandbox waits for its cards, ``0`` not at all (``SandboxUnavailable`` at once
        when the cards are not free), a
        positive value that many seconds at most. ``SandboxUnavailable`` also ends a lease the closing toolbox refused.
        A refused lease holds nothing.

        ``lifetime_sec`` is how long the holder needs the cards, ``None`` until it releases them; the cards stay until
        released whatever it says.
        """

        raise RequestRejected("this toolbox's backend has no cards to lease", RejectionCode.UNSUPPORTED_KIND)

    async def lease_placed_sandbox(
        self, branch_id: str, node: str, cards: int, *, charge: LeaseCharge, lifetime_sec: float | None = None
    ) -> BranchLease:
        """The lease of a branch the scheduler placed on ``node``: ``""`` is the home node, whose lease is
        :meth:`lease_branch_sandbox`'s, waiting as it waits; any other is a node the session was given, whose cards a
        toolbox that has an account of them leases in place of its own, and every other toolbox refuses.

        Raises:
            RequestRejected: ``invalid_request`` for another node this toolbox has no cards on, and what
                :meth:`lease_branch_sandbox` raises.
        """

        if node:
            raise RequestRejected(f"this toolbox has no cards on {node} to lease", RejectionCode.INVALID_REQUEST)
        return await self.lease_branch_sandbox(branch_id, cards, charge=charge, lifetime_sec=lifetime_sec)

    async def release_branch_sandbox(self, lease_id: str) -> None:
        """Return the cards of a lease; idempotent, and safe to call from several tasks at once."""

    async def put_attachment(self, attachment_id: str, kind: Literal["file", "dir"], data: bytes) -> AttachmentRef:
        """Keep ``data`` in the session's blob store for a repro request to carry; see the interface."""

        if self.blobs is None:
            raise RequestRejected(
                "this toolbox has no blob store for attachments", RejectionCode.ATTACHMENTS_UNSUPPORTED
            )
        return store_attachment(self.blobs, attachment_id, kind, data)

    async def put_kernel_artifact(
        self, kind: KernelKind, target: str | None, env: str, data: bytes, rows_only: bool = False
    ) -> KernelArtifact:
        """Keep a tuned table in the session's blob store, the one the experiment repository reads; see the interface."""

        if self.blobs is None:
            raise RequestRejected(
                "this toolbox has no blob store for kernel artifacts", RejectionCode.ATTACHMENTS_UNSUPPORTED
            )
        artifact = self._kernel_variables.put(kind, target, env, data, rows_only)
        self.blobs.put(data)
        return artifact

    # --- beyond the interface ------------------------------------------------------------------------------------

    async def check_test(self, request: TestRequest) -> None:
        """Run acceptance on ``request`` as :meth:`submit_test` does, and accept nothing.

        Raises :class:`RequestRejected` for the check that refuses it; nothing is queued, logged or written to the
        blackboard either way. The queue's own checks (branch listed, backpressure) are left out: they say when a test
        may start, not whether it may run.
        """

        check_kind(request, self._kinds)
        async with self._lock:
            await self._acceptance.prepare(self._acceptance.with_required_accuracy(request))

    async def set_policy(self, policy: QueuePolicy) -> None:
        """The scheduler's quota and priority policy; takes effect for the next test that starts."""

        self._queue.set_policy(policy)
        self._queue.reprioritise()
        self._pump()

    async def outcome(self, request_id: str) -> TestResult:
        """Wait for the final outcome of an accepted test and return its result.

        Raises :class:`TestWithdrawn` when the test was withdrawn instead, :class:`UnknownTestRequest` for an id the
        toolbox never accepted. A ``measurement_failed`` result is returned like any other: it is a result.
        """

        entry = self._log.get(request_id)
        if entry is None or entry.aborted:
            raise UnknownTestRequest(request_id)
        while entry.outcome is None:
            await self._outcome_events.setdefault(request_id, asyncio.Event()).wait()
        if "result" in entry.outcome:
            return TestResult.from_document(entry.outcome["result"])
        raise TestWithdrawn(request_id, str(entry.outcome["withdrawal"]))

    async def reverify(self, request_id: str) -> None:
        """Check the blackboard's result of ``request_id`` against the evidence of the attempt that made it.

        Fails closed: raises :class:`ResultUnverified` when there is no record, no result or no manifest hash to check
        it by; otherwise what the executor raises.
        """

        if self._records is None:
            raise ResultUnverified(request_id, "the toolbox reads no blackboard records")
        try:
            record = await self._records.record(request_id)
        except UnknownRequest:
            raise ResultUnverified(request_id, "the blackboard holds no record of this request") from None
        result = record.result
        if result is None:
            raise ResultUnverified(request_id, "the record holds no result")
        if not result.manifest_sha256:
            raise ResultUnverified(request_id, "the result names no manifest hash")
        await self._executor.reverify(result)

    async def cancel_branch(self, branch_id: str, reason: str = "branch stopped") -> int:
        """Withdraw every queued and running test of a stopped branch; returns how many."""

        tests = await self._withdraw_tests(lambda entry: entry.branch == branch_id, reason)
        return len(tests) + self.cancel_tool_jobs(branch_id)

    async def withdraw_branch(self, branch_id: str, reason: str = "branch stopped") -> tuple[str, ...]:
        """Like :meth:`cancel_branch`, returning the request ids of the tests it withdrew."""

        tests = await self._withdraw_tests(lambda entry: entry.branch == branch_id, reason)
        self.cancel_tool_jobs(branch_id)
        return tests

    async def withdraw_all(self, reason: str = "session stopped") -> tuple[str, ...]:
        """Withdraw every queued and running test of every branch; returns their request ids."""

        tests = await self._withdraw_tests(lambda entry: True, reason)
        for branch in list(self._tool_jobs):
            self.cancel_tool_jobs(branch)
        return tests

    async def _withdraw_tests(self, wanted: Callable[[LogEntry], bool], reason: str) -> tuple[str, ...]:
        """Withdraw the waiting tests ``wanted`` picks; the ids of those withdrawn, not of those whose result landed
        while the ones before them were withdrawn."""
        pending = [e for e in self._log.entries() if e.waiting and wanted(e)]
        return tuple([entry.request_id for entry in pending if await self._withdraw(entry, reason)])

    def cancel_tool_jobs(self, branch_id: str) -> int:
        """Cancel the tool jobs (profile, trace, build, knob_tune, ...) ``branch_id`` started or joined and that have
        not ended; its queued and running tests are left as they are. A shared analysis other branches still wait on runs
        on for them, without ``branch_id``. Returns how many were cancelled."""

        if self._tools is None:
            return 0
        return sum(self._tools.leave(job, branch_id) for job in self._tool_jobs.pop(branch_id, []))

    def submit_tool(self, request: ToolRequest, *, job_id: str | None = None) -> str:
        """Start an asynchronous tool (profile, trace, build, ...) for a branch; returns its job id at once.

        Tool jobs are not tests: they take no slot of K and write no test record. Their result reaches the branch's
        inbox through the blackboard, and a stopped branch's running jobs are cancelled with :meth:`cancel_branch`.
        """

        if self._tools is None:
            raise RequestRejected("this toolbox serves no asynchronous tools", RejectionCode.NO_TOOL_EXECUTOR)
        job_id = self._tools.submit(request, job_id=job_id)
        self._held_by(request.branch, job_id)
        return job_id

    def _held_by(self, branch: str, job_id: str) -> None:
        held = self._tool_jobs.setdefault(branch, [])
        if job_id not in held:
            held.append(job_id)

    @property
    def analysis_tools(self) -> tuple[str, ...]:
        """The analysis tools this toolbox serves: those of :data:`ANALYSIS_TOOLS` its tool registry holds.

        The one answer to "which analysis tools does this toolbox serve": the MCP surface advertises exactly these and
        :meth:`submit_analysis` refuses the others, both from the registry the toolbox was built with.
        """
        held = self._tools.tool_names if self._tools is not None else ()
        return tuple(tool for tool in ANALYSIS_TOOLS if tool in held)

    def _analysis_jobs(self, tool: str) -> ToolJobs:
        if self._tools is None:
            raise RequestRejected("this toolbox serves no asynchronous tools", RejectionCode.NO_TOOL_EXECUTOR)
        if tool in ANALYSIS_TOOLS and tool not in self.analysis_tools:
            raise RequestRejected(
                f"{tool!r} is not run by this toolbox's backend", RejectionCode.TOOL_UNAVAILABLE_ON_BACKEND
            )
        return self._tools

    async def submit_analysis(
        self, branch: str, tool: str, params: Mapping[str, Any], profile_request_id: str = ""
    ) -> str:
        """Start ``trace`` or another tool of :attr:`analysis_tools` for ``branch``; returns the job id at once.

        The commit of ``trace`` is the head of the branch in the experiment repository, read here at
        submission; it is never taken from ``params``. ``profile_request_id`` is kept only for a PROFILE test of that
        commit's recipe, whichever branch ran it. ``knob_tune`` leases a card of the toolbox for each timed round, which
        ``lease_leaves_no_measurement`` refuses when the card cannot be spared.

        An analysis of a profile test is one job per profile test and tool, whichever branch asks: a
        job of that pair that is running is joined (its result goes to every branch that asked) and one that succeeded is
        shared as it is, its pointer pushed to the asking branch at once; a failed or cancelled one is not reused, so the
        next submission starts a new job. The first submission's own ``params`` are the job's. The pairs are kept with
        the tool results (``ToolJobs.share``), so a restarted toolbox shares what the one before it finished.
        """

        jobs = self._analysis_jobs(tool)
        request = await analysis_request(
            self._repo, self._records, AnalysisAsk(branch, tool, params, profile_request_id), self.trace_root
        )
        profile = request.params.get(PROFILE_REQUEST_PARAM)
        if not profile:
            return self.submit_tool(request)
        job_id = await jobs.share(request, f"{request.tool}:{profile}")
        self._held_by(branch, job_id)
        return job_id

    def tool_status(self, job_id: str) -> JobStatus:
        if self._tools is None:
            raise UnknownTestRequest(job_id)
        return self._tools.status(job_id)

    def tool_result(self, job_id: str) -> Mapping[str, Any]:
        """The tool's own result of the job ``job_id`` once it ended, its ``error_class`` included when it failed."""
        if self._tools is None:
            raise UnknownTestRequest(job_id)
        return self._tools.result(job_id)

    async def analysis_result(self, branch: str, job_id: str) -> Mapping[str, Any]:
        """The result record of the tool job ``job_id``, for a branch its result goes to (:meth:`ToolJobs.document`)."""
        if self._tools is None:
            raise UnknownTestRequest(job_id)
        return self._tools.document(job_id, branch)

    def record_cold_start(self, seconds: float) -> None:
        self._queue.cold_start_seconds = seconds

    async def recover(self) -> None:
        """Put the log's unfinished work back: write measured outcomes, re-queue what never ran, in log order."""

        for entry in self._log.entries():
            if entry.aborted or entry.settled:
                continue
            if entry.outcome is not None:
                await self._write_outcome(entry)
            elif await self._already_final(entry):
                self._log.settle(entry.request_id)
            else:
                await self._recover_waiting(entry)
        self._pump()

    async def tick(self) -> None:
        """One round of housekeeping: the backend's own, then retry the outcomes the blackboard refused."""

        await self._housekeeping()
        for entry in self._log.entries():
            if entry.unwritten:
                await self._write_outcome(entry)

    async def _housekeeping(self) -> None:
        """What a backend reports on its own once a test has settled and on every tick; nothing here by default."""

    async def _last_output(self, request_id: str) -> tuple[float, str] | None:
        """``(seconds since, last line)`` of the newest log a running test wrote, where a backend can read its live
        files; ``None`` here by default."""

        return None

    # --- accepting and recovering --------------------------------------------------------------------------------

    def _is_accepted(self, request_id: str) -> bool:
        entry = self._log.get(request_id)
        return entry is not None and not entry.aborted

    def _live_profile(self, request: TestRequest, recipe_digest: str) -> str | None:
        """The id of the earliest PROFILE of the recipe whose digest is ``recipe_digest`` that the submit log holds as
        queued, running or measured successfully; ``None`` when there is none.

        The recipe, not the commit, is the key: a merge commit whose recipe is its source's has the same profile. An
        entry logged before the log recorded digests is matched by its commit and delta, as then. Read from the log,
        never from a set of its own, so a restarted toolbox answers as the one before it did. A profile that failed, was
        withdrawn or was aborted covers nothing, and so does one the log knows only as settled in the blackboard with no
        outcome of its own. :meth:`submit_test` calls this under the lock that also logs the accepted request, so two
        submits of one profile cannot both pass.
        """

        for entry in self._log.entries():
            if entry.aborted or entry.request.get("kind") != TestKind.PROFILE.value or not self._holds_profile(entry):
                continue
            if entry.recipe_digest == recipe_digest or (
                not entry.recipe_digest and _same_commit_and_delta(entry, request)
            ):
                return entry.request_id
        return None

    @staticmethod
    def _holds_profile(entry: LogEntry) -> bool:
        if entry.outcome is None:
            return not entry.settled
        result = entry.outcome.get("result")
        return isinstance(result, Mapping) and result.get("validity") == Validity.SUCCEEDED.value

    @staticmethod
    def _key(request: TestRequest) -> ClaimKey:
        return ClaimKey(request.parent_commit, request.intent_fingerprint or "")

    async def _publish(self, entry: LogEntry, accepted: TestRequest) -> None:
        """Write the request row and hand the claim to the test; undo the acceptance if either is refused."""

        try:
            await self._sink.write_request(replace(accepted, priority=entry.priority))
        except BaseException:
            self._log.abort(entry.request_id)
            raise
        if self._claims is None or accepted.intent_fingerprint is None:
            return
        # The row is written, so a request that fails here ends as withdrawn, logged like any outcome: it waits in no
        # queue, and a write the blackboard refuses is retried by the next tick and the next start. The claim a test
        # carries is held until its test has an outcome, so an aborted request would hold it for the session.
        try:
            await self._claims.attach_request(self._key(accepted), entry.request_id)
        except ClaimLost as error:
            await self._record_and_write(entry, {"withdrawal": f"claim lost: {error}"})
            raise RequestRejected(f"the claim of this request is not held: {error}") from error
        except Exception as error:
            await self._record_and_write(entry, {"withdrawal": f"claim not attached: {error!r}"})
            raise

    def _enqueue(
        self, entry: LogEntry, request: TestRequest, environment: object, needs: tuple[BuildNeed, ...]
    ) -> None:
        state = State.PENDING_BUILD if self._builds.wait(entry.request_id, needs) else State.QUEUED
        self._queue.push(QueuedTest(request, entry.priority, 0, environment, entry.queued_at, state))

    async def _already_final(self, entry: LogEntry) -> bool:
        if self._records is None:
            return False
        try:
            record = await self._records.record(entry.request_id)
        except UnknownRequest:  # logged but the blackboard never heard of it: the crash came between the two writes
            return False
        return record.result is not None or record.withdrawn_at is not None

    async def _recover_waiting(self, entry: LogEntry) -> None:
        request = TestRequest.from_document(entry.request)
        try:
            prepared = await self._acceptance.prepare(request, replay=True)
            await self._publish(entry, request)
        except RequestRejected as error:
            if entry.outcome is None:  # a lost claim has recorded its withdrawal already
                await self._record_and_write(entry, {"withdrawal": f"not recoverable: {error}"})
            return
        self._enqueue(entry, request, prepared.environment, self._builds.plan(request, prepared.environment))

    # --- running -------------------------------------------------------------------------------------------------

    def _parallel_limit(self) -> int | None:
        """The most tests the toolbox's own cards run at once: ``None`` here, as this toolbox has no cards of its own
        to count; :class:`~hyperloom.toolbox.leased_toolbox.LeasedToolbox` reads it off its leases."""

        return None

    def _pump(self) -> None:
        """Start every test the queue hands out. The queue stays held for a test that waits at its turn for the running
        tests to end only while one run of it, begun at their expected end (:meth:`_running_seconds_left`), ends by the
        deadline of its turn: one that would not is withdrawn now, so the tests behind it start beside the running ones.

        That end is an expectation, so every call looks at the hold again, and the scheduler that gives a branch its
        deadline sets the policy, which calls this, with every tick of EXPLORE. A hold taken behind a test that then
        outruns every finished test is given up at the next look unless that test may take as long again; a test behind
        it that takes longer than the test the queue was held for, by more than the time the hold had to spare, has
        missed its own deadline by then. A held test of whose kind none has finished is not checked, as at its submit."""
        if self._closed:
            return
        while (item := self._queue.take(self._parallel_limit())) is not None:
            # It waited for cards, or its deadline came forward, since it was admitted; its builds are ready.
            if not self._withdraw_if_late(item, 0.0):
                item.started_at = self._clock()
                self._tasks[item.request_id] = self._spawn(self._run(item))
        held = self._queue.waits_alone()
        if held is not None and self._withdraw_if_late(held, self._running_seconds_left()):
            self._pump()

    def _withdraw_if_late(self, item: QueuedTest, wait: float) -> bool:
        """Withdraw ``item`` unstarted when one run of it, begun ``wait`` seconds from now, would end past the deadline
        of its turn (:meth:`~hyperloom.toolbox.queue.QueuePolicy.turn_deadline`); whether it was withdrawn."""
        try:
            deadline = self._queue.policy.turn_deadline(item.request)
            self._check_deadline(item.request, (), self._clock() + wait, deadline)
        except RequestRejected as late:
            after = f", begun once the running tests have ended (expected to end in {wait:.0f} s)" if wait else ""
            self._queue.remove(item.request_id)
            self._builds.forget(item.request_id)
            self._tasks[item.request_id] = self._spawn(self._withdraw_unstarted(item.request_id, f"{late}{after}"))
            return True
        return False

    def _running_seconds_left(self) -> float:
        """The seconds until the running tests are expected to have ended, none of them sooner than the submit log gives
        reason to: each takes the longest finished test of its kind (:func:`longest_test_seconds`) from when its
        attempt under way began, or the retry it waits for begins, and one that has outrun that takes as long again
        from now, as nothing says when it ends. One whose outcome the log holds has ended and takes no more time: it
        keeps its slot only until that outcome is written. 0 before any test has finished."""
        entries, now = self._log.entries(), self._clock()
        left = 0.0
        for item in self._queue.items():
            entry = self._log.get(item.request_id)
            if item.state is State.RUNNING and (entry is None or entry.waiting):
                began = self._runner.attempt_start(item.request_id)
                longest = longest_test_seconds(entries, item.request.kind)
                end = (now if began is None else began) + longest
                left = max(left, end - now if end > now else longest)
        return left

    async def _withdraw_unstarted(self, request_id: str, reason: str) -> None:
        try:
            entry = self._log.get(request_id)
            if entry is not None:
                await self._record_and_write(entry, {"withdrawal": reason})
        finally:
            self._tasks.pop(request_id, None)

    async def _run(self, item: QueuedTest) -> None:
        try:
            result = await self._execute(item)
            if result.cold_start_seconds is not None:
                self.record_cold_start(result.cold_start_seconds)
            entry = self._log.get(item.request_id)
            if entry is not None:
                await self._record_and_write(entry, {"result": result.to_document()})
            try:
                await self._housekeeping()
            except OSError:  # the host could not be read; the result is written already, and every tick runs this again
                logger.warning(
                    "housekeeping after test %s ended failed; its result stands", item.request_id, exc_info=True
                )
        finally:
            self._queue.remove(item.request_id)
            self._builds.forget(item.request_id)
            self._tasks.pop(item.request_id, None)
            self._pump()

    async def _execute(self, item: QueuedTest) -> TestResult:
        try:
            environment = self._builds.resolved(item.environment)
            job = TestJob(item.request, 1, (), item.priority, environment)
            result = await self._runner.run(job)
        except Exception as error:
            logger.exception("test %s failed in the executor", item.request_id)
            return TestResult(
                request_id=item.request_id,
                validity=Validity.MEASUREMENT_FAILED,
                failure_class=FailureClass.INFRA,
                failure_reason=f"executor error: {error!r}",
                queued_at=item.queued_at,
                builds=self._builds.charges(item.request_id),
            )
        builds = self._builds.charges(item.request_id)
        return replace(result, request_id=item.request_id, queued_at=item.queued_at, builds=builds)

    # --- native builds -------------------------------------------------------------------------------------------

    async def _builds_ready(self, request_id: str) -> None:
        if self._queue.release(request_id, self._clock()):
            self._pump()

    async def _builds_ended(self, request_id: str, end: BuildEnd) -> None:
        """A test its builds ended before it ran: the candidate's compile error, or the build's machine retries spent."""

        self._queue.remove(request_id)
        entry = self._log.get(request_id)
        if entry is not None and entry.waiting:
            result = build_failure_result(request_id, end, self._builds.charges(request_id))
            await self._record_and_write(entry, {"result": result.to_document()})
        self._builds.forget(request_id)
        self._pump()

    async def _notify_build(self, notice: BuildNotice) -> None:
        await self._sink.notify_build(notice)

    async def _withdraw(self, entry: LogEntry, reason: str) -> bool:
        """Withdraw ``entry`` unless it has an outcome; whether this call withdrew it.

        The outcome is read again after the test's task is cancelled: a result, or another withdrawal, that landed while
        this call waited is kept, never written over (the log, a restart's replay and the blackboard would say
        withdrawn of a measured test).
        """
        if not entry.waiting:
            return False
        self._queue.remove(entry.request_id)
        self._builds.forget(entry.request_id)
        task = self._tasks.pop(entry.request_id, None)
        if task is not None:
            self._executor.withdraw(entry.request_id)  # the task's cancel cannot reach the thread that measures
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        withdrawn = entry.waiting
        if withdrawn:
            await self._record_and_write(entry, {"withdrawal": reason})
        self._pump()
        return withdrawn

    async def _record_and_write(self, entry: LogEntry, outcome: dict[str, object]) -> None:
        self._log.record_outcome(entry.request_id, outcome)
        waiter = self._outcome_events.pop(entry.request_id, None)
        if waiter is not None:
            waiter.set()
        await self._write_outcome(entry)

    async def _write_outcome(self, entry: LogEntry) -> None:
        """Write the logged outcome to the blackboard and settle it; an outcome the blackboard refuses stays unsettled and
        is retried by :meth:`tick` and the next start."""

        outcome = entry.outcome or {}
        for attempt in range(WRITE_RETRIES):
            try:
                if "withdrawal" in outcome:
                    await self._sink.write_withdrawal(Withdrawal(entry.request_id, str(outcome["withdrawal"])))
                else:
                    await self._sink.write_result(TestResult.from_document(outcome["result"]))
            except ConflictingWrite:
                break  # the blackboard already holds another final state for this request; there is nothing to write
            except (BlackboardError, OSError, ValueError):  # the blackboard refused or could not store the outcome
                logger.warning(
                    "the blackboard refused the outcome of %s (try %d)", entry.request_id, attempt + 1, exc_info=True
                )
                await asyncio.sleep(0)
                continue
            break
        else:
            return
        self._log.settle(entry.request_id)

    # --- node failures -------------------------------------------------------------------------------------------

    async def _node_failed(self, node: str, reason: str) -> None:
        """Count and log a failure held against ``node``, which stays in service: every test runs on this machine's one
        node."""

        failures = self._quarantine.count_failure(node)
        logger.info("node %s not quarantined: single node (%d failures counted; latest: %s)", node, failures, reason)

    async def _tick_loop(self) -> None:
        while True:
            await asyncio.sleep(self._tick_seconds)
            try:
                await self.tick()
            except OSError:  # the host could not be read; any other error ends the loop and the toolbox raises it
                logger.warning("a tick failed; the next one runs in %.0f s", self._tick_seconds, exc_info=True)


__all__ = ["RealToolbox", "ToolboxStores", "ToolboxTuning"]
