# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A toolbox that measures nothing: the real toolbox with a fake executor and seeded, configurable results.

:class:`FakeToolbox` is a :class:`~hyperloom_multibranch.toolbox.toolbox.RealToolbox` whose executor is
:class:`FakeExecutor`. Acceptance, the queue (priorities, per-branch K, global limit, backpressure), the retry rules,
quarantine, the submit log and the blackboard writes are the real toolbox's own code, so a test written
against the fake exercises the semantics the hosted executor will have. Only one attempt is faked: the fate drawn for
it, the node it lands on and the values it measures come from :mod:`hyperloom_multibranch.toolbox.tests.fake_model`,
seeded by ``FakeToolboxConfig.seed`` and by the request and attempt number, so a run does not depend on the order tests
ran in.

Time is virtual: each attempt takes ``attempt_seconds`` on a clock that only attempts advance, so results carry
timestamps and GPU seconds and nothing sleeps.
"""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
from dataclasses import dataclass
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol
from unittest.mock import ANY

from hyperloom.contracts.measurement import TestKind, TestRequest, TestResult, Validity
from hyperloom.contracts.recipe import Recipe
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.tests.gpu_free_host import required_scratch_root
from hyperloom_multibranch.contracts.blackboard.interfaces import ClaimService, RecordSearch
from hyperloom_multibranch.contracts.blackboard.records import BuildNotice, QuarantineEvent, Withdrawal
from hyperloom_multibranch.contracts.repo import ExperimentRepo
from hyperloom_multibranch.contracts.toolbox import (
    CancelOutcome,
    MeasurementCapacity,
    RequestRejected,
    WorkloadKind,
)
from hyperloom_multibranch.contracts.gate import ResultUnverified
from hyperloom_multibranch.rulegate.past_reverts import PastReverts
from hyperloom_multibranch.toolbox.attempts import MeasurementRefused, TestJob, carries_request_classes
from hyperloom_multibranch.toolbox.tests.fake_model import (
    AttemptOutcome,
    AttemptConstraints,
    FakeMeasurer,
    FakeToolboxConfig,
    Fate,
    classes_of_rounds,
)
from hyperloom_multibranch.toolbox.pending_builds import BuildDriver
from hyperloom_multibranch.toolbox.queue import QueuePolicy
from hyperloom_multibranch.toolbox.submission_log import SubmissionLog
from hyperloom_multibranch.toolbox.toolbox import AcceptanceSetup, RealToolbox, ToolboxStores, ToolboxTuning


class ToolboxBlackboard(Protocol):
    """What the fake writes to: the blackboard's ``TestRecordSink`` and ``NodeHealth`` (a ``LocalBlackboard`` is one)."""

    async def write_request(self, request: object) -> object:
        """Record a test request as submitted."""

    async def write_result(self, result: object) -> object:
        """Record what a test came to."""

    async def write_withdrawal(self, withdrawal: Withdrawal) -> object:
        """Record that a request was withdrawn before it ran."""

    async def notify_build(self, notice: BuildNotice) -> None:
        """Record where a native build a test waits on has got to."""

    async def record_quarantine(self, event: QuarantineEvent) -> None:
        """Record a node put in or taken out of quarantine."""

    async def quarantined(self) -> Sequence[QuarantineEvent]:
        """The quarantine events recorded so far, in order."""


class MemoryBlackboard:
    """The blackboard the fake writes to when it is given none: it keeps what it is told, in order."""

    def __init__(self) -> None:
        self.log: list[tuple[str, object]] = []

    async def write_request(self, request: object) -> None:
        self.log.append(("request", request))

    async def write_result(self, result: object) -> None:
        self.log.append(("result", result))

    async def write_withdrawal(self, withdrawal: Withdrawal) -> None:
        self.log.append(("withdrawal", withdrawal))

    async def notify_build(self, notice: BuildNotice) -> None:
        self.log.append(("build", notice))

    async def record_quarantine(self, event: QuarantineEvent) -> None:
        self.log.append(("quarantine", event))

    async def quarantined(self) -> list[QuarantineEvent]:
        return []

    def of(self, kind: str) -> list:
        """What was written of ``kind`` (``request``, ``result``, ``withdrawal``, ``build``, ``quarantine``), in order."""
        return [item for name, item in self.log if name == kind]


#: The root commit of a fake toolbox given no repository.
_ROOT = "root"


class _Repo:
    """The repository acceptance reads a parent's recipe and the root's from.

    With a ``repo`` the recipe is the one that repository holds for the commit, read as the real toolbox reads it, so a
    parent that pins a component takes a delta of patches only; a commit the repository does not know is an unknown
    parent; the root is that repository's. Without one every parent exists and is its branch's head, and its recipe
    is the empty one on the fake's image, which pins no component, and so is the root's. ``parent_exists`` narrows
    the parents either way: a commit it refuses is unknown.
    """

    def __init__(
        self, image: str, parent_exists: Callable[[str], bool] | None, repo: ExperimentRepo | None = None
    ) -> None:
        self._image, self._exists, self._repo = image, parent_exists, repo

    async def root(self) -> str:
        return await self._repo.root() if self._repo is not None else _ROOT

    async def head(self, branch: str) -> str:
        return await self._repo.head(branch) if self._repo is not None else ANY

    async def read_recipe(self, commit: str) -> Recipe:
        if commit != _ROOT and self._exists is not None and not self._exists(commit):
            raise KeyError(commit)
        if self._repo is not None:
            return await self._repo.read_recipe(commit)
        return Recipe(base_image_digest=self._image)


class _NoPlanner:
    """No environment to compile, no measurement points and no surface to check: every request plans to nothing."""

    blobs = None

    def plan(self, request: TestRequest, parent: Recipe) -> object:
        return None


_MEASURED_FIELDS = (
    "validity",
    "rounds",
    "accuracy",
    "manifest_sha256",
    "signing_key_fingerprint",
    "spec_fingerprint",
    "surface_sha256",
    "request_classes",
)


class FakeExecutor:
    """One attempt, faked: draws the fate, picks the node (away from ``avoid_nodes``, best effort) and measures.

    A drawn measurement failure is a :class:`MeasurementRefused`, as the hosted executor raises it for a rejected spec
    or a result that fails verification. ``gate`` holds attempts back until it is set (``autorun=False``). A result of
    an AgentX ``workload`` counts the failed requests of its measured rounds by class, as the hosted executor's does.
    """

    def __init__(
        self, config: FakeToolboxConfig, *, autorun: bool = True, workload: WorkloadKind = WorkloadKind.INFERENCEX
    ) -> None:
        self.config = config
        self._workload = workload
        self.now = config.start_time
        self.gate = asyncio.Event()
        if autorun:
            self.gate.set()
        self._measurer = FakeMeasurer(config)
        self._scripts: list[tuple[Callable[[TestRequest], bool], list[Fate]]] = []
        self._gpu_seconds: dict[str, float] = {}
        self._produced: dict[str, TestResult] = {}

    def script(self, match: Callable[[TestRequest], bool], fates: Sequence[Fate]) -> None:
        self._scripts.append((match, list(fates)))

    def _forced(self, request: TestRequest, attempt: int) -> Fate | None:
        for match, fates in self._scripts:
            if match(request):
                return fates[attempt] if attempt < len(fates) else None
        return None

    async def run(self, job: TestJob) -> TestResult:
        await self.gate.wait()
        request, request_id, index = job.request, job.request.request_id or "", job.attempt - 1
        constraints = AttemptConstraints(avoid=frozenset(job.avoid_nodes), forced=self._forced(request, index))
        outcome = self._measurer.run(request, request_id, index, constraints)
        started, self.now = self.now, self.now + self.config.attempt_seconds
        gpus = outcome.sandbox.gpu_count if outcome.sandbox is not None else 0
        spent = self._gpu_seconds[request_id] = self._gpu_seconds.get(request_id, 0.0) + (self.now - started) * gpus
        if outcome.fate is Fate.MEASUREMENT:
            raise MeasurementRefused(outcome.failure_reason)
        result = self._produced[request_id] = self._result(request, outcome, started, spent)
        return result

    def withdraw(self, request_id: str) -> None:
        """A faked attempt holds no card, so there is nothing to release."""

    async def reverify(self, result: TestResult) -> None:
        """What the result says of the measurement must be what this executor produced for its request; the runner's
        own bookkeeping (queue time, sandbox marks) is not part of it."""
        produced = self._produced.get(result.request_id)
        if produced is None:
            raise ResultUnverified(result.request_id, "the fake executor produced no result for this request")
        for name in _MEASURED_FIELDS:
            if getattr(produced, name) != getattr(result, name):
                raise ResultUnverified(result.request_id, f"{name}: differs from what the fake executor produced")

    def _result(self, request: TestRequest, outcome: AttemptOutcome, started: float, gpu_seconds: float) -> TestResult:
        """The attempt as a result; the runner decides the request's final validity from the failure class."""

        request_id, measured = request.request_id or "", outcome.fate is Fate.OK
        validity = Validity.SUCCEEDED if measured else self._failed_validity(outcome)
        digest = hashlib.sha256(f"{request_id}/{validity.value}".encode()).hexdigest()
        classes = (
            classes_of_rounds(outcome.rounds) if carries_request_classes(self._workload, request, validity) else ()
        )
        return TestResult(
            request_id=request_id,
            validity=validity,
            failure_class=outcome.failure_class,
            failure_reason=outcome.failure_reason,
            rounds=outcome.rounds,
            accuracy=outcome.accuracy,
            sandbox=outcome.sandbox,
            manifest_sha256=digest if measured else None,
            signing_key_fingerprint="fake-signing-key" if measured else None,
            spec_fingerprint=digest[:16] if measured else None,
            surface_sha256=digest if measured else None,
            output_dir=f"tests/{request_id}",
            started_at=started,
            finished_at=self.now,
            gpu_seconds=gpu_seconds,
            profile_location=f"tests/{request_id}/profile" if measured and request.kind is TestKind.PROFILE else "",
            cold_start_seconds=self.config.attempt_seconds,
            request_classes=classes,
        )

    @staticmethod
    def _failed_validity(outcome: AttemptOutcome) -> Validity:
        return Validity.MEASUREMENT_FAILED if outcome.fate is Fate.INFRA else Validity.CANDIDATE_FAILED


@dataclass(frozen=True)
class FakeWiring:
    """What a :class:`FakeToolbox` is connected to besides its blackboard; every field is optional.

    ``repo`` is the experiment repository acceptance reads each parent's recipe from, as the real toolbox does; its
    recipes must sit on ``FakeToolboxConfig.image_digest``, the active image. Without one a parent's recipe is the
    empty one, so a delta must give a component's upstream repository and commit. ``parent_exists`` answers whether a
    parent commit is known, ``log_path`` places the submit log, ``claims`` and ``records`` are the blackboard's claim and
    record ports and ``workload_kind`` is the campaign's workload. ``builds`` drives the native builds a test waits
    for (a :class:`~hyperloom_multibranch.toolbox.tests.fake_builds.FakeBuildDriver`); without one
    no test needs any. ``clock`` is the clock the toolbox reads, the session's when a session drives it, so the branch
    deadlines it is given are on its base; without one it reads the executor's virtual clock. ``past_reverts`` is the
    measurement store acceptance refuses an explore it holds from; without one it refuses none.
    """

    parent_exists: Callable[[str], bool] | None = None
    log_path: Path | None = None
    claims: ClaimService | None = None
    records: RecordSearch | None = None
    workload_kind: WorkloadKind = WorkloadKind.INFERENCEX
    repo: ExperimentRepo | None = None
    builds: BuildDriver | None = None
    clock: Callable[[], float] | None = None
    past_reverts: PastReverts | None = None


class FakeToolbox(RealToolbox):
    """The real toolbox over a :class:`FakeExecutor`.

    ``autorun=False`` holds every attempt until :meth:`drain`; tests that want queued tests use it with a small
    ``max_parallel_tests``. Without a ``blackboard`` the writes go to a :class:`MemoryBlackboard`; without
    ``wiring.log_path`` the submit log lives in a temporary directory that goes with the toolbox. That directory and
    the blob store's lie in the test's own scratch below pytest's base temporary directory, so a killed run leaves
    nothing on the host: a toolbox built where no conftest names that scratch is refused
    (:func:`~hyperloom.measure.tests.gpu_free_host.required_scratch_root`). The toolbox starts on first use.
    """

    def __init__(
        self,
        config: FakeToolboxConfig | None = None,
        *,
        blackboard: ToolboxBlackboard | None = None,
        autorun: bool = True,
        wiring: FakeWiring = FakeWiring(),
    ) -> None:
        log_path = wiring.log_path
        self.config = config or FakeToolboxConfig()
        self.executor = FakeExecutor(self.config, autorun=autorun, workload=wiring.workload_kind)
        self.clock = wiring.clock or (lambda: self.executor.now)
        self.blackboard = blackboard if blackboard is not None else MemoryBlackboard()
        scratch = required_scratch_root(type(self).__name__)
        self._scratch = None if log_path else tempfile.TemporaryDirectory(prefix="fake-toolbox-", dir=scratch)
        path = log_path or Path(self._scratch.name) / "submissions.jsonl"  # type: ignore[union-attr]
        self._rejections: list[Callable[[TestRequest], RequestRejected | None]] = []
        self._started = False
        self._blob_scratch = tempfile.TemporaryDirectory(prefix="fake-blobs-", dir=scratch)
        self.blobs = LocalBlobStore(Path(self._blob_scratch.name))
        stores = ToolboxStores(
            log=SubmissionLog(path, str(self.config.campaign_id)),
            sink=self.blackboard,  # type: ignore[arg-type]
            health=self.blackboard,  # type: ignore[arg-type]
            claims=wiring.claims,
            records=wiring.records,
            builds=wiring.builds,
        )
        acceptance = AcceptanceSetup(
            _Repo(self.config.image_digest, wiring.parent_exists, wiring.repo),
            _NoPlanner(),
            self.config.image_digest,
            wiring.workload_kind,
            past_reverts=wiring.past_reverts,
        )
        tuning = ToolboxTuning(
            policy=self._policy(self.config.default_k),
            max_infra_retries=self.config.max_infra_retries,
            tick_seconds=self.config.tick_seconds,
            clock=self.clock,
            build_retry_seconds=0.0,
            infra_backoff_seconds=(),
        )
        super().__init__(stores, self.executor, acceptance, tuning=tuning)

    def _policy(self, k: int) -> QueuePolicy:
        return QueuePolicy(
            per_branch_k=k,
            global_concurrency=self.config.max_parallel_tests,
            max_queued_per_branch=self.config.branch_queue_limit,
        )

    # --- what the toolbox knows, read from its log -------------------------------------------------------------------

    @property
    def now(self) -> float:
        """The virtual clock."""

        return self.executor.now

    @property
    def requests(self) -> dict[str, TestRequest]:
        return {e.request_id: TestRequest.from_document(e.request) for e in self._log.entries() if not e.aborted}

    @property
    def results(self) -> dict[str, TestResult]:
        """Every finished test's result, a ``measurement_failed`` one included (the blackboard gets that as a withdrawal)."""

        return {
            e.request_id: TestResult.from_document(e.outcome["result"])
            for e in self._log.entries()
            if e.outcome is not None and "result" in e.outcome
        }

    @property
    def withdrawn(self) -> dict[str, str]:
        """Tests taken back unmeasured, with the reason."""

        return {
            e.request_id: str(e.outcome["withdrawal"])
            for e in self._log.entries()
            if e.outcome is not None and "withdrawal" in e.outcome and "result" not in e.outcome
        }

    # --- the interface, started on first use -------------------------------------------------------------------------

    async def _ensure_started(self) -> None:
        if not self._started:
            self._started = True
            await self.start()

    async def submit_test(self, request: TestRequest) -> str:
        await self._ensure_started()
        self._refuse_rejected(request)
        return await super().submit_test(request)

    async def check_test(self, request: TestRequest) -> None:
        await self._ensure_started()
        self._refuse_rejected(request)
        await super().check_test(request)

    def _refuse_rejected(self, request: TestRequest) -> None:
        for check in self._rejections:
            rejection = check(request)
            if rejection is not None:
                raise rejection

    async def cancel(self, request_id: str) -> CancelOutcome:
        await self._ensure_started()
        return await super().cancel(request_id)

    @property
    def single_node(self) -> bool:
        return len(self.config.nodes) == 1

    async def measurement_capacity(self) -> MeasurementCapacity:
        """Cards of the fake fleet: ``gpu_count`` per node. The fake refuses every test once all nodes are
        quarantined, so the cards of a quarantined node are not usable here (the real toolbox keeps them usable)."""

        per_node = self.config.gpu_count
        usable = len(set(self.config.nodes) - self.quarantined)
        return MeasurementCapacity(len(self.config.nodes) * per_node, usable * per_node)

    async def drain(self) -> None:
        """Release held attempts, run everything queued and wait for every running test."""

        await self._ensure_started()
        self.executor.gate.set()
        await super().drain()

    # --- controls for tests ------------------------------------------------------------------------------------------

    async def set_k(self, k: int) -> None:
        """Tests a branch may run at once, for every branch (the real queue has one K, set through its policy)."""

        if k < 1:
            raise ValueError("a branch needs room for at least one test")
        await self.set_policy(self._policy(k))

    def script(self, match: Callable[[TestRequest], bool], fates: Sequence[Fate]) -> None:
        """Force the fate of the attempts of the requests ``match`` accepts: ``fates[n]`` for attempt ``n``, then random."""

        self.executor.script(match, fates)

    def reject_if(self, check: Callable[[TestRequest], RequestRejected | None]) -> None:
        """Refuse requests at acceptance: ``check`` returns the rejection to raise, or ``None`` to accept."""

        self._rejections.append(check)


__all__ = ["FakeExecutor", "FakeToolbox", "FakeWiring", "MemoryBlackboard", "ToolboxBlackboard"]
