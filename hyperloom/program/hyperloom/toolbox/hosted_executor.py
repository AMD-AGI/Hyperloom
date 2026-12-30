# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The executor that runs one attempt of a test through the hosted measurement implementation.

``HostedExecutor.run`` turns the accepted request and what acceptance compiled into the measurement socket's
``TestCall``, runs it with ``HostedMeasurementBackend.run_test`` (in a worker thread) and turns the ``TestOutcome`` back
into the attempt's ``TestResult``. It never retries: the same ``task_id`` again is the next attempt, with a fresh
sandbox, and :class:`~.attempts.AttemptRunner` decides when to ask for it.

A result is reported as succeeded only when the backend's journal says its bundle was verified, archived and was made by
the sandbox the outcome names. An end that is not a measurement (a rejected sheet or result) is a
:class:`~.attempts.MeasurementRefused`; a stop is a cancellation, so the test stays in the submit log and runs on the
next start. What the landed rounds and the signed manifest say is read in :mod:`~hyperloom.toolbox.landed_values`, and
a recorded result is checked against its archived bundle in :mod:`~hyperloom.toolbox.reverify`.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

from hyperloom.common.benchmark_config import read_benchmark_point
from hyperloom.contracts.gate import ResultUnverified
from hyperloom.contracts.measurement import (
    AccuracyValue,
    AgentxCheckpointRuling,
    FailureClass,
    PhaseTiming,
    Purpose,
    RoundPhase,
    RoundValue,
    SandboxFacts,
    TestKind,
    TestRequest,
    TestResult,
    Validity,
)
from hyperloom.contracts.toolbox import WorkloadKind
from hyperloom.frameworks.framework_registry import native_component
from hyperloom.launch.frozen_base import BaseLaunchMismatch, frozen_base
from hyperloom.launch.server_pins import read_server_pins
from hyperloom.measure.agentx_requests import read_round_classes
from hyperloom.measure.archive import ArchiveError
from hyperloom.measure.boot_watch import boot_seconds
from hyperloom.measure.bundle import ResultRejected
from hyperloom.measure.checkpoint import read_ruling
from hyperloom.measure.failures import Disposition, classify_test_failure
from hyperloom.measure.fake_gain import PREFIX_CACHE_OFF_ERROR_CLASS, RoundUnreadable, baseline_prefix_cache_refusal
from hyperloom.measure.hosted import HostedMeasurementBackend
from hyperloom.measure.hosted_log import FAILURE_DETAIL_CHARS, STATE_FINISHED
from hyperloom.measure.manifest import ResultManifest
from hyperloom.measure.phases import RESULT_READ, account
from hyperloom.measure.points import AcceptedMeasurement
from hyperloom.measure.profile_traces import PROFILE_DIR, has_step_traces, has_traces
from hyperloom.measure.repro import ReproError, read_verdict
from hyperloom.measure.socket import (
    MeasurementTimeout,
    RoundOutcome,
    RoundPlan,
    SessionFacts,
    TestCall,
    TestMeta,
    TestOutcome,
)
from hyperloom.rounds.suite.rounds import staged_tool_cache
from hyperloom.toolbox.acceptance import backend_kind
from hyperloom.toolbox.attempts import (
    UNMEASURED_KINDS,
    MeasurementRefused,
    TestJob,
    carries_request_classes,
)
from hyperloom.toolbox.landed_values import (
    concurrencies_of,
    jit_cache_states,
    nonfatal_warnings,
    round_values,
    scores,
)
from hyperloom.toolbox.merge_smoke import MERGE_SMOKE, SMOKE_NOT_RUN, MergeSmoke, SmokeNotRun
from hyperloom.toolbox.reverify import first_difference
from hyperloom.toolbox.table_hits import read_table_hits, runtime_findings
from hyperloom.toolbox.timing_lines import read_test_timing_lines
from inference_suite import StagingError, normalised_manifest

__all__ = [
    "DEFAULT_TEST_TIMEOUT_SEC",
    "HostedExecutor",
    "OUTPUTS_DIR",
    "SessionNotMeasurable",
    "TEST_SILENCE_TIMEOUT_SEC",
    "session_facts",
]

log = logging.getLogger(__name__)

DEFAULT_TEST_TIMEOUT_SEC = 3600
#: How long a round may go without server-log growth or benchmark output once the server is ready before it is reaped
#: as hung. A serving benchmark writes ``server.log`` continuously, so ten quiet minutes is a hang, not a slow test.
TEST_SILENCE_TIMEOUT_SEC = 600.0
#: Where a test's landed files go, below the session directory: ``tests/<request_id>/attempt-<n>``.
OUTPUTS_DIR = "tests"
_MANIFEST = "manifest.json"
_SWEEP = "conc_sweep"
#: A profiled round, and a repro case's server, run once with no warmup: neither is a statistic. A scriptable test runs
#: none either: its script warms itself up before the runs it times, and a warmup round would load the model again.
_NO_WARMUP = RoundPlan(warmup_rounds=0)
_REASON_DETAIL_CHARS = 300
_ELIDED = " ... "
#: What an infrastructure failure's reason keeps of what the runner or the platform said: its beginning, which names the
#: failing step, with room for the sandbox and node it names after the runner's bounded message.
_INFRA_DETAIL_CHARS = FAILURE_DETAIL_CHARS + 300
#: Why a profile whose traces are all CUDA-graph capture sidecars is no result: the server's log has
#: ``POST /start_profile`` but never ``Profiling starts`` when the run's last forward step comes before the step the
#: capture window starts at (speculative decoding, which takes several tokens per step, gets there sooner).
PROFILE_WITHOUT_STEPS = (
    "profile_without_steps: the profile holds only CUDA-graph capture traces; the profiler never recorded a serving "
    "step (the server log says whether 'Profiling starts' followed /start_profile)"
)
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")


class SessionNotMeasurable(ValueError):
    """The session froze no base launch, froze server pins that cannot be read, or the application's tool cache holds no
    staging this interpreter can identify."""


def session_facts(session: Path) -> SessionFacts:
    """What every test of the session at ``session`` carries: its frozen base launch, the server pins frozen beside it,
    and the normalised manifest of the inference_suite staging the application's tool cache holds. A v2 sheet needs the
    base and the staging, so a session missing either is refused before any test.

    Raises:
        SessionNotMeasurable: The session froze no base, its server pins cannot be read, or the tool cache holds no
            staging that can be identified: none, or one that is not what its locks pin.
        BaseLaunchMismatch: The session's ``base_launch.json`` is not the base it recorded, or its client is off the
            InferenceX pin.
    """
    frozen = frozen_base(session)
    if frozen is None:
        raise SessionNotMeasurable(f"the session {session} froze no base launch")
    tool_cache = staged_tool_cache()
    try:
        staging = normalised_manifest(tool_cache)
    except StagingError as exc:
        raise SessionNotMeasurable(f"the inference_suite staging in {tool_cache} cannot be identified: {exc}") from exc
    try:
        pins = read_server_pins(session)
    except (OSError, ValueError) as exc:
        raise SessionNotMeasurable(f"the server pins the session {session} froze cannot be read: {exc}") from exc
    return SessionFacts(staging=staging, base_launch=frozen.launch, server_pins=pins)


class _Span(NamedTuple):
    """The instants an attempt was started and its backend returned, on the executor's clock."""

    started: float
    returned: float


class HostedExecutor:
    """Runs one attempt of a test through ``backend``.

    Args:
        backend: A started hosted backend; the executor never starts or closes it.
        session_dir: The session directory; test output lands below ``<session_dir>/tests`` and a result's
            ``output_dir`` is relative to it.
        timeout_sec: The timeout of one attempt.
        boot_budget_sec: How long, at least, the server of each round of an attempt may take to be ready
            (``TestCall.boot_budget_sec``); ``None`` gives it the backend's default share of ``timeout_sec``.
        workload_kind: The campaign's workload; an AgentX baseline served with the prefix cache off does not end
            ``succeeded``.

    Attributes:
        smoke: The merge smoke every test with patches passes before its first sandbox is asked for
            (:mod:`~hyperloom.toolbox.merge_smoke`), which the toolbox's builder sets from the host's
            environment; ``None``, the default, for none.
    """

    smoke: MergeSmoke | None = None

    def __init__(
        self,
        backend: HostedMeasurementBackend,
        session_dir: Path,
        *,
        timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
        boot_budget_sec: int | None = None,
        workload_kind: WorkloadKind = WorkloadKind.INFERENCEX,
    ) -> None:
        self._backend = backend
        self._session = Path(session_dir)
        self._timeout = timeout_sec
        self._boot_budget = boot_budget_sec
        self._clock: Callable[[], float] = time.time
        self._workload = workload_kind
        #: The requests whose smoke passed: a retry in a fresh sandbox does not ask again.
        self._smoked: set[str] = set()

    async def run(self, job: TestJob) -> TestResult:
        request, accepted = job.request, job.environment
        request_id = request.request_id or ""
        if not isinstance(accepted, AcceptedMeasurement):
            raise MeasurementRefused(
                f"the hosted executor needs the accepted measurement, got {type(accepted).__name__}"
            )
        smoked = await self._merge_smoke(request_id, accepted)
        if smoked is not None:
            return smoked
        call = self._call(job, accepted)
        started = self._clock()
        try:
            outcome = await asyncio.to_thread(self._backend.run_test, call)
        except subprocess.TimeoutExpired as expired:
            return self._timed_out(request_id, started, expired)
        result = self._result(request, accepted, call, outcome, _Span(started, self._clock()))
        if result.validity is not Validity.SUCCEEDED:
            return result
        component = native_component(self._session_facts.base_launch.framework)
        return replace(result, **await asyncio.to_thread(self._log_readings, request, call, outcome, component))

    async def _merge_smoke(self, request_id: str, accepted: AcceptedMeasurement) -> TestResult | None:
        """The attempt's result when the merge smoke ends it before a sandbox is asked for, else ``None``.

        A candidate whose patched Python does not compile or import fails as the candidate's (``merge_smoke``); a smoke
        that could not run is an infrastructure failure (``smoke_not_run``), never held against the candidate.
        """
        smoke = self.smoke
        if smoke is None or request_id in self._smoked:
            return None
        started = self._clock()
        try:
            error = await asyncio.to_thread(smoke.check, accepted.environment, accepted.points)
        except SmokeNotRun as exc:
            log.warning("test %s: the merge smoke could not run: %s", request_id, exc)
            return self._unmeasured(request_id, FailureClass.INFRA, f"{SMOKE_NOT_RUN}: {exc}", started)
        if error is not None:
            log.info("test %s: the merge smoke failed, no sandbox is asked for: %s", request_id, error)
            return self._unmeasured(request_id, FailureClass.CANDIDATE, f"{MERGE_SMOKE}: {error}", started)
        self._smoked.add(request_id)
        return None

    def _unmeasured(self, request_id: str, failure: FailureClass, reason: str, started: float) -> TestResult:
        """The result of an attempt that began at ``started`` and failed before any sandbox was asked for."""
        return TestResult(
            request_id=request_id,
            validity=_validity_of(failure),
            failure_class=failure,
            failure_reason=reason,
            started_at=started,
            finished_at=self._clock(),
        )

    @functools.cached_property
    def _session_facts(self) -> SessionFacts:
        """Read on the first test and kept: the base is frozen, and the staging the application holds is fixed for the
        session. A session that cannot be measured is not cached, so every test is refused with the reason."""
        try:
            return session_facts(self._session)
        except (SessionNotMeasurable, BaseLaunchMismatch) as exc:
            raise MeasurementRefused(f"the session cannot be measured: {exc}") from exc

    def withdraw(self, request_id: str) -> None:
        """End the running attempt of ``request_id``: its sandbox is closed and its cards go back to the pool."""
        self._backend.withdraw(request_id)

    # -- verifying a recorded result again -------------------------------------------------------------------------

    def difference(self, result: TestResult) -> str | None:
        """Why ``result`` does not follow from its archived bundle, or ``None`` when it does (blocking): the first
        recorded field the bundle, verified again, does not support
        (:func:`~hyperloom.toolbox.reverify.first_difference`). Raises what the backend raises for a bundle that does
        not verify."""
        return first_difference(self._backend, result)

    async def reverify(self, result: TestResult) -> None:
        """Raise :class:`ResultUnverified` naming why ``result`` does not follow from its archived bundle, or why the
        bundle cannot be checked (a rejected bundle, an archive that cannot be read)."""
        request_id = result.request_id
        try:
            difference = await asyncio.to_thread(self.difference, result)
        except ResultRejected as exc:
            raise ResultUnverified(
                request_id, f"the bundle was rejected ({exc.reason.value}): {_one_line(exc.detail)}"
            ) from None
        except ArchiveError as exc:
            raise ResultUnverified(request_id, f"the archive cannot be read: {_one_line(str(exc))}") from None
        except OSError as exc:
            raise ResultUnverified(request_id, f"the archive cannot be read: {type(exc).__name__}") from None
        if difference:
            raise ResultUnverified(request_id, difference)

    # -- the call --------------------------------------------------------------------------------------------------

    def _call(self, job: TestJob, accepted: AcceptedMeasurement) -> TestCall:
        """The call of this attempt, which lands in a directory of its own, named by the number the backend's journal
        gives it."""
        request = job.request
        request_id = request.request_id or ""
        attempt = self._backend.journal.next_attempt(request_id)
        unwarmed = request.kind in UNMEASURED_KINDS or self._workload is WorkloadKind.SCRIPTABLE
        return TestCall(
            points=accepted.points,
            environment=accepted.environment,
            output_dir=self._session / OUTPUTS_DIR / request_id / f"attempt-{attempt}",
            timeout_sec=self._timeout * _servers_booted(accepted.points),
            boot_budget_sec=self._boot_budget,
            silence_timeout_sec=TEST_SILENCE_TIMEOUT_SEC,
            cwd=str(self._session),
            task_id=request_id,
            kind=backend_kind(request.kind),  # type: ignore[arg-type]
            prep=_SWEEP if request.kind is TestKind.SWEEP or len(accepted.points) > 1 else "grid",
            accuracy=request.accuracy,
            rounds=_NO_WARMUP if unwarmed else RoundPlan(),
            meta=TestMeta(
                purpose=request.purpose.value,
                priority=job.priority,
                branch_id=request.branch_id,
                parent_commit=request.parent_commit,
                retest_of=request.retest_of,
            ),
            avoid_nodes=tuple(job.avoid_nodes),
            attachments=request.attachments if request.kind is TestKind.REPRO else (),
            checkpoint=accepted.checkpoint,
            session_facts=self._session_facts,
        )

    # -- the outcome -----------------------------------------------------------------------------------------------

    def _result(
        self, request: TestRequest, accepted: AcceptedMeasurement, call: TestCall, outcome: TestOutcome, span: _Span
    ) -> TestResult:
        request_id = request.request_id or ""
        failure = None if outcome.failure_class is None else FailureClass(outcome.failure_class)
        if failure is None:
            _refuse_unless_measured(outcome)
        facts = replace(outcome.sandbox, backend=outcome.sandbox.backend or "hosted")
        audit = self._audit(request_id, call, outcome)
        if failure is None and not audit:
            raise MeasurementRefused("the result is not recorded as a verified bundle of this sandbox")
        refusal = self._cacheless_baseline(request, outcome) if failure is None else ""
        if refusal:
            failure = FailureClass.CANDIDATE
        finished = self._clock()
        measured = self._measured(request, accepted, call, outcome) if failure is None else {}
        # What the attempt's directory holds counts only when a verified bundle landed it: an attempt that ended without
        # one holds at most the host's saved copy of its runner's files, which is never a sample, a ruling or a check.
        landed = call.output_dir if audit else None
        return TestResult(
            request_id=request_id,
            validity=_validity_of(failure),
            failure_class=failure,
            failure_reason=refusal or _failure_reason(outcome, failure),
            sandbox=facts,
            output_dir=call.output_dir.relative_to(self._session).as_posix(),
            started_at=span.started,
            finished_at=finished,
            gpu_seconds=max(0.0, finished - span.started) * facts.gpu_count,
            # A landed bundle's stamps are a sample whether the test succeeded or not.
            cold_start_seconds=boot_seconds(landed) if landed is not None else None,
            agentx_checkpoint=_ruling(request_id, call, landed),
            **measured,
            **_phase_fields(outcome.phases, span, finished, facts.gpu_count),
            **audit,
        )

    def _measured(
        self, request: TestRequest, accepted: AcceptedMeasurement, call: TestCall, outcome: TestOutcome
    ) -> dict[str, Any]:
        """The ``TestResult`` fields only a test that did not fail has: its rounds and scores, where a profile's traces
        are, a repro's verdict, and its warnings."""
        rounds, accuracy = _measured_values(request, accepted, outcome)
        cards = outcome.sandbox
        return {
            "rounds": rounds,
            "accuracy": accuracy,
            "profile_location": self._profile_location(call) if request.kind is TestKind.PROFILE else "",
            "repro_verdict": _landed_verdict(call) if request.kind is TestKind.REPRO else "",
            "nonfatal_warnings": nonfatal_warnings(
                outcome.rounds, cards.card_occupancy, cards.card_occupancy_reason, outcome.notes
            ),
        }

    def _log_readings(
        self, request: TestRequest, call: TestCall, outcome: TestOutcome, component: str | None
    ) -> dict[str, Any]:
        """The ``TestResult`` fields read from the logs a succeeded test landed (blocking: a server log of a long test
        is large, and a round's export holds a line for every request): how much of each kernel table its recipe loads
        the server hit, the last lines the server logs time its requests with, for a server built from
        ``component``'s checkout, and, for each measured round of an AgentX test, how many of its requests the client
        marked failed by class."""
        landed = call.output_dir
        hits = read_table_hits(call.environment, call.points, landed)
        readings: dict[str, Any] = {
            "table_hits": hits,
            "runtime_findings": runtime_findings(hits),
            "timing_lines": read_test_timing_lines(component, landed),
        }
        if carries_request_classes(self._workload, request, Validity.SUCCEEDED):
            readings["request_classes"] = read_round_classes(outcome.rounds, landed, concurrencies_of(call.points))
        return readings

    def _profile_location(self, call: TestCall) -> str:
        """Where the landed traces of a profile test are, relative to the session; a profile with none is no result, and
        neither is one whose traces are all CUDA-graph capture sidecars: its profiler never recorded a serving step, so
        no analysis of it can give op shares."""
        directory = call.output_dir / PROFILE_DIR
        if not has_traces(directory):
            raise MeasurementRefused("the verified profile result holds no trace file")
        if not has_step_traces(directory):
            raise MeasurementRefused(PROFILE_WITHOUT_STEPS)
        return directory.relative_to(self._session).as_posix()

    def _cacheless_baseline(self, request: TestRequest, outcome: TestOutcome) -> str:
        """Why an AgentX baseline measured with the prefix cache off is refused, or ``""`` (main's #1884).

        Every candidate is graded against the baseline, so a cold-cache one would credit the cache itself as a gain.
        """
        if self._workload is not WorkloadKind.AGENTX or request.purpose is not Purpose.BASELINE:
            return ""
        for item in outcome.rounds:
            if item.phase != RoundPhase.MEASURE:
                continue
            try:
                reason = baseline_prefix_cache_refusal(Path(item.output_dir))
            except RoundUnreadable as exc:
                raise MeasurementRefused(f"the verified baseline round is unreadable: {exc}") from None
            if reason:
                return f"{PREFIX_CACHE_OFF_ERROR_CLASS}: {reason}"
        return ""

    def _timed_out(self, request_id: str, started: float, expired: subprocess.TimeoutExpired) -> TestResult:
        """A timeout is an unclear failure: the sandbox is read from the journal, the node is not known."""
        record = self._backend.journal.latest(request_id)
        verdict = classify_test_failure(returncode=0, timed_out=True)
        sandbox = record.sandbox_id if record is not None and record.sandbox_id else f"hosted-{request_id}"
        finished = self._clock()
        phases = expired.phases if isinstance(expired, MeasurementTimeout) else ()
        return TestResult(
            request_id=request_id,
            validity=Validity.CANDIDATE_FAILED,
            failure_class=verdict.failure_class,
            failure_reason=verdict.failure_reason,
            sandbox=SandboxFacts(sandbox_id=sandbox, backend=self._backend.name),
            started_at=started,
            finished_at=finished,
            **_phase_fields(phases, _Span(started, finished), finished, 0),
        )

    def _audit(self, request_id: str, call: TestCall, outcome: TestOutcome) -> dict[str, Any]:
        """The ``TestResult`` fields the journal supports of a verified, archived bundle: its hash and signing key, and
        from the archived manifest its fingerprints and cache states. Empty unless the journal's newest line of the
        request is the finished one of the outcome's sandbox and of this attempt's directory, and says that."""
        record = self._backend.journal.latest(request_id)
        if record is None or record.state != STATE_FINISHED or record.sandbox_id != outcome.sandbox.sandbox_id:
            return {}
        extra = record.extra
        manifest_sha = extra.get("manifest_sha256")
        if extra.get("verified") is not True or not manifest_sha or Path(record.output_dir) != call.output_dir:
            return {}
        fields: dict[str, Any] = {
            "manifest_sha256": manifest_sha,
            "signing_key_fingerprint": extra.get("signing_key_fingerprint"),
        }
        manifest = _archived_manifest(str(extra.get("archive") or ""), manifest_sha)
        if manifest is not None:
            fields.update(
                spec_fingerprint=manifest.spec_fingerprint,
                surface_sha256=manifest.surface_sha256,
                jit_cache=jit_cache_states(manifest),
            )
        return fields


def _phase_fields(phases: tuple[PhaseTiming, ...], span: _Span, finished: float, gpus: int) -> dict[str, Any]:
    """The ``TestResult`` fields that say where an attempt's wall time went: the backend's phases, the executor's own
    reading of the result, and the seconds left over; none for a backend that stamped no phases."""
    if not phases:
        return {}
    read = (PhaseTiming(RESULT_READ, span.returned, finished - span.returned),) if finished > span.returned else ()
    accounted = account((*phases, *read), finished - span.started, gpus)
    return {"phases": accounted.phases, "unaccounted_seconds": accounted.unaccounted_seconds}


def _one_line(text: str) -> str:
    return _CONTROL_CHARS.sub(" ", text.strip())[:_REASON_DETAIL_CHARS]


def _ruling(request_id: str, call: TestCall, landed: Path | None) -> AgentxCheckpointRuling | None:
    """The ruling the AgentX checkpoint made on the measured round, read from the verified bundle that ``landed``; a test
    that carried no checkpoint has none, and one that holds none (its window never closed, or no bundle landed) is
    logged, so the CLOSE report's count of unjudged tests can be traced."""
    if call.checkpoint is None:
        return None
    try:
        ruling = None if landed is None else read_ruling(landed)
    except (OSError, ValueError) as exc:
        raise MeasurementRefused(f"the AgentX checkpoint's ruling cannot be read: {exc}") from exc
    if ruling is None:
        log.warning("agentx_checkpoint: %s ran under the checkpoint and it ruled on none", request_id)
    return ruling


def _measured_values(
    request: TestRequest, accepted: AcceptedMeasurement, outcome: TestOutcome
) -> tuple[tuple[RoundValue, ...], tuple[AccuracyValue, ...]]:
    """The rounds and accuracy a successful test reports.

    A profile test reports none: its one round ran with the profiler on, so its numbers are not a measurement and the
    rule gate, which reads measure-phase rounds, finds nothing to compare. A repro test measures nothing either: it
    reports a verdict. Every other kind must hold a readable measured round.
    """
    if request.kind in UNMEASURED_KINDS:
        return (), ()
    rounds = round_values(outcome.rounds, concurrencies_of(accepted.points))
    if not any(r.phase == RoundPhase.MEASURE for r in rounds):
        raise MeasurementRefused("the verified result holds no readable measured round")
    return rounds, _accuracy_values(outcome.rounds, wanted=request.accuracy)


def _accuracy_values(rounds: tuple[RoundOutcome, ...], *, wanted: bool) -> tuple[AccuracyValue, ...]:
    """The scores of the accuracy rounds, in round order; none for a request that asked for none.

    A request that asked for accuracy and got no round, or a round with no score, is not a result: a test that
    "succeeds" without the number it was run for would be read as a pass of the accuracy gate.
    """
    if not wanted:
        return ()
    evaluated = [r for r in rounds if r.phase == RoundPhase.ACCURACY]
    if not evaluated:
        raise MeasurementRefused("the request asked for accuracy but the verified result has no accuracy round")
    if any(not r.accuracy for r in evaluated):
        raise MeasurementRefused("the verified result's accuracy round holds no accuracy score")
    return scores(evaluated)


def _landed_verdict(call: TestCall) -> str:
    """The verdict of a repro test, read from the files its verified bundle landed; none is no result."""
    try:
        return read_verdict(call.output_dir)
    except ReproError as exc:
        raise MeasurementRefused(f"the verified repro result holds no verdict: {exc}") from None


def _refuse_unless_measured(outcome: TestOutcome) -> None:
    """An outcome with no failure class is a success only at return code 0; any other end is not a measurement."""
    if outcome.returncode == 0:
        return
    verdict = classify_test_failure(returncode=outcome.returncode)
    if verdict.disposition is Disposition.STOPPED:
        raise asyncio.CancelledError(verdict.failure_reason)  # the run is stopping: the test is picked up at restart
    detail = _both_ends((outcome.stderr or "").strip(), _REASON_DETAIL_CHARS)
    raise MeasurementRefused(f"{verdict.failure_reason or 'unclassified end'}: {detail}".strip(": "))


def _both_ends(text: str, limit: int) -> str:
    """``text`` when it fits in ``limit`` characters, else its beginning and its end: the beginning names what was
    refused (a runner's one-line refusal starts with it), the end what the backend added (the sheet's version)."""
    if len(text) <= limit:
        return text
    half = (limit - len(_ELIDED)) // 2
    return f"{text[:half]}{_ELIDED}{text[-half:]}"


def _failure_reason(outcome: TestOutcome, failure: FailureClass | None) -> str | None:
    """The reason of a failed outcome; an infrastructure failure also says what the runner reported.

    Without the runner's own message a runner that could not start is only ``runner_start_failed``, and nobody can tell
    a missing tool checkout from a broken interpreter.
    """
    if failure is None:
        return None
    reason = outcome.failure_reason
    detail = _CONTROL_CHARS.sub(" ", (outcome.stderr or "").strip()[:_INFRA_DETAIL_CHARS]).strip()
    if failure is not FailureClass.INFRA or not detail or detail == reason:
        return reason
    return detail if reason and detail.startswith(reason) else f"{reason}: {detail}"


def _validity_of(failure: FailureClass | None) -> Validity:
    if failure is None:
        return Validity.SUCCEEDED
    return Validity.MEASUREMENT_FAILED if failure is FailureClass.INFRA else Validity.CANDIDATE_FAILED


def _archived_manifest(location: str, manifest_sha256: str) -> ResultManifest | None:
    """The manifest in the archive, taken only when its bytes hash to the verified ``manifest_sha256``."""
    if not location:
        return None
    try:
        raw = (Path(location) / _MANIFEST).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest_sha256:
            return None
        return ResultManifest.from_bytes(raw)
    except (OSError, ValueError):
        return None


def _servers_booted(points: tuple[Path, ...]) -> int:
    """How many test timeouts a test of ``points`` may run for: one per level of a prompt dataset's sweep, whose levels
    each boot a server of their own (``BenchmarkPoint.sweeps_on_cold_servers``), else one. An AgentX test keeps the
    one it is given."""
    cold = len(points) > 1 and read_benchmark_point(points[0]).sends_prompt_dataset
    return len(points) if cold else 1
