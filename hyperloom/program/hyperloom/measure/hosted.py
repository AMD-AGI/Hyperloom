# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The hosted measurement backend: every test runs in a fresh authoritative sandbox.

``HostedMeasurementBackend.run_test(call)`` is the blocking entry point the tool layer calls once per attempt (from
``asyncio.to_thread``). It builds the instruction sheet, gets a sandbox from the :class:`~.sandboxes.SandboxPool`,
writes the sheet and the ``READY`` marker, waits for the runner's ``status.json``, and accepts a result only after
:func:`~hyperloom.measure.bundle.verify_bundle` proved that the runner of *that* sandbox signed *this* measurement. The
verified bundle goes to the result archive first and to the output directory second, so what a decision rests on can
always be audited from the archive.

A journal (:mod:`.hosted_log`) records every attempt's sandbox before the sheet is written and the attempt's end after
it. An attempt that never reached its end (its process was killed, or its sandbox ended before the sheet was in) is
closed there when its request runs again, which is the next attempt, in a new sandbox.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NoReturn

from hyperloom.contracts.measurement import AccuracyValue, FailureClass, RoundPhase, SandboxFacts
from hyperloom.measure import bundle as bundle_mod
from hyperloom.measure.archive import ARCHIVE_FAILED, MANIFEST_NAME as ARCHIVED_MANIFEST, ArchiveError, DirResultArchive
from hyperloom.measure.bundle import (
    BundleExpectation,
    MaterializeError,
    RecordedBundle,
    RejectReason,
    ResultRejected,
    VerifiedBundle,
)
from hyperloom.measure.failures import (
    RESULT_DOWNLOAD_INCOMPLETE,
    RESULT_READ_FAILED,
    RESULT_REJECTED,
    RUNNER_EXITED,
    RUNNER_LOST,
    RUNNER_START_TIMEOUT,
    SANDBOX_ACQUIRE_TIMEOUT,
    SANDBOX_CREATE_FAILED,
    SPEC_REJECTED,
    TEST_TIMEOUT_REASON,
    Disposition,
    FailureClassification,
    classify_test_failure,
)
from hyperloom.measure.hosted_live import finite_number
from hyperloom.measure.hosted_logs import save_runner_files, write_progress
from hyperloom.measure.hosted_log import (
    STATE_FINISHED,
    STATE_SENT,
    STATE_SUBMITTED,
    JournalCorrupt,
    MeasurementJournal,
    Record,
    bounded,
    runner_status,
    status_evidence,
)
from hyperloom.measure.hosted_spec import SpecContext, SpecRefused, build_spec
from hyperloom.measure.jit.prune import note_used
from hyperloom.measure.jit.publish import PublishTally, publish_contributions
from hyperloom.measure.jit.store import DirJitStore
from hyperloom.measure.manifest import JitCacheFacts, ManifestFile, Outcome, ResultManifest
from hyperloom.measure.phases import ACQUIRED, LANDED, RUNNER_DONE, HostTimeline
from hyperloom.measure.boot_watch import HUNG_BEFORE_READY, PRE_READY_SILENCE_SEC, PreReadySilence
from hyperloom.measure.runner.rounds import ROUNDS_FILE
from hyperloom.measure.runner.service import PROGRESS_FILE, STATUS_FILE
from hyperloom.rounds.round_stops import RUN_CANCELLED_CLASS, RUN_CANCELLED_RETURNCODE
from hyperloom.measure.returncodes import (
    HOSTED_INFRA_FAILURE_RC,
    HOSTED_RESULT_REJECTED_RC,
    HOSTED_RUNNER_UNAVAILABLE_RC,
    HOSTED_SPEC_REJECTED_RC,
)
from hyperloom.measure.sandboxes import (
    DEFAULT_MAX_PARALLEL_TESTS,
    DEFAULT_RUNNER_START_TIMEOUT_SEC,
    DEFAULT_TIMEOUT_SLACK_SEC,
    AcquireTimedOut,
    NoRunnerTemplate,
    PoolClosed,
    PoolLimits,
    RunnerSandbox,
    SandboxPool,
)
from hyperloom.measure.signing import SigningError, verify
from hyperloom.measure.socket import MeasurementTimeout, RoundOutcome, TestCall, TestOutcome
from hyperloom.measure.spec import SPEC_SCHEMA, MeasurementSpec, blob_input_path, fingerprint, spec_sha256
from inference_suite.contracts.layout import REPORT_FILE
from hyperloom.sandbox.socket import (
    Sandbox,
    SandboxCreateFailed,
    SandboxDenied,
    SandboxError,
    SandboxGone,
    SandboxProvider,
    SandboxUnavailable,
)

log = logging.getLogger(__name__)

__all__ = [
    "DOWNLOAD_BUDGET_SEC",
    "DownloadIncomplete",
    "HostedConfig",
    "HOSTED_DIR_NAME",
    "HostedMeasurementBackend",
    "HostedStartError",
    "Reverified",
    "copy_listed",
]

HOSTED_DIR_NAME = "hosted"
BACKEND_NAME = "hosted"
READY_PATH, SPEC_PATH = "/in/READY", "/in/spec.json"
STATUS_PATH, PROGRESS_PATH = f"/out/{STATUS_FILE}", f"/out/{PROGRESS_FILE}"
MANIFEST_PATH, SIGNATURE_PATH, FILES_ROOT = "/out/manifest.json", "/out/manifest.sig", "/out/files"
#: The steps of a landing, marked on the attempt's timeline when each ends. The journal line of the attempt's end says how
#: long each took (``landing_sec``): all of them are file system work below the session directory, and a slow landing
#: is told apart only by its steps. What ``result_landing`` holds beyond them is that journal line and its event.
_VERIFIED, _ROUNDS_READ, _ARCHIVED, _MATERIALIZED, _JIT_PUBLISHED = (
    "read_verified",
    "rounds_read",
    "archived",
    "materialized",
    "jit_published",
)


#: The seconds a sandbox is kept alive for, on top of the slack, while its result is copied out of it.
DOWNLOAD_BUDGET_SEC = 900.0


class HostedStartError(RuntimeError):
    """The hosted backend cannot start in this environment: one of its start checks failed."""


class DownloadIncomplete(Exception):
    """A listed file whose copy out of the sandbox brought another byte count than the signed manifest lists.

    The download, not the result, is what failed: the attempt ends as an infrastructure failure
    (``result_download_incomplete``) that is retried in a new sandbox. Only a download whose every count matches goes on
    to verification, whose refusals (size, hash, signature, a missing file) stay final.
    """

    def __init__(self, path: str, received: int, listed: int) -> None:
        super().__init__(f"{path}: {received} bytes received, the manifest lists {listed}")
        self.path, self.received, self.listed = path, received, listed


def copy_listed(handle: Sandbox, files_root: str, entry: ManifestFile, target: Path) -> None:
    """Copy one listed file out of the sandbox to ``target``, once; a copy that does not bring the size the manifest
    lists raises :class:`DownloadIncomplete`."""
    received = handle.copy_out(f"{files_root}/{entry.path}", target)
    if received != entry.size:
        raise DownloadIncomplete(entry.path, received, entry.size)


@dataclass(frozen=True)
class Reverified:
    """What an archived bundle says once it verified again: its signed manifest, its rounds and the sheet's points.

    The rounds' directories lie below the directory the bundle was landed in; ``point_yaml`` is the YAML of every point
    of the sheet that was sent, in order, so a round's ``point`` indexes it.
    """

    manifest: ResultManifest
    rounds: tuple[RoundOutcome, ...]
    point_yaml: tuple[str, ...]


@dataclass(frozen=True)
class HostedConfig:
    """Configuration of the hosted backend, with its defaults.

    The backend's journal and the sheets it sent lie below ``session_dir`` in :data:`HOSTED_DIR_NAME`.
    No result is ever accepted without a signature that verified against the key the platform reported for its
    sandbox. ``rule_pack_digest`` is the digest
    of the rule pack the session reads: a result whose runner did not read a pack with that digest is rejected
    (``rule_pack_mismatch``); ``None`` accepts any pack. ``jit_store`` is the compiled-code cache on this host: the
    compiled files a signed result says its test added are published to it after the result is accepted; ``None`` for
    none.
    """

    session_dir: Path
    run_id: str
    spec: SpecContext
    runner_templates: Mapping[int, str]
    archive: DirResultArchive
    runner_start_timeout_sec: float = DEFAULT_RUNNER_START_TIMEOUT_SEC
    timeout_slack_sec: int = DEFAULT_TIMEOUT_SLACK_SEC
    poll_interval_sec: float = 5.0
    pre_ready_silence_sec: float = PRE_READY_SILENCE_SEC
    max_parallel_tests: int = DEFAULT_MAX_PARALLEL_TESTS
    rule_pack_digest: str | None = None
    staging_root: Path | None = None
    jit_store: DirJitStore | None = None

    def __post_init__(self) -> None:
        if self.poll_interval_sec <= 0:
            raise ValueError("poll_interval_sec must be positive")


class _Stops:
    """The stop switch of every test, by its request: closing the backend sets them all.

    A test is told to stop by :meth:`withdraw`. The switch is read where the test waits (for a slot, for its sandbox's
    result) so that a withdrawn test gives its sandbox, and with it its cards, back at once instead of measuring on
    for minutes after nobody wants the result. A test withdrawn before its run begins (its worker thread may still be
    queued) begins with the switch set. A withdrawal that arrives after the run ended is kept: one switch, as a
    request id never runs again after it was withdrawn.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._switches: dict[str, threading.Event] = {}
        self._closed = False

    def begin(self, request_id: str) -> threading.Event:
        """The switch of ``request_id``'s run; already set when the backend closed or the test was withdrawn first."""
        with self._lock:
            switch = self._switches.setdefault(request_id, threading.Event())
            if self._closed:
                switch.set()
            return switch

    def end(self, request_id: str) -> None:
        """The run is over; its switch, and with it a withdrawal that reached it, is dropped."""
        with self._lock:
            self._switches.pop(request_id, None)

    def withdraw(self, request_id: str) -> None:
        with self._lock:
            self._switches.setdefault(request_id, threading.Event()).set()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for switch in self._switches.values():
                switch.set()


@dataclass
class _Attempt:
    """Everything one attempt needs while it runs, and what the application last read of its runner's progress: the
    document with the second it was read, and the newest output the runner had reported by then."""

    call: TestCall
    number: int
    spec: MeasurementSpec
    spec_raw: bytes
    runner: RunnerSandbox
    started_unix: float
    stop: threading.Event
    timeline: HostTimeline
    progress: tuple[float, dict[str, Any]] | None = None
    last_output: float = 0.0


def _outcome(
    call: TestCall,
    rc: int,
    *,
    facts: SandboxFacts | None = None,
    stderr: str = "",
    failure: FailureClassification | None = None,
) -> TestOutcome:
    failure_class = failure.failure_class if failure and failure.disposition is Disposition.FAILED else None
    reason = failure.failure_reason if failure else None
    return TestOutcome(
        returncode=rc,
        stdout="",
        stderr=stderr,
        rounds=(),
        sandbox=facts or SandboxFacts(sandbox_id=f"hosted-{call.task_id}", backend=BACKEND_NAME),
        request_id=call.task_id,
        failure_class=failure_class,
        failure_reason=reason,
    )


def _refusal(call: TestCall, rc: int, reason: str, detail: str = "") -> TestOutcome:
    """An end that is not a measurement: the failure class is empty and the reason names what was wrong."""
    outcome = _outcome(call, rc, stderr=f"{reason}: {detail}" if detail else reason)
    return replace(outcome, failure_reason=reason)


def _infra(call: TestCall, rc: int, reason: str, detail: str = "", facts: SandboxFacts | None = None) -> TestOutcome:
    verdict = classify_test_failure(returncode=0, error_class=reason)
    return _outcome(call, rc, facts=facts, stderr=f"{reason}: {detail}" if detail else reason, failure=verdict)


class HostedMeasurementBackend:
    """Runs each test in a fresh authoritative sandbox and accepts only a verified, signed result."""

    name = BACKEND_NAME

    def __init__(
        self,
        provider: SandboxProvider,
        config: HostedConfig,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._clock = clock
        self._sleep = sleep
        self._pool = SandboxPool(
            provider,
            config.runner_templates,
            run_id=config.run_id,
            limits=PoolLimits(
                max_parallel_tests=config.max_parallel_tests,
                timeout_slack_sec=config.timeout_slack_sec,
                request_timeout_sec=config.runner_start_timeout_sec,
            ),
        )
        self._journal: MeasurementJournal | None = None
        self._stops = _Stops()
        self._jit_tally = PublishTally()

    # -- lifecycle ----------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Check that the runner templates are known before any test; refuse on a miss."""
        if not self._config.runner_templates:
            raise HostedStartError("no runner template list: set the host information or runner_templates")
        self._journal = MeasurementJournal(Path(self._config.session_dir) / HOSTED_DIR_NAME)

    def close(self) -> None:
        """Stop accepting tests and close every authoritative sandbox still running."""
        self._stops.close()
        self._pool.close()
        if self._config.jit_store is not None:
            self._jit_tally.warn_if_never_hit(self._config.jit_store, self._archived_jit_facts)

    def _archived_jit_facts(self) -> list[JitCacheFacts]:
        """The cache block of every result the session's journal accepted, read from its archived manifest: the results
        of every process of the session, not only this one's, whatever store each process served (a manifest does not
        name the store). A result whose manifest cannot be read, or that states no cache block, is left out; a journal
        that cannot be read judges nothing, so the close goes on. Called only after this process published, which a
        started backend did."""
        try:
            records = self.journal.records()
        except (JournalCorrupt, OSError) as exc:
            log.warning(
                "jit cache: the journal cannot be read (%s); the session's archived results are not judged",
                type(exc).__name__,
            )
            return []
        accepted = {(record.request_id, record.extra["manifest_sha256"]) for record in records if _accepts(record)}
        found = []
        for request_id, sha256 in sorted(accepted):
            try:
                raw = (self._config.archive.bundle_path(request_id, sha256) / ARCHIVED_MANIFEST).read_bytes()
                facts = ResultManifest.from_bytes(raw).jit_cache
            except (ArchiveError, OSError, ValueError):
                continue
            if facts is not None:
                found.append(facts)
        return found

    @property
    def journal(self) -> MeasurementJournal:
        if self._journal is None:
            raise HostedStartError("the backend was not started")
        return self._journal

    # -- the entry point ----------------------------------------------------------------------------------------

    def run_test(self, call: TestCall) -> TestOutcome:
        """Run one attempt of a test to the end.

        Returns the outcome; a failed measurement, a refused sheet and a rejected result are all outcomes with their
        own return code (``returncodes``). A timeout raises :class:`subprocess.TimeoutExpired`, as the local flow does.
        A withdrawn test (:meth:`withdraw`) returns the stop code once its sandbox is closed.
        """
        stop = self._stops.begin(call.task_id)
        timeline = HostTimeline(self._clock)
        try:
            outcome = self._attempt(call, stop, timeline)
        except subprocess.TimeoutExpired as exc:
            runner, notes = (exc.phases, exc.notes) if isinstance(exc, MeasurementTimeout) else ((), ())
            raise MeasurementTimeout(str(exc.cmd), exc.timeout, timeline.compose(runner), notes) from exc
        finally:
            self._stops.end(call.task_id)
        return replace(outcome, phases=timeline.compose(outcome.phases))

    def withdraw(self, request_id: str) -> None:
        """Tell the test of ``request_id`` that nobody wants its result any more; it returns at once.

        The test ends at its next poll (or leaves the wait for a slot): its sandbox is closed and its cards go back to
        the pool, so the next test can have them. Without this a withdrawn test measures on to the end, holding its
        card the whole time. Calling it for a test that is not running, or twice, changes nothing.
        """
        self._stops.withdraw(request_id)

    # -- one attempt --------------------------------------------------------------------------------------------

    def _attempt(self, call: TestCall, stop: threading.Event, timeline: HostTimeline) -> TestOutcome:
        journal, config = self.journal, self._config
        previous = journal.latest(call.task_id)
        if previous is not None and previous.state != STATE_FINISHED:
            # Closed first: while its line is the request's newest, the live log is read from the sandbox it names.
            lost = {"verdict": RUNNER_LOST, "reason": "the attempt never reached its end"}
            journal.append(replace(previous, state=STATE_FINISHED, extra={"finished_unix": self._clock(), **lost}))
        number = journal.next_attempt(call.task_id)
        try:
            deadline = self._clock() + call.timeout_sec + config.timeout_slack_sec
            spec = build_spec(call, request_id=call.task_id, ctx=config.spec, deadline_unix=deadline)
            gpus = spec.hardware.gpu_count
            self._pool.template_for(gpus)
        except SpecRefused as exc:
            return _refusal(call, HOSTED_SPEC_REJECTED_RC, exc.reason, exc.detail)
        except NoRunnerTemplate as exc:
            return _refusal(call, HOSTED_SPEC_REJECTED_RC, "no_runner_template", str(exc))
        runner = self._acquire(call, gpus, number, stop)
        if isinstance(runner, TestOutcome):
            return runner
        timeline.mark(ACQUIRED)
        try:
            if stop.is_set():  # told to stop while it waited for the sandbox: nothing is sent to it
                return _stopped(call, "the test was stopped before it started")
            if not runner.public_key_pem:
                return _refusal(
                    call, HOSTED_RESULT_REJECTED_RC, "no_signing_key", "the platform reported no signing key"
                )
            attempt = _Attempt(call, number, spec, spec.to_bytes(), runner, self._clock(), stop, timeline)
            self._submit(attempt)
            return self._finish(attempt)
        except SandboxError as exc:
            return self._lost(call, runner, f"{type(exc).__name__}: {exc}")
        finally:
            self._pool.release(runner)

    def _acquire(self, call: TestCall, gpus: int, number: int, stop: threading.Event) -> RunnerSandbox | TestOutcome:
        try:
            return self._pool.acquire(gpus, call, number, stop)
        except AcquireTimedOut as exc:  # before SandboxUnavailable, its base: no sandbox was made, so the line is safe
            return self._create_failed(call, number, SANDBOX_ACQUIRE_TIMEOUT, str(exc))
        except SandboxUnavailable as exc:
            return _infra(call, HOSTED_RUNNER_UNAVAILABLE_RC, RUNNER_START_TIMEOUT, str(exc))
        except SandboxGone as exc:
            return self._create_failed(call, number, RUNNER_LOST, f"the sandbox ended during creation: {exc}")
        except SandboxCreateFailed as exc:
            return self._create_failed(call, number, SANDBOX_CREATE_FAILED, str(exc))
        except SandboxDenied as exc:
            return _refusal(call, HOSTED_SPEC_REJECTED_RC, "sandbox_denied", str(exc))
        except PoolClosed:
            return _stopped(call, "the pool is closed")

    def _create_failed(self, call: TestCall, number: int, reason: str, message: str) -> TestOutcome:
        """A create that made no usable sandbox: the platform's message goes to the outcome and to the journal, the only
        place it outlives this process. Its line names no sandbox, as none ran."""
        outcome = _infra(call, HOSTED_INFRA_FAILURE_RC, reason, bounded(message))
        self._line(call, number, None, self._ending(outcome, reason))
        return outcome

    def _submit(self, attempt: _Attempt) -> None:
        """Journal the sandbox, then write the blobs, the sheet and last the READY marker (so the runner never reads
        half a sheet)."""
        call, handle = attempt.call, attempt.runner.handle
        sent = {"submitted_unix": attempt.started_unix}
        self.journal.save_spec(call.task_id, attempt.number, attempt.spec_raw)
        self._line(call, attempt.number, attempt.runner, {**sent, "timeout_sec": call.timeout_sec}, STATE_SUBMITTED)
        self._upload_blobs(handle, attempt.spec)
        handle.write_file(SPEC_PATH, attempt.spec_raw)
        handle.write_file(READY_PATH, b"")
        self._line(call, attempt.number, attempt.runner, sent, STATE_SENT)

    def _upload_blobs(self, handle: Sandbox, spec: MeasurementSpec) -> None:
        """Every attachment and overlay file goes to ``/in/blobs/<sha256>`` before the sheet that refers to it."""
        refs = {attachment.blob for attachment in spec.attachments}
        refs.update(entry.blob for root in spec.environment.roots for entry in root.entries if entry.blob)
        for blob in sorted(refs):
            handle.write_file(blob_input_path(blob), self._config.spec.blobs.get(blob.removeprefix("sha256:")))

    # -- waiting ------------------------------------------------------------------------------------------------

    def _finish(self, attempt: _Attempt) -> TestOutcome:
        status = self._wait(attempt)
        attempt.timeline.mark(RUNNER_DONE)
        try:
            if isinstance(status, TestOutcome):
                return self._ended_without_result(attempt, status)
            if status.get("state") == "succeeded":
                return self._accept(attempt)
            return self._runner_failed(attempt, status)
        finally:
            attempt.timeline.mark(LANDED)

    def _wait(self, attempt: _Attempt) -> dict[str, Any] | TestOutcome:
        """Poll until the runner writes ``status.json``; a stop, a timeout, a lost sandbox or a test silent before its server
        is ready (``boot_watch``) ends the wait early."""
        handle = attempt.runner.handle
        silence = PreReadySilence(self._clock(), self._config.pre_ready_silence_sec)
        while True:
            exited = None
            try:
                # Asked before the read: a runner writes status.json before it exits, so one that has exited and left
                # none never will.
                exited = _startup_exit(handle)
                status = _read_status(handle)
                self._report_progress(attempt, silence)
            except (SandboxGone, SandboxUnavailable):
                # The sandbox of a test that was told to stop may be closed under it: that is the stop, read below.
                if not attempt.stop.is_set():
                    return self._lost(attempt.call, attempt.runner, "the sandbox could not be read")
                status = None
            if status is not None:
                return status
            ended = self._ended_early(attempt, exited, silence)
            if ended is not None:
                self._save_logs(attempt)
                return ended
            if self._clock() - attempt.started_unix >= attempt.call.timeout_sec:
                self._time_out(attempt)
            self._sleep(self._config.poll_interval_sec)

    def _ended_early(self, attempt: _Attempt, exited: int | None, silence: PreReadySilence) -> TestOutcome | None:
        """The outcome of a test that ends before its runner wrote a status: its runner exited, it was told to stop, or
        it went silent before its server was ready; ``None`` while none of these holds."""
        call, facts = attempt.call, _facts_of(attempt.runner)
        if exited is not None:
            detail = f"the runner exited with code {exited} without writing status.json"
            return _infra(call, HOSTED_INFRA_FAILURE_RC, RUNNER_EXITED, detail, facts)
        if attempt.stop.is_set():
            return _stopped(call, "the run is stopping")
        silent = silence.silent_for(self._clock())
        if silent is not None:
            detail = f"no output for {silent:.0f}s before the server was ready"
            return _infra(call, HOSTED_INFRA_FAILURE_RC, HUNG_BEFORE_READY, detail, facts)
        return None

    def _time_out(self, attempt: _Attempt) -> NoReturn:
        """End an attempt that ran past its test's timeout: its logs and what its status holds are kept, and the
        timeout is raised, as the local flow raises it."""
        call = attempt.call
        attempt.timeline.mark(RUNNER_DONE)
        self._save_logs(attempt)
        evidence = status_evidence(attempt.runner.handle, STATUS_PATH)
        ended = _refusal(call, HOSTED_INFRA_FAILURE_RC, TEST_TIMEOUT_REASON)
        self._end(attempt, ended, TEST_TIMEOUT_REASON, runner_status=evidence)
        attempt.timeline.mark(LANDED)
        raise subprocess.TimeoutExpired(cmd=f"hosted test {call.task_id}", timeout=call.timeout_sec)

    def _report_progress(self, attempt: _Attempt, silence: PreReadySilence) -> None:
        try:
            progress = _read_json(attempt.runner.handle, PROGRESS_PATH)
        except (ValueError, KeyError):
            return
        now = self._clock()
        silence.observe(progress, now)
        if progress is not None:
            attempt.progress = (now, dict(progress))
        latest = finite_number((progress or {}).get("last_output_unix")) or 0.0
        if latest > attempt.last_output and attempt.call.on_output is not None:
            attempt.call.on_output()
        attempt.last_output = max(latest, attempt.last_output)

    def _lost(self, call: TestCall, runner: RunnerSandbox, detail: str) -> TestOutcome:
        return _infra(call, HOSTED_INFRA_FAILURE_RC, RUNNER_LOST, detail, facts=_facts_of(runner))

    def _ended_without_result(self, attempt: _Attempt, outcome: TestOutcome) -> TestOutcome:
        """A failed test with no status read: what ``status.json`` holds now, or that it is missing or unreadable, goes
        with the outcome and its journal line, since ``/out`` is gone once the sandbox is."""
        if outcome.failure_class is None:  # a stopped test is no failure to explain
            return self._end(attempt, outcome, "ended_without_result")
        evidence = status_evidence(attempt.runner.handle, STATUS_PATH)
        told = "; ".join(f"{key} {value}" for key, value in evidence.items() if value)
        outcome = replace(outcome, stderr=f"{outcome.stderr} ({_where(attempt.runner)}; {told})")
        return self._end(attempt, outcome, "ended_without_result", runner_status=evidence)

    def _runner_failed(self, attempt: _Attempt, status: Mapping[str, Any]) -> TestOutcome:
        call = attempt.call
        error_class = str(status.get("error_class") or "runner_failed")
        verdict = classify_test_failure(returncode=0, error_class=error_class)
        self._save_logs(attempt)
        rc = HOSTED_INFRA_FAILURE_RC if verdict.disposition is Disposition.FAILED else HOSTED_SPEC_REJECTED_RC
        if verdict.disposition is Disposition.PROGRAM_ERROR and error_class != SPEC_REJECTED:
            rc = HOSTED_RESULT_REJECTED_RC
        reported = runner_status(status)
        text = f"{error_class}: {reported['message']}"
        if rc == HOSTED_INFRA_FAILURE_RC:  # where it failed matters for the node; a refused sheet is the sheet's
            text = f"{text} ({_where(attempt.runner)})"
        elif error_class == SPEC_REJECTED:  # a runner of an older version names only the versions it reads
            text = f"{text} (the sheet is {SPEC_SCHEMA})"
        outcome = _outcome(call, rc, facts=_facts_of(attempt.runner), stderr=text, failure=verdict)
        return self._end(attempt, outcome, error_class, runner_status=reported)

    # -- the result -----------------------------------------------------------------------------------------------

    def _accept(self, attempt: _Attempt) -> TestOutcome:
        """Read, verify, archive and land the bundle; any failure on the way is an outcome, never a half-accepted result."""
        call, config = attempt.call, self._config
        root = config.staging_root or Path(tempfile.gettempdir()) / "hyperloom-staging"
        root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f"{call.task_id}-", dir=root))
        step = attempt.timeline.mark
        try:
            verified = self._read_and_verify(attempt, staging)
            step(_VERIFIED)
            # Before anything is kept or shared: a bundle whose rounds are refused publishes nothing.
            rounds = _rounds_of(verified, Path(call.output_dir))
            step(_ROUNDS_READ)
            location = config.archive.put_bundle(call.task_id, verified.manifest_sha256, staging)
            step(_ARCHIVED)
            bundle_mod.materialize(verified, Path(call.output_dir))
            step(_MATERIALIZED)
            self._publish_jit(attempt, verified, staging)
            step(_JIT_PUBLISHED)
        except ResultRejected as exc:
            # The sandbox is still up: keep the runner's logs, so a refused result can be diagnosed (best effort,
            # every failure of the save is caught and logged inside it, so the refusal stays the outcome).
            self._save_logs(attempt)
            outcome = _refusal(call, HOSTED_RESULT_REJECTED_RC, RESULT_REJECTED, str(exc))
            return self._end(attempt, outcome, RESULT_REJECTED, reject=exc.reason.value, detail=bounded(exc.detail))
        except DownloadIncomplete as exc:
            # The platform's file API, not the result: a new attempt downloads it again (logs kept, nothing landed).
            self._save_logs(attempt)
            outcome = _infra(call, HOSTED_INFRA_FAILURE_RC, RESULT_DOWNLOAD_INCOMPLETE, str(exc))
            return self._end(attempt, outcome, RESULT_DOWNLOAD_INCOMPLETE, detail=str(exc))
        except (ArchiveError, MaterializeError, SandboxError, OSError, ValueError) as exc:
            error_class = ARCHIVE_FAILED if isinstance(exc, ArchiveError) else RESULT_READ_FAILED
            outcome = _infra(call, HOSTED_INFRA_FAILURE_RC, error_class, f"{type(exc).__name__}: {exc}")
            return self._end(attempt, outcome, error_class)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return self._decided(attempt, verified, location, rounds)

    def _read_and_verify(self, attempt: _Attempt, staging: Path) -> VerifiedBundle:
        """Copy the bundle out of the sandbox into ``staging`` and verify it there against what this attempt sent.

        The runner's Hyperloom version only salts the fingerprint the sheet must have in the manifest: the version the
        signed manifest names is used, and the content is still bound by the sheet's own bytes (``spec_sha256``).
        """
        call, runner, spec = attempt.call, attempt.runner, attempt.spec
        handle, public_key = runner.handle, str(runner.public_key_pem)
        manifest_raw = handle.read_file(MANIFEST_PATH)
        signature = handle.read_file(SIGNATURE_PATH)
        (staging / "manifest.json").write_bytes(manifest_raw)
        (staging / "manifest.sig").write_bytes(signature)
        listed = self._signed_file_list(manifest_raw, signature, public_key, spec)
        self._keep_alive_for_download(attempt)
        for entry in listed.files:
            target = staging / entry.path
            target.parent.mkdir(parents=True, exist_ok=True)
            copy_listed(handle, FILES_ROOT, entry, target)
        expected = BundleExpectation(
            public_key_pem=public_key,
            request_id=call.task_id,
            spec_fingerprint=fingerprint(spec, hyperloom_version=listed.runner.hyperloom_version),
            spec_sha256=spec_sha256(attempt.spec_raw),
            sandbox_id=runner.sandbox_id,
            rule_pack_digest=self._config.rule_pack_digest,
        )
        return bundle_mod.verify_bundle(staging, expected, max_total_bytes=spec.outputs.max_total_bytes)

    def _keep_alive_for_download(self, attempt: _Attempt) -> None:
        """Give the sandbox the time the download may take before the files are copied out of it.

        A test that ended near its timeout leaves its sandbox only part of the slack. The lifetime is restarted to the
        download's budget (:data:`DOWNLOAD_BUDGET_SEC`) plus the slack, and never
        shortened: no less than what the sandbox could still have left (counted from this attempt's start, which came
        after the sandbox's creation). Best effort: a refused extension is logged and the download goes on in the
        lifetime the sandbox has.
        """
        slack = self._config.timeout_slack_sec
        left = attempt.started_unix + attempt.call.timeout_sec + slack - self._clock()
        try:
            attempt.runner.handle.set_timeout(int(max(DOWNLOAD_BUDGET_SEC + slack, left)))
        except SandboxError as exc:
            log.warning("%s: the sandbox lifetime was not extended for the download (%s)", attempt.call.task_id, exc)

    @staticmethod
    def _signed_file_list(
        manifest_raw: bytes, signature: bytes, public_key: str, spec: MeasurementSpec
    ) -> ResultManifest:
        """The file list of a manifest whose signature already verified; nothing is downloaded on an unsigned one."""
        try:
            valid = verify(manifest_raw, signature.decode("ascii"), public_key)
        except (SigningError, UnicodeDecodeError):
            raise ResultRejected(RejectReason.PUBLIC_KEY_UNUSABLE, "the signature or the key cannot be read") from None
        if not valid:
            raise ResultRejected(RejectReason.BAD_SIGNATURE, "the signature does not match the manifest bytes")
        try:
            manifest = ResultManifest.from_bytes(manifest_raw)
        except ValueError as exc:
            raise ResultRejected(RejectReason.MANIFEST_INVALID, str(exc)) from None
        if manifest.total_size() > spec.outputs.max_total_bytes:
            # The sum is not shown: sizes thousands of digits long can add up to more digits than str() converts.
            limit = spec.outputs.max_total_bytes
            raise ResultRejected(RejectReason.TOO_LARGE, f"the listed files hold more than {limit} bytes")
        return manifest

    def _publish_jit(self, attempt: _Attempt, verified: VerifiedBundle, staging: Path) -> None:
        """Add what the accepted result's test compiled to the shared cache; a result never fails on it."""
        store, facts = self._config.jit_store, verified.result.jit_cache
        if store is None or facts is None:
            return
        published = 0
        try:
            scratch = staging / "jit"
            scratch.mkdir()
            published = publish_contributions(store, attempt.runner.handle, facts, scratch)
        except OSError as exc:
            log.warning("jit cache: nothing was published (%s)", type(exc).__name__)
        self._jit_tally.note(published)
        for kind in facts.kinds:  # the keys this test read or filled are in use: pruning keeps them
            note_used(store, kind.kind, kind.key)

    def _decided(
        self, attempt: _Attempt, verified: VerifiedBundle, location: str, rounds: tuple[RoundOutcome, ...]
    ) -> TestOutcome:
        call, result = attempt.call, verified.result
        out = result.outcome
        failure = _failure_of(out)
        failed = failure.disposition is Disposition.FAILED
        outcome = TestOutcome(
            returncode=out.returncode,
            stdout=out.stdout_tail,
            stderr=out.stderr_tail,
            rounds=rounds,
            sandbox=_facts_of(attempt.runner, result),
            request_id=call.task_id,
            failure_class=failure.failure_class if failed else None,
            failure_reason=failure.failure_reason if failed else None,
            phases=result.timing.phases,
            notes=result.notes,
        )
        self._end(
            attempt,
            outcome,
            "accepted",
            verified=True,
            manifest_sha256=verified.manifest_sha256,
            signing_key_fingerprint=verified.signing_key_fingerprint,
            # What reverify needs later: the key the platform reported for this sandbox, as the verification
            # above used it, and the fingerprint the sheet had to carry. Neither is read from a live runner again.
            public_key_pem=str(attempt.runner.public_key_pem),
            spec_fingerprint=result.spec_fingerprint,
            archive=location,
        )
        if out.timed_out:
            raise MeasurementTimeout(f"hosted test {call.task_id}", call.timeout_sec, outcome.phases, outcome.notes)
        return outcome

    # -- verifying an accepted result again -----------------------------------------------------------------------

    def reverify(self, request_id: str, recorded: RecordedBundle, output_dir: Path) -> Reverified:
        """Verify the archived bundle of an accepted result again, from what was journalled at acceptance.

        The key, the sandbox and the sheet come from the journal and the saved sheet, never from a live runner, so
        this works after the sandbox is gone. The bundle must verify for the same request, sheet and sandbox and be
        the one ``recorded`` names; its files are then landed in ``output_dir`` (a directory the caller owns and
        removes) so the rounds can be read the way acceptance read them.

        Raises :class:`ResultRejected` for any bundle or journal that does not support the result,
        :class:`~hyperloom.measure.archive.ArchiveError` or ``OSError`` when the archive cannot be read.
        """
        journal, manifest_sha256 = self.journal, recorded.manifest_sha256
        accepted = [
            record
            for record in journal.records()
            if record.request_id == request_id
            and _accepts(record)
            and record.extra["manifest_sha256"] == manifest_sha256
        ]
        if not accepted:  # nothing else supports a result
            raise ResultRejected(RejectReason.RECORD_MISMATCH, "the journal holds no acceptance of this bundle")
        record = accepted[-1]
        key, fingerprint = record.extra.get("public_key_pem"), record.extra.get("spec_fingerprint")
        if not isinstance(key, str) or not key:
            raise ResultRejected(RejectReason.PUBLIC_KEY_UNUSABLE, "no signing key was kept at acceptance")
        if not isinstance(fingerprint, str) or not fingerprint or not record.sandbox_id:
            raise ResultRejected(RejectReason.RECORD_MISMATCH, "the acceptance kept no sheet fingerprint or sandbox")
        sheet = journal.load_spec(request_id, record.attempt)
        expected = BundleExpectation(key, request_id, fingerprint, spec_sha256(sheet), record.sandbox_id)
        bundle_dir = self._config.archive.bundle_path(request_id, manifest_sha256)
        verified = bundle_mod.reverify_record(bundle_dir, expected, recorded)
        try:
            bundle_mod.materialize(verified, Path(output_dir))
            spec = MeasurementSpec.from_bytes(sheet)
            rounds = _rounds_of(verified, Path(output_dir))
        except (MaterializeError, ValueError, KeyError) as exc:
            raise ResultRejected(RejectReason.NOT_VERIFIED, f"the archived bundle cannot be read: {exc}") from None
        return Reverified(verified.result, rounds, tuple(point.yaml for point in spec.config))

    # -- journal ------------------------------------------------------------------------------------------------

    def _line(
        self,
        call: TestCall,
        number: int,
        runner: RunnerSandbox | None,
        fields: Mapping[str, Any],
        state: str = STATE_FINISHED,
    ) -> None:
        """One journal line of attempt ``number`` of ``call``; ``runner`` is ``None`` when no sandbox ran."""
        sandbox_id = None if runner is None else runner.sandbox_id
        self.journal.append(Record(call.task_id, number, state, sandbox_id, str(call.output_dir), call.task_id, fields))

    def _ending(self, outcome: TestOutcome, verdict: str) -> dict[str, Any]:
        """What the ``finished`` line of an attempt that ended as ``outcome`` says of it; a failure's line also keeps
        what was said about it (``detail``)."""
        failure_class = getattr(outcome.failure_class, "value", outcome.failure_class)
        said = {"detail": bounded(outcome.stderr)} if failure_class is not None and outcome.stderr else {}
        return {
            "returncode": outcome.returncode,
            "failure_class": failure_class,
            "failure_reason": outcome.failure_reason,
            "finished_unix": self._clock(),
            "verdict": verdict,
            **said,
        }

    def _end(self, attempt: _Attempt, outcome: TestOutcome, verdict: str, **extra: Any) -> TestOutcome:
        """Journal the end of ``attempt`` as ``outcome``, with where it ran and how long each step of a landing took,
        and give ``outcome`` back."""
        landing = attempt.timeline.laps(RUNNER_DONE)
        fields = {**self._ending(outcome, verdict), "node": attempt.runner.node_name, **extra}
        if landing:
            fields["landing_sec"] = landing
        self._line(attempt.call, attempt.number, attempt.runner, fields)
        return outcome

    def _save_logs(self, attempt: _Attempt) -> None:
        """Best effort: keep the last progress read and the runner's logs, so a failed or timed-out test can be
        diagnosed (:mod:`.hosted_logs`)."""
        call, output = attempt.call, Path(attempt.call.output_dir)
        try:
            write_progress(output, attempt.progress, self._clock())
        except OSError:
            log.warning("the last progress of %s could not be saved", call.task_id, exc_info=True)
        try:
            save_runner_files(attempt.runner.handle, FILES_ROOT, output)
        except FileNotFoundError:
            log.debug("the runner wrote no files directory, so there are no logs to save")  # it failed before measuring
        except (SandboxError, OSError):
            log.warning("the runner's logs could not be saved", exc_info=True)


# -- module helpers ------------------------------------------------------------------------------------------------


def _stopped(call: TestCall, detail: str) -> TestOutcome:
    """The end of a test that was told to stop: no failure, and taken up again by the next start."""
    return _refusal(call, RUN_CANCELLED_RETURNCODE, RUN_CANCELLED_CLASS, detail)


def _accepts(record: Record) -> bool:
    """Whether a journal line is the acceptance of a verified result (it names the archived bundle's manifest hash)."""
    return (
        record.state == STATE_FINISHED
        and record.extra.get("verified") is True
        and isinstance(record.extra.get("manifest_sha256"), str)
    )


def _startup_exit(handle: Sandbox) -> int | None:
    """The exit code of the sandbox's startup command, the runner, once it has exited, where the sandbox can tell (the
    local one can); ``None`` while it runs or when the sandbox cannot tell."""
    exit_code = getattr(handle, "startup_exit_code", None)
    return None if exit_code is None else exit_code()


def _read_status(handle: Sandbox) -> dict[str, Any] | None:
    """``status.json`` once the runner finished; a half-written or unreadable one counts as not there yet."""
    try:
        return _read_json(handle, STATUS_PATH)
    except ValueError:
        return None


def _read_json(handle: Sandbox, path: str) -> dict[str, Any] | None:
    try:
        raw = handle.read_file(path)
    except FileNotFoundError:
        return None
    document = json.loads(raw.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path} is not a JSON object")
    return document


def _where(runner: RunnerSandbox) -> str:
    """``sandbox <id> on node <name>``: where a failure happened, for the reason a reader sees first."""
    return f"sandbox {runner.sandbox_id or 'unknown'} on node {runner.node_name or 'unknown'}"


def _facts_of(runner: RunnerSandbox, result: ResultManifest | None = None) -> SandboxFacts:
    """Where an attempt ran: what the platform said of its sandbox and, once a result verified, what its runner signed
    of itself."""
    place = SandboxFacts(runner.sandbox_id, runner.node_name, same_node=runner.same_node, backend=BACKEND_NAME)
    if result is None:
        return place
    facts, occupancy = result.runner, result.runner.card_occupancy
    return replace(
        place,
        node_name=facts.node_name or runner.node_name,
        gpu_model=facts.gpu_model,
        gpu_count=len(facts.gpu_ids),
        power_cap_w=facts.power_cap_w,
        partition_mode=facts.partition_mode,
        image_digest=facts.image_digest,
        gpu_ids=tuple(facts.gpu_ids),
        card_occupancy=occupancy.state if occupancy else "",
        card_occupancy_reason=(occupancy.reason or "") if occupancy else "",
        card_occupancy_method=(occupancy.method or "") if occupancy else "",
        power_settings=facts.power_settings,
    )


def _failure_of(out: Outcome) -> FailureClassification:
    """The class of a verified outcome, as the runner signed it: its error class, else its failure class, else what its
    return code says. The runner classified the test's logs and signs a failure class for every failure, so they are
    not read again here."""
    if out.error_class is not None:
        return classify_test_failure(returncode=out.returncode, error_class=out.error_class)
    if out.failure_class is not None:
        return FailureClassification(Disposition.FAILED, FailureClass(out.failure_class), out.failure_reason)
    return classify_test_failure(returncode=out.returncode, timed_out=out.timed_out)


def _rounds_of(verified: VerifiedBundle, output: Path) -> tuple[RoundOutcome, ...]:
    """The rounds of a landed result: from ``rounds.json`` when the runner listed it, else from the report layout.

    The layout alone only says which reports there are.
    """
    listed = {entry.path for entry in verified.result.files}
    returncode = verified.result.outcome.returncode
    if ROUNDS_FILE in listed:
        document = json.loads(verified.read_file(ROUNDS_FILE).decode("utf-8"))
        rounds = tuple(
            RoundOutcome(
                int(r["point"]),
                RoundPhase(r["phase"]),
                output / r["dir"],
                int(r["returncode"]),
                tuple(AccuracyValue.from_document(v) for v in r.get("accuracy", ())),
                tuple(str(w) for w in r.get("nonfatal_warnings", ())),
            )
            for r in document
        )
        if returncode == 0 and any(r.returncode != 0 for r in rounds):
            # The runner's outcome is its first failed round's code, so a success over a failed round is not its own.
            raise ResultRejected(RejectReason.MANIFEST_INVALID, "a round failed under an outcome that says success")
        return rounds
    reports = sorted(path for path in listed if Path(path).name == REPORT_FILE)
    return tuple(RoundOutcome(0, RoundPhase.MEASURE, output / Path(path).parent, returncode) for path in reports)
