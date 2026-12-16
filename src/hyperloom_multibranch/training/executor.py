# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The executor of a training session's tests (the toolbox's ``Executor``).

An attempt stages the candidate's tree (:mod:`.staging`), runs the bench script for throughput and, when the test runs
its accuracy round, for the loss-parity check, on the session's transport (:mod:`.transport`), and reads each run's
``result.json``:

- a run that wrote a complete result is measured: its tokens/s/GPU becomes the test's measure round, its per-iteration
  loss the test's loss curve;
- a run the transport could not run or lost fails as infrastructure (``runner_lost``), which the toolbox retries and
  holds against no node;
- a run past its timeout fails unclear, which the toolbox reruns once;
- any other run, the script's own failure (an out-of-memory, a crash, a patch that breaks the import), fails the
  candidate.

The outputs of every run are kept under ``<toolbox>/tests/<request id>/<mode>``, the test's ``output_dir``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import logging
import math
import multiprocessing
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import (
    FailureClass,
    KernelCheck,
    LossCurve,
    MeasurementError,
    RoundValue,
    SandboxFacts,
    Purpose,
    TestKind,
    TestResult,
    Validity,
)
from hyperloom.measure.compile import BlobStore
from hyperloom.measure.failures import PROFILER_SNAPSHOT_FAILED, TEST_TIMEOUT_REASON
from hyperloom_multibranch.contracts.gate import ResultUnverified
from hyperloom_multibranch.rulegate.training import GLOBAL_BATCH
from hyperloom_multibranch.toolbox.attempts import RUNNER_LOST, MeasurementRefused, TestJob
from hyperloom_multibranch.training.planner import TrainingJob
from hyperloom_multibranch.toolbox.tools.kernel_shares import KernelTraceError
from hyperloom_multibranch.training.profile import profile_report
from hyperloom_multibranch.training.staging import PatchDoesNotApply, stage_tree
from hyperloom_multibranch.training.transport import TIMEOUT_EXIT, RunOutcome, ScriptRun, Transport

logger = logging.getLogger(__name__)

PERF = "perf"
LOSS = "loss"
PROFILE = "profile"
KERNEL_CHECK = "kernel_check"
MODES = (PERF, LOSS, PROFILE, KERNEL_CHECK)
#: The bench script's modes a campaign's host runs beside a candidate's: the memory projection at the target, the
#: projections of a layout search, the cluster's canary, and a window's preflight (node smoke, inter-node bandwidth).
MEMORY = "memory"
PROJECTION = "projection"
CANARY = "canary"
SMOKE = "smoke"
NETCHECK = "netcheck"
RESULT_FILE = "result.json"
#: Where a profile run's bench script leaves rank 0's trace, below the run's outputs: the torch profiler's chrome trace
#: or the JAX profiler's XPlane, whichever the framework writes.
TRACE_FILES = ("trace/rank-0.json.gz", "trace/rank-0.xplane.pb")
#: The report of where the profiled iteration's GPU time went, beside the trace: the test's profile location.
PROFILE_REPORT = "profile.md"
#: Where TraceLens' perf report tables of the trace are written, beside it.
TRACELENS_DIR = "tracelens"
MANIFEST_FILE = "manifest.json"
LOG_FILES = ("train.log", "output.log")
#: The failure reason of a candidate whose script failed, before what its log says.
TRAINING_FAILED = "training_failed"
#: The failure reason of a candidate whose patch stack does not apply to the checkout.
PATCH_FAILED = "patch_does_not_apply"
#: What a log line of a run that ran out of device memory says.
_OOM_MARKERS = ("out of memory", "OutOfMemoryError", "HIP error: out of memory", "RESOURCE_EXHAUSTED: Out of memory")
#: The failure reason of a run the node could not start: a port an earlier run's process still binds.
NODE_BUSY = "node_busy"
#: The failure reason of a run a node's hardware failed (a GPU exception, an uncorrectable memory error, a reset).
NODE_FAULT = "node_fault"
#: The failure reason of a run whose collectives failed between ranks: the network's or the change's, unclear.
COMM_FAILED = "comm_failed"


@dataclass(frozen=True)
class _Kind:
    """A kind of failed run: its reason, whose failure it is, and what a line of its logs says."""

    reason: str
    failure: FailureClass
    markers: tuple[str, ...]


#: The kinds a failed run's logs are read for, the first found winning: what the nodes did before what the change did,
#: so that a node's fault is never booked as the change's.
_KINDS = (
    _Kind(NODE_BUSY, FailureClass.INFRA, ("EADDRINUSE", "address already in use")),
    _Kind(
        NODE_FAULT,
        FailureClass.INFRA,
        ("HSA_STATUS_ERROR_HW_EXCEPTION", "uncorrectable ECC", "uncorrectable error", "GPU reset", "amdgpu: GPU hang"),
    ),
    _Kind(TRAINING_FAILED, FailureClass.CANDIDATE, _OOM_MARKERS),
    _Kind(COMM_FAILED, FailureClass.UNCLEAR, ("NCCL error", "RCCL error", "ncclRemoteError", "ncclSystemError")),
)
#: The metrics a throughput run's result carries into the test's measure round, by the key it writes them under.
_ROUND_METRICS = {
    "output_throughput": GRADED_OUTPUT,
    "step_ms_median": "step_ms_median",
    "tflops_median": "tflops_per_gpu",
    "peak_mem_gb": "peak_mem_gb",
    "tps_stdev": "output_throughput_stdev",
    "global_batch": GLOBAL_BATCH,
    "train_iters": "train_iters",
}


@dataclass(frozen=True)
class TrainingTimeouts:
    """How long a throughput run, a loss-parity run and a kernel check may each take, startup and the script's own
    parsing included."""

    perf_sec: int = 45 * 60
    loss_sec: int = 45 * 60
    kernel_check_sec: int = 30 * 60

    def of(self, mode: str) -> int:
        return {PERF: self.perf_sec, KERNEL_CHECK: self.kernel_check_sec}.get(mode, self.loss_sec)


@dataclass(frozen=True)
class TrainingSetup:
    """What every test of the session runs on: the framework checkout, the bench script in it, the GPU type and card
    count each test holds, where the staged tree and each test's outputs are kept (``toolbox_dir``) and the run
    timeouts."""

    checkout: Path
    bench_script: str
    gpu_type: str
    gpus: int
    toolbox_dir: Path
    timeouts: TrainingTimeouts = field(default_factory=TrainingTimeouts)

    @property
    def staging(self) -> Path:
        return self.toolbox_dir / "staging"

    def output_dir(self, request_id: str) -> Path:
        return self.toolbox_dir / "tests" / request_id


class RunFailed(Exception):
    def __init__(self, validity: Validity, failure: FailureClass, reason: str) -> None:
        super().__init__(reason)
        self.validity, self.failure, self.reason = validity, failure, reason


#: The last line of a Python traceback: the exception raised, with its message if it has one.
_RAISED = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception))(?::\s*(\S.*))?\s*$")


def _log_lines(dirs: Sequence[Path]) -> list[str]:
    lines: list[str] = []
    for directory in dirs:
        for name in LOG_FILES:
            path = directory / name
            if path.is_file():
                lines += path.read_text(errors="replace").splitlines()[-400:]
    return lines


def classify(dirs: Sequence[Path]) -> tuple[_Kind | None, str]:
    """What a failed run's logs (every node's) say went wrong: the first :data:`_KINDS` kind a line shows, with that
    line (an out-of-memory as just that), else no kind and the last error or non-empty line."""

    lines = _log_lines(dirs)
    for kind in _KINDS:
        found = [line.strip() for line in lines if any(marker in line for marker in kind.markers)]
        if found:
            return kind, "out of memory" if kind.markers is _OOM_MARKERS else found[-1][-300:]
    raised = _first_raised(lines)
    if raised:
        return None, raised[-300:]
    errors = [line.strip() for line in lines if "Error" in line or "error:" in line]
    tail = errors[-1] if errors else next((line.strip() for line in reversed(lines) if line.strip()), "no output")
    return None, tail[-300:]


def _first_raised(lines: Sequence[str]) -> str:
    """The first exception a traceback in ``lines`` ends with, the cause the wrappers that re-raise it (torchrun's
    ``ChildFailedError``, the trainer's ``RuntimeError``) hide; a bare one (an ``assert``) with the statement that
    raised it. Empty when no traceback ended."""

    for n, line in enumerate(lines):
        found = _RAISED.match(line)
        if not found or not any(
            "Traceback (most recent call last)" in earlier for earlier in lines[max(0, n - 200) : n]
        ):
            continue
        if found[2]:
            return line.strip()
        source = next((text.strip() for text in reversed(lines[max(0, n - 3) : n]) if text.strip(" ^~\t")), "")
        return f"{found[1]}: {source}" if source else found[1]
    return ""


def result_of(outcome: RunOutcome, mode: str) -> Mapping[str, Any]:
    """The complete result a run wrote; raises :class:`RunFailed` for a run that wrote none, saying whose failure it
    is (:func:`classify`)."""

    if outcome.lost:
        raise RunFailed(Validity.MEASUREMENT_FAILED, FailureClass.INFRA, f"{RUNNER_LOST}: {outcome.lost}")
    if outcome.exit_code == TIMEOUT_EXIT:
        raise RunFailed(Validity.MEASUREMENT_FAILED, FailureClass.UNCLEAR, f"{TEST_TIMEOUT_REASON}: the {mode} run")
    path = None if outcome.out_dir is None else outcome.out_dir / RESULT_FILE
    result: Mapping[str, Any] = {}
    if path is not None and path.is_file():
        try:
            result = json.loads(path.read_text())
        except ValueError:
            result = {}
    if outcome.exit_code != 0 or not result.get("completed"):
        dirs = [outcome.out_dir] if outcome.out_dir is not None else []
        kind, line = classify([*dirs, *outcome.node_dirs])
        if kind is None or kind.failure is FailureClass.CANDIDATE:
            raise RunFailed(Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, f"{TRAINING_FAILED}: {mode} run: {line}")
        raise RunFailed(Validity.MEASUREMENT_FAILED, kind.failure, f"{kind.reason}: {mode} run: {line}")
    stages = stage_reserved_gb(outcome.node_dirs)
    if stages:
        peak = max(result.get("peak_mem_gb") or 0.0, *stages.values())
        result = {**result, "stage_reserved_gb": stages, "peak_mem_gb": round(peak, 2)}
    return result


#: Megatron's memory report, which the first rank of every pipeline stage but the last prints after its first
#: iterations.
_STAGE_MEMORY = re.compile(r"\[Rank (\d+)\] \(after \d+ iterations\) memory \(MB\).*max reserved: ([\d.]+)")


def stage_reserved_gb(dirs: Sequence[Path]) -> dict[str, float]:
    """The most memory each reporting rank's allocator reserved, by rank, from every node's log: a multi-node run's
    result is its last node's, whose peak is the last stage's alone, and a pipeline's fullest stage is seldom the
    last (Inkling Large's recipe at 16 nodes: 249 GB on stage 14, 237 on stage 15)."""

    peaks: dict[str, float] = {}
    logs = [directory / "train.log" for directory in dirs if (directory / "train.log").is_file()]
    for found in (_STAGE_MEMORY.search(line) for log in logs for line in log.read_text(errors="replace").splitlines()):
        if found:
            peaks[found[1]] = max(peaks.get(found[1], 0.0), round(float(found[2]) / 1024, 2))
    return dict(sorted(peaks.items(), key=lambda item: int(item[0])))


def measure_round(result: Mapping[str, Any]) -> RoundValue:
    """The measure round of a throughput run's ``result``: its tokens/s/GPU and the metrics beside it."""

    metrics = {
        key: float(result[name])
        for name, key in _ROUND_METRICS.items()
        if isinstance(result.get(name), (int, float)) and math.isfinite(result[name])
    }
    if not metrics.get(GRADED_OUTPUT, 0.0) > 0:
        raise RunFailed(Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, f"{TRAINING_FAILED}: no throughput")
    return RoundValue("measure", None, metrics, 0, 0)


def _finite(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def loss_curve(result: Mapping[str, Any]) -> LossCurve:
    """The loss curve of a loss-parity run's ``result``: every iteration it logged, a missing or non-finite value as
    ``None``, and its gradient norms; a run that wrote none fails as the candidate's (its gradient probe did not run)."""

    per_iter = result.get("per_iter") or {}
    gradients = result.get("grad_norms")
    if not isinstance(gradients, Mapping) or not gradients:
        raise RunFailed(
            Validity.CANDIDATE_FAILED,
            FailureClass.CANDIDATE,
            f"{TRAINING_FAILED}: the loss run wrote no gradient norms",
        )
    try:
        return LossCurve(
            tuple(int(it) for it in per_iter.get("iteration", ())),
            tuple(_finite(value) for value in per_iter.get("loss", ())),
            tuple(_finite(value) for value in per_iter.get("grad_norm", ())),
            skipped_iterations=int(result.get("skipped_total", 0)),
            nan_iterations=int(result.get("nan_total", 0)),
            gradients=tuple(sorted((str(key), float(norm)) for key, norm in gradients.items())),
            scalar_groups=tuple(sorted(str(key) for key in result.get("grad_scalars") or ())),
        )
    except (MeasurementError, TypeError, ValueError) as error:
        raise RunFailed(
            Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, f"{TRAINING_FAILED}: unreadable loss curve: {error}"
        ) from error


def kernel_check(result: Mapping[str, Any]) -> KernelCheck:
    """The outcomes of a kernel check's ``result``; an unreadable one fails as the candidate's."""

    try:
        return KernelCheck.from_document(result.get("kernel_check"))
    except (MeasurementError, TypeError) as error:
        raise RunFailed(
            Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, f"{TRAINING_FAILED}: unreadable kernel check: {error}"
        ) from error


async def _in_child(work: Callable[..., Any], *args: Any) -> Any:
    """``work(*args)`` in a process of its own, whose memory is the system's again once it returns: TraceLens takes
    several GB to read one training step's trace, which a session that profiles more than once must not keep."""

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return await asyncio.get_running_loop().run_in_executor(pool, work, *args)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(kept: Path) -> str:
    """Write the manifest of the outputs a test kept in ``kept`` (every file but the manifest, by its path and
    sha256); returns the manifest's own sha256, which the result names."""

    files = sorted(path for path in kept.rglob("*") if path.is_file() and path.name != MANIFEST_FILE)
    listing = {path.relative_to(kept).as_posix(): _sha256(path) for path in files}
    data = json.dumps({"files": listing}, indent=1, sort_keys=True).encode()
    (kept / MANIFEST_FILE).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def check_manifest(kept: Path, expected: str) -> None:
    """Raise ``ValueError`` unless ``kept``'s manifest is the one whose sha256 is ``expected`` and every file it lists
    is unchanged."""

    data = (kept / MANIFEST_FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("its manifest is not the one the result names")
    for name, sha in json.loads(data)["files"].items():
        if _sha256(kept / name) != sha:
            raise ValueError(f"{name} changed since the test wrote it")


class TrainingExecutor:
    """Runs one attempt of a training test on ``transport``; see the module docstring."""

    def __init__(self, setup: TrainingSetup, transport: Transport, blobs: BlobStore) -> None:
        self._setup = setup
        self._transport = transport
        self._blobs = blobs
        self._stage_lock = asyncio.Lock()

    async def start(self) -> None:
        """Make the transport ready, and warm a cold node's container: its first runs compile and tune the kernels, so
        their iterations take minutes and would measure the compile, not the candidate."""

        if await asyncio.to_thread(self._transport.start):
            await self.warm_up()

    async def warm_up(self) -> None:
        """One throughput run and one loss-parity run of the checkout as it is, their results discarded: each mode
        compiles kernels of its own (the loss run's real routing gives the experts shapes the throughput run's forced
        balancing never does)."""

        async with self._stage_lock:
            await asyncio.to_thread(stage_tree, self._setup.checkout, self._setup.staging, (), self._blobs)
            for mode, timeout in ((PERF, self._setup.timeouts.perf_sec), (LOSS, self._setup.timeouts.loss_sec)):
                run = ScriptRun(mode, (), {"HL_ITERS": "10"}, timeout, f"warmup-{mode}")
                outcome = await asyncio.to_thread(
                    self._transport.run, self._setup.staging, self._setup.bench_script, run
                )
                logger.info("the training node's %s warmup run ended with exit code %s", mode, outcome.exit_code)

    async def close(self) -> None:
        await asyncio.to_thread(self._transport.close)

    async def run(self, job: TestJob) -> TestResult:
        request = job.request
        environment = job.environment
        if not isinstance(environment, TrainingJob):
            raise MeasurementRefused(f"{request.request_id} was not planned as a training test")
        started = time.time()
        shutil.rmtree(self._setup.output_dir(request.request_id), ignore_errors=True)
        if request.kind is TestKind.PROFILE:
            modes: tuple[str, ...] = (PROFILE,)
        else:
            modes = (PERF, LOSS) if request.accuracy else (PERF,)
            if request.purpose is Purpose.CONFIRM and environment.kernel_tests:
                modes = (KERNEL_CHECK, *modes)
        node = self._transport.node
        rounds: tuple[RoundValue, ...] = ()
        curve, profile, checked = None, "", None
        try:
            async with self._stage_lock:
                await self._stage(environment)
                for mode in modes:
                    outcome = await self._run(request.request_id, environment, mode)
                    node = outcome.node or node
                    written = result_of(outcome, mode)
                    if mode == PERF:
                        rounds = (measure_round(written),)
                    elif mode == LOSS:
                        curve = loss_curve(written)
                    elif mode == KERNEL_CHECK:
                        checked = kernel_check(written)
            if request.kind is TestKind.PROFILE:
                profile = await self._summarize(request.request_id)
        except RunFailed as failed:
            return self._result(request.request_id, failed.validity, started, node, failure=failed)
        return self._result(
            request.request_id,
            Validity.SUCCEEDED,
            started,
            node,
            rounds=rounds,
            curve=curve,
            profile=profile,
            checked=checked,
        )

    async def _summarize(self, request_id: str) -> str:
        """Write the report of where the profiled iteration's GPU time went beside its trace; returns its path relative
        to the session directory, the test's profile location."""

        kept = self._setup.output_dir(request_id) / PROFILE
        trace = next((kept / name for name in TRACE_FILES if (kept / name).is_file()), kept / TRACE_FILES[0])
        try:
            report = await _in_child(profile_report, trace, kept / TRACELENS_DIR, self._setup.gpu_type)
        except (OSError, ValueError, KernelTraceError, BrokenProcessPool) as error:
            raise RunFailed(
                Validity.MEASUREMENT_FAILED, FailureClass.INFRA, f"{PROFILER_SNAPSHOT_FAILED}: {error}"
            ) from error
        (kept / PROFILE_REPORT).write_text(report.render())
        (kept / "profile.json").write_text(json.dumps(report.to_document(), indent=1))
        return str((kept / PROFILE_REPORT).relative_to(self._setup.toolbox_dir.parent))

    async def _stage(self, job: TrainingJob) -> None:
        try:
            await asyncio.to_thread(stage_tree, self._setup.checkout, self._setup.staging, job.patches, self._blobs)
        except PatchDoesNotApply as error:
            raise RunFailed(Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, f"{PATCH_FAILED}: {error}") from error

    async def _run(self, request_id: str, job: TrainingJob, mode: str) -> RunOutcome:
        args = job.kernel_tests if mode == KERNEL_CHECK else job.args
        run = ScriptRun(mode, args, job.envs, self._setup.timeouts.of(mode), f"{request_id}-{mode}")
        outcome = await asyncio.to_thread(self._transport.run, self._setup.staging, self._setup.bench_script, run)
        kept = self._setup.output_dir(request_id) / mode
        if outcome.out_dir is not None and outcome.out_dir.is_dir():
            shutil.rmtree(kept, ignore_errors=True)
            shutil.copytree(outcome.out_dir, kept, ignore=shutil.ignore_patterns("primus"))
        return RunOutcome(
            outcome.exit_code, kept if kept.is_dir() else None, outcome.node, outcome.run_id, outcome.lost
        )

    def _result(
        self,
        request_id: str,
        validity: Validity,
        started: float,
        node: str | None,
        *,
        failure: RunFailed | None = None,
        rounds: tuple[RoundValue, ...] = (),
        curve: LossCurve | None = None,
        profile: str = "",
        checked: KernelCheck | None = None,
    ) -> TestResult:
        finished = time.time()
        kept = self._setup.output_dir(request_id)
        manifest = write_manifest(kept) if kept.is_dir() else None
        sandbox = SandboxFacts(
            sandbox_id=f"{self._transport.name}:{request_id}",
            node_name=node,
            gpu_model=self._setup.gpu_type,
            gpu_count=self._setup.gpus,
            backend=self._transport.name,
        )
        return TestResult(
            request_id,
            validity,
            failure_class=None if failure is None else failure.failure,
            failure_reason=None if failure is None else failure.reason,
            rounds=rounds,
            sandbox=sandbox,
            manifest_sha256=manifest,
            output_dir=str(kept.relative_to(self._setup.toolbox_dir.parent)),
            started_at=started,
            finished_at=finished,
            gpu_seconds=(finished - started) * self._setup.gpus,
            profile_location=profile,
            loss_curve=curve,
            kernel_check=checked,
        )

    async def reverify(self, result: TestResult) -> None:
        """Check a recorded result against the outputs its runs left: its manifest is the one it names, every file the
        manifest lists is unchanged, and the throughput, loss and kernel check it records are the ones its
        ``result.json`` files hold."""

        kept = self._setup.output_dir(result.request_id)
        try:
            check_manifest(kept, result.manifest_sha256 or "")
        except (OSError, ValueError) as error:
            raise ResultUnverified(result.request_id, str(error)) from error
        if result.validity is not Validity.SUCCEEDED or result.profile_location:
            return
        try:
            measured = measure_round(json.loads((kept / PERF / RESULT_FILE).read_text()))
            curve = checked = None
            if result.loss_curve is not None:
                curve = loss_curve(json.loads((kept / LOSS / RESULT_FILE).read_text()))
            if result.kernel_check is not None:
                checked = kernel_check(json.loads((kept / KERNEL_CHECK / RESULT_FILE).read_text()))
        except (OSError, ValueError, RunFailed) as error:
            raise ResultUnverified(result.request_id, f"its runs' outputs cannot be read: {error}") from error
        if result.rounds != (measured,):
            raise ResultUnverified(result.request_id, "its throughput is not its run's")
        if curve != result.loss_curve:
            raise ResultUnverified(result.request_id, "its loss curve is not its run's")
        if checked != result.kernel_check:
            raise ResultUnverified(result.request_id, "its kernel check is not its run's")

    def withdraw(self, request_id: str) -> None:
        for mode in MODES:
            self._transport.kill(f"{request_id}-{mode}")


__all__ = [
    "LOSS",
    "PATCH_FAILED",
    "PERF",
    "PROFILE",
    "TRAINING_FAILED",
    "TrainingExecutor",
    "TrainingSetup",
    "TrainingTimeouts",
    "loss_curve",
    "measure_round",
]
