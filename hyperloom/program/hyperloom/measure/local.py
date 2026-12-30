# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The local measurement backend: one complete test on this machine, through the existing ``run_grid``.

A test is a sequence of rounds, each one ``run_grid`` call with a role (``round_marks.ROLE_*``) that names it and
decides what it is run with (:func:`_round`):

* a single-point test runs on one server the lifecycle holds up, in one order whatever the test: the warmup bench (none
  for a point measured once, an AgentX replay), the measured bench, then, for a graded test (accuracy asked for), the
  evaluation in a round of its own that runs no bench, which the accuracy is read from. No bench evaluates, in a sweep
  arm either;
* a single-point test whose server the lifecycle cannot hold (a torch profile, a framework it cannot hold) is one
  round: the measured bench, the evaluation after it when the point asks for one, teardown. A HAL profile (Loom) is
  held like any other point: its server prints the statistics itself;
* one arm of a concurrency sweep boots the inference server once and benches the levels from high to low on it, the
  way ``conc_sweep`` does; a graded arm then evaluates once on that server. An arm whose levels must not share a
  server (``BenchmarkPoint.sweeps_on_cold_servers``), or whose server the lifecycle cannot hold, boots one per level;
* a repro test boots the server, runs the case of its attachments against it and measures nothing;
* accuracy is the ``RUN_EVAL`` switch in the point's own YAML, which must say what the caller asked for.

This file only calls the round library (``hyperloom.rounds``); it changes nothing there. What the rounds amount to (the
test's rounds, return code and verdict) is read off them in ``measure.local_outcome``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import yaml
from inference_suite.argv import canonical_flag_name, flag_occurrences
from inference_suite.contracts import FailedStep
from inference_suite.frameworks import ModelFileError, framework_facts, framework_named

from hyperloom.common.benchmark_config import (
    DATASET_PATH_ENV,
    BenchmarkPoint,
    BenchmarkPointError,
    read_benchmark_point,
)
from hyperloom.common.deadline import CancelScope, current_cancel_scope, use_cancel_scope
from hyperloom.common.env_safety import filter_untrusted_env_mapping, is_allowed_variant_env_key
from hyperloom.common.outside_facts import ENV_CONC, ENV_EVAL_ONLY, ENV_NUM_PROMPTS, ENV_RUN_EVAL, ENV_TP
from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR
from hyperloom.frameworks.framework_registry import (
    SESSION_FRAMEWORK_ENV,
    extra_args_env,
    hal_statistics_flag,
    torch_profiled,
)
from hyperloom.launch.frozen_base import freeze_base
from hyperloom.launch.server_pins import write_server_pins
from hyperloom.measure import second_tracer
from hyperloom.measure.boot_watch import BootGuard, boot_limit_sec
from hyperloom.measure.failures import PROFILE_TRACE_CUT
from hyperloom.measure.framework.copies import PrivateFramework, private_framework
from hyperloom.measure.framework.loom_profile import collect_hal_statistics
from hyperloom.measure.framework.rocprofv3_profile import TraceCutError, collect_kernel_dispatches
from hyperloom.measure.framework.rows import RowsOnlyRefused
from hyperloom.measure.local_outcome import Ran, Run, is_failure, outcome, settled, stamped_phases, test_failed
from hyperloom.measure.phases import (
    JIT_CACHE,
    KERNEL_TABLES,
    OTHER,
    REPRO_CASE,
    ROUND_COLLECT,
    TEARDOWN,
    PhaseRecorder,
)
from hyperloom.measure.profile_traces import PROFILE_DIR, collect_traces, round_has_traces
from hyperloom.measure.repro import ReproError, find_case, run_case
from hyperloom.measure.round_marks import ROLE_BOOT, ROLE_EVAL, ROLE_MEASURE, ROLE_WARMUP, RoundShape
from hyperloom.measure.round_marks import read_runs, round_boundaries
from hyperloom.measure.second_tracer import SecondTracer
from hyperloom.measure.socket import MeasurementTimeout, SessionFacts, TestCall, TestOutcome
from hyperloom.rounds.grid.grid_base import GridVariant, grid_run_dirs
from hyperloom.rounds.grid.grid_runner import GridLaunch, GridRecipe, run_grid, teardown_variant_server
from hyperloom.rounds.serving.server_lifecycle import resolve_lifecycle_params
from hyperloom.rounds.subprocess_kill import BENCHMARK_SILENCE_TIMEOUT_ENV, BENCHMARK_TIMEOUT_ENV, BOOT_BUDGET_ENV
from hyperloom.rounds.workload.workload_envs import LaunchLayer
from hyperloom_common.env import is_truthy

__all__ = ["LocalMeasurementBackend", "SUPPORTED_KINDS", "TestCallRefused"]

#: ``VariantResult.error_class`` of a round the per-round cap reaped.
_TIMEOUT_CLASSES = frozenset({FailedStep.ROUND_TIMEOUT.value})
_OUTPUT_POLL_SEC = 5.0
_PROFILE = "profile"
_REPRO = "repro"
_GRID = "grid"
_SWEEP = "conc_sweep"
#: How long a repro case may run, and the share of what is left of the test's time it may take: a case that hangs must
#: end as its own failure, with time left to sign the result, not as a timeout of the whole test.
_CASE_TIMEOUT_SEC = 600.0
_CASE_TIME_SHARE = 0.8
_TEST = "test"
_ACCURACY = "accuracy"
#: The kinds of ``TestCall`` this backend runs; a toolbox refuses any other at acceptance.
SUPPORTED_KINDS = (_TEST, _ACCURACY, _PROFILE, _REPRO)
#: The kinds of test whose compiled code another test may be given: a profile or a repro ran under other settings.
_CONTRIBUTING = frozenset({_TEST, _ACCURACY})

#: The round library reads the process environment, so two tests in one process would see each other's settings.
_PROCESS_LOCK = threading.Lock()

#: What a boot round pins in its round's environment, on top of the point. A boot round only brings a server up for the
#: rounds that measure, and pins it small in case it runs a load: no evaluation (``RUN_EVAL``: 1319 questions on a
#: GSM8K point) and one request, not the point's ``NUM_PROMPTS``. Both are client-only knobs, so the rounds that measure
#: reuse the server the boot round started. ``NUM_WARMUPS`` stays the point's. An AgentX point has no evaluation round
#: and no prompt count; its boot round pins nothing.
_BOOT_CLIENT_ENVS = {ENV_RUN_EVAL: "false", ENV_NUM_PROMPTS: "1"}
#: A graded test's benches never evaluate: ``RUN_EVAL`` is client-only, so each later round reuses the first's server.
_BENCH_ENVS = {ENV_RUN_EVAL: "false"}
#: The evaluation round runs no bench: InferenceX's ``run_benchmark_serving`` returns before it on ``EVAL_ONLY``, a
#: client-only knob (an ``EVAL_*`` name).
_EVAL_ENVS = {ENV_RUN_EVAL: "true", ENV_EVAL_ONLY: "true"}


class TestCallRefused(ValueError):
    """The call asks for something the local backend does not run, or contradicts itself."""

    __test__ = False


class LocalMeasurementBackend:
    """Runs a test on the machine this process is on; the runner executes this same code."""

    def run_test(self, call: TestCall) -> TestOutcome:
        """Run ``call`` to the end and return its outcome; the inference server is reclaimed when this returns."""
        _validate(call)
        phases = PhaseRecorder() if call.phases is None else call.phases
        notes: list[str] = []
        tracer = None
        try:
            with _PROCESS_LOCK:
                call = _seeded(call, phases)
                phases.begin(KERNEL_TABLES)
                tracer = _tracer(call, notes)
                run = _measure(call, phases, tracer, notes)
                failed = _traced_attempt_failed(run)
                if failed and tracer is not None:
                    notes.append(f"{tracer.name}: attempt failed ({failed}), profiled again without it")
                    _set_aside(run)
                    run = _measure(call, phases, None, notes)
            _raise_on_timeout(run)
            if call.kind == _PROFILE:
                _gather_traces(run, _point(call.points[0]))
            if run.traced is not None:
                notes.extend(run.traced.report(Path(call.output_dir), _ranks(run.points[0])))
        finally:
            if tracer is not None:
                tracer.close()
        return _staged(dataclasses.replace(outcome(run), notes=tuple(notes)), call, phases)


def _seeded(call: TestCall, phases: PhaseRecorder) -> TestCall:
    """The call with the shared compiled-code cache seeded for it: the test's own cache directories are filled from the
    verified snapshots and the server is pointed at them."""
    if call.jit is None:
        return call
    phases.begin(JIT_CACHE)
    call.jit.seed()
    return dataclasses.replace(call, env_overrides={**call.env_overrides, **call.jit.environment()})


def _staged(outcome: TestOutcome, call: TestCall, phases: PhaseRecorder) -> TestOutcome:
    """Stage what the compilers added when the test succeeded and its kind may contribute; the outcome is unchanged."""
    if (
        call.jit is not None
        and outcome.returncode == 0
        and outcome.failure_class is None
        and call.kind in _CONTRIBUTING
    ):
        phases.begin(JIT_CACHE)
        call.jit.collect()
    return outcome


def _measure(call: TestCall, phases: PhaseRecorder, tracer: SecondTracer | None, notes: list[str]) -> Run:
    """Lay out the test's environment, run its rounds and give what they produced; ``tracer`` traces the server of a
    profile, when it can be given the points (a note says why not)."""
    with _framework_tables(call) as private, _test_environment(private.call) as unset_envs:
        call, tracer = _traced(private.call, tracer, notes)
        unset = [name for name in unset_envs if name not in private.redirected]
        run = Run(call, tuple(_point(point) for point in call.points), unset, phases, tracer)
        with _watch_output(call), _guard_boot(run):
            asyncio.run(_runner_of(call)(run))
    return run


@contextlib.contextmanager
def _framework_tables(call: TestCall) -> Iterator[PrivateFramework]:
    """``private_framework``, with a table it cannot lay out refused the way the backend refuses any call it cannot run."""
    try:
        with private_framework(call) as private:
            yield private
    except RowsOnlyRefused as exc:
        raise TestCallRefused(str(exc)) from exc


# --- validation ---------------------------------------------------------------------------------------------------


def _point(point: Path) -> BenchmarkPoint:
    try:
        return read_benchmark_point(Path(point))
    except BenchmarkPointError as exc:
        raise TestCallRefused(str(exc)) from exc


def _validate(call: TestCall) -> None:
    if call.kind not in SUPPORTED_KINDS:
        raise TestCallRefused(f"the local backend runs kinds {SUPPORTED_KINDS}, not {call.kind!r}")
    if not call.points:
        raise TestCallRefused("a test needs at least one measurement point")
    if call.prep == _GRID and len(call.points) != 1:
        raise TestCallRefused(f"a single-point test has exactly one point, got {len(call.points)}")
    if call.kind == _ACCURACY and not call.accuracy:
        raise TestCallRefused("an accuracy test must ask for accuracy")
    if call.kind == _PROFILE:
        _validate_profile(call)
    if call.kind == _REPRO:
        _validate_repro(call)
    _, dropped = filter_untrusted_env_mapping(call.env_overrides, allow_predicate=is_allowed_variant_env_key)
    if dropped:
        raise TestCallRefused(f"env_overrides may not set {sorted(dropped)}")
    for point in call.points:
        _check_run_eval(point, call.accuracy)
    if call.prep == _SWEEP:
        _check_sweep_levels(call.points)


def _validate_profile(call: TestCall) -> None:
    """A profile test is one profiled round of one point: no accuracy, no sweep, and the point must turn the profiler on.

    A point that does not would run a plain round and leave no trace, which the result would then be refused for. An
    AgentX point turns it on in its YAML alone; the InferenceX client also needs ``PROFILE=1``. Two servers run under
    no torch profiler. One that prints HAL statistics (Loom) turns that flag on in its launch arguments, and must set
    neither the torch profiler nor ``PROFILE=1``. One wrapped in rocprofv3 (llama.cpp) turns that on in its YAML.
    """
    if call.prep != _GRID:
        raise TestCallRefused("a profile test profiles one point; it is not a sweep")
    if call.accuracy:
        raise TestCallRefused("a profile test does not run accuracy")
    point = _point(call.points[0])
    client_profiling = str(point.envs.get("PROFILE", "")).strip() == "1"
    if flag := hal_statistics_flag(point.framework):
        args = str(point.envs.get(extra_args_env(point.framework), ""))
        enabled = dict(flag_occurrences(args)).get(canonical_flag_name(flag))
        if point.torch_profiler or client_profiling or not is_truthy(enabled, default=False):
            raise TestCallRefused(f"a HAL profile needs {flag}=true and no torch profiler")
        return
    if point.rocprofv3_profiler:
        return
    if not point.torch_profiler or not (client_profiling or point.agentx):
        raise TestCallRefused(
            f"{call.points[0]} does not turn the torch profiler on (torch_profiler, and PROFILE=1 unless AgentX), "
            "nor rocprofv3"
        )


def _validate_repro(call: TestCall) -> None:
    """A repro test runs a case from its attachments against one server: one point, no accuracy."""
    if call.prep != _GRID:
        raise TestCallRefused("a repro test runs one point; it is not a sweep")
    if call.accuracy:
        raise TestCallRefused("a repro test does not run accuracy")
    if not call.attachments:
        raise TestCallRefused("a repro test needs the reproduction case as an attachment")


def _check_run_eval(point: Path, accuracy: bool) -> None:
    """The point must say, explicitly, whether it runs accuracy; an unset ``RUN_EVAL`` means on in the round library."""
    raw = _point(point).envs.get(ENV_RUN_EVAL)
    if raw is None:
        raise TestCallRefused(f"{point} does not set RUN_EVAL; an unset value runs accuracy")
    if is_truthy(raw, default=True) != accuracy:
        raise TestCallRefused(f"{point} sets RUN_EVAL={raw!r} but the call asks for accuracy={accuracy}")


def _level(point: BenchmarkPoint) -> int:
    """The concurrency a sweep's point is benched at; 0 for a point that names none."""
    return int(point.envs.get(ENV_CONC) or 0)


def _check_sweep_levels(points: Sequence[Path]) -> None:
    levels = [_level(_point(point)) for point in points]
    if any(level <= 0 for level in levels) or len(set(levels)) != len(levels):
        raise TestCallRefused(f"every sweep point names its own CONC, got {levels}")


# --- the process environment --------------------------------------------------------------------------------------


@contextlib.contextmanager
def _test_environment(call: TestCall) -> Iterator[list[str]]:
    """Set the process environment ``run_grid`` reads for this test, and put it back afterwards; yields the variables
    the test's rounds unset. The session directory is a fresh one holding only the base and the server pins the call
    carries, frozen as a session freezes them, so the rounds never read the asking application's session."""
    facts = call.session_facts or SessionFacts()
    session = Path(tempfile.mkdtemp(prefix="hl-session-"))
    settings = {
        ENV_CURRENT_SESSION_DIR: str(session),
        BENCHMARK_TIMEOUT_ENV: str(int(call.timeout_sec)),
    }
    if call.silence_timeout_sec is not None:
        settings[BENCHMARK_SILENCE_TIMEOUT_ENV] = str(call.silence_timeout_sec)
    if facts.inferencex_path:
        settings["INFERENCEX_PATH"] = facts.inferencex_path
    settings.update({str(key): str(value) for key, value in call.env_overrides.items()})
    # The boot budget is the backend's own: only the call sets it, and a test without one runs with it removed, so a
    # value the operator or the sheet exported never reaches its rounds.
    settings.pop(BOOT_BUDGET_ENV, None)
    if call.boot_budget_sec is not None:
        settings[BOOT_BUDGET_ENV] = str(call.boot_budget_sec)
    # Rendering and the server's context window read the prompt dataset from the process, so it holds the point's: a
    # runner started where another one, or none, is exported measures what the session's points name.
    first = _point(call.points[0])
    settings.pop(DATASET_PATH_ENV, None)
    if dataset := first.envs.get(DATASET_PATH_ENV):
        settings[DATASET_PATH_ENV] = str(dataset)
    # The rounds read the session's framework from the process; a runner starts from its launch environment, which
    # names none, so it is the framework the points are rendered for.
    settings[SESSION_FRAMEWORK_ENV] = first.framework
    cleared = (BOOT_BUDGET_ENV, DATASET_PATH_ENV)
    saved = {key: os.environ.get(key) for key in (*cleared, *settings)}
    for key in cleared:
        os.environ.pop(key, None)
    os.environ.update(settings)
    try:
        if facts.base_launch is not None:
            freeze_base(session, facts.base_launch)
        if facts.server_pins:
            write_server_pins(session, facts.server_pins)
        yield list(dict.fromkeys(call.unset_envs))
    finally:
        os.environ.update({key: value for key, value in saved.items() if value is not None})
        for key in [key for key, value in saved.items() if value is None]:
            os.environ.pop(key, None)
        shutil.rmtree(session, ignore_errors=True)


@contextlib.contextmanager
def _watch_output(call: TestCall) -> Iterator[None]:
    """Call ``call.on_output`` whenever something under the output directory has been written since the last look."""
    if call.on_output is None:
        yield
        return
    stop = threading.Event()

    def newest() -> float:
        try:
            return max((p.stat().st_mtime for p in Path(call.output_dir).rglob("*") if p.is_file()), default=0.0)
        except OSError:
            return 0.0

    def watch() -> None:
        seen = newest()
        while not stop.wait(_OUTPUT_POLL_SEC):
            now = newest()
            if now > seen:
                seen = now
                call.on_output()

    thread = threading.Thread(target=watch, name="hl-output-watch", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=_OUTPUT_POLL_SEC + 1)


@contextlib.contextmanager
def _guard_boot(run: Run) -> Iterator[None]:
    """Publish the cancel scope a round's boot limit cancels (the call's, when it carries one), unless the caller already
    published its own."""
    if current_cancel_scope() is not None:
        yield
        return
    scope = run.call.cancel or CancelScope()
    run.boot = BootGuard(Path(run.call.output_dir), scope)
    with use_cancel_scope(scope):
        yield


# --- one round ----------------------------------------------------------------------------------------------------


def _round_name(run: Run, point: int, role: str) -> str:
    """What ``run_grid`` calls the round, and its directory below the test's output: a warmup or an evaluation by its
    role, a round of a sweep arm by its level, any other by what the test is."""
    if role in (ROLE_WARMUP, ROLE_EVAL):
        return role
    if run.call.prep == _SWEEP:
        return f"c{_level(run.points[point])}"
    return _REPRO if run.call.kind == _REPRO else _TEST


def _round_envs(run: Run, point: int, role: str, held: bool) -> dict[str, str] | None:
    """What a round sets on top of its point: a boot is small and an evaluation runs no bench, whatever the point says,
    and the benches of a graded test on a held server do not evaluate. A round on a server of its own, and an explore's,
    runs its point as it is."""
    if role == ROLE_BOOT:
        return {} if run.points[point].agentx else dict(_BOOT_CLIENT_ENVS)
    if role == ROLE_EVAL:
        return _EVAL_ENVS
    return _BENCH_ENVS if held and run.call.accuracy else None


async def _round(
    run: Run, point: int, role: str = ROLE_MEASURE, *, lifecycle: dict[str, Any] | None = None, ready: bool = False
) -> Ran:
    """One ``run_grid`` call from the point at index ``point``, with the phases it went through stamped.

    ``lifecycle`` is the held server the round runs on (:meth:`_HeldServer.settings`), ``None`` for a round that boots
    and stops a server of its own, on a free port; ``ready`` says the held server is already up, so no boot is watched.
    Only a single-point test's measured round is held to the call's AgentX checkpoint.
    """
    call = run.call
    name = _round_name(run, point, role)
    limit = None
    if run.boot is not None and not ready:
        limit = boot_limit_sec(run.points[point], call.timeout_sec, call.boot_budget_sec)
    with contextlib.nullcontext() if limit is None else run.boot.watching(limit):
        started = time.time()
        result = await run_grid(
            variant=GridVariant(name, unset_envs=run.unset_envs),
            output_root=Path(call.output_dir),
            recipe=GridRecipe(
                call.points[point], base=LaunchLayer(extra_envs=_round_envs(run, point, role, lifecycle is not None))
            ),
            launch=GridLaunch(
                server_lifecycle=lifecycle,
                server_already_ready=ready,
                lifecycle_boot_only=role == ROLE_BOOT,
                warmup_round=role == ROLE_WARMUP,  # the held warmup draws prompts of its own
                evaluation_only=role == ROLE_EVAL,
            ),
            checkpoint=call.checkpoint and call.checkpoint.on(name == _TEST),
        )
        window = (started, time.time())
    stays_up = lifecycle is not None and not lifecycle["cleanup"]
    tail = ROUND_COLLECT if stays_up else TEARDOWN
    shape = RoundShape(role, run.points[point].agentx, ready, is_failure(result), tail)
    for boundary in round_boundaries(window, read_runs(grid_run_dirs(Path(call.output_dir)), window), shape):
        run.phases.begin(boundary.name, at=boundary.at, point=point)
    run.phases.begin(OTHER, at=window[1])  # what follows the round is ``other`` until something stamps
    return Ran(point, role, result, lifecycle is not None)


class _HeldServer:
    """The server the rounds of a test or of a sweep arm share: where its pid files are and which port it listens on."""

    def __init__(self, run: Run) -> None:
        self.pid_dir = Path(run.call.output_dir) / "server_arm"
        self.pid_dir.mkdir(parents=True, exist_ok=True)
        info = resolve_lifecycle_params(run.call.points[0])
        self.eligible = bool(info.get("eligible"))
        self.port = int(info.get("port") or 0)
        self.reason = str(info.get("reason") or "")
        self._run = run

    def settings(self, *, cleanup: bool) -> dict[str, Any]:
        """What a round on the server is launched with; ``cleanup`` says the round stops the server when it ends."""
        return {"cleanup": cleanup, "pid_dir": str(self.pid_dir), "port": self.port}

    def teardown(self) -> None:
        self._run.phases.begin(TEARDOWN)
        survivors = teardown_variant_server(self.pid_dir)
        if survivors:
            self._run.notes.append(f"server pids {survivors} outlived SIGKILL; {self.pid_dir} keeps their record")
        self._run.phases.begin(OTHER)


# --- the rounds of each kind of test ------------------------------------------------------------------------------


def _runner_of(call: TestCall) -> Callable[[Run], Awaitable[None]]:
    if call.kind == _REPRO:
        return _repro
    return _sweep if call.prep == _SWEEP else _single


def _warms_by_default() -> bool:
    """Whether a held test whose call plans no warmup count discards a warmup bench first: always, outside pytest."""
    return not os.environ.get("PYTEST_CURRENT_TEST")


async def _single(run: Run) -> None:
    """The warmup bench when the test has one, the measured bench and, for a graded test, the evaluation, on one held
    server; one round that does it all when the server cannot be held.

    A bench that followed the evaluation started on the KV pool it left full, and read lower. When the warmup failed,
    was stopped or its logs name a cause that settles the test (a crashed server, a refused request), nothing is
    measured.
    """
    server = _HeldServer(run)
    if not server.eligible:
        run.add(await _round(run, 0))
        return
    # A profiled round is not a statistic: it runs once, with no warmup before it.
    once = run.call.kind == _PROFILE or run.points[0].measured_once
    planned = run.call.rounds.warmup_rounds
    warm = not once and (_warms_by_default() if planned is None else bool(planned))
    try:
        if warm:
            warmup = await _round(run, 0, ROLE_WARMUP, lifecycle=server.settings(cleanup=False))
            if not run.add(warmup) or is_failure(warmup.result) or settled(run):
                return
        run.add(await _round(run, 0, lifecycle=server.settings(cleanup=not run.call.accuracy), ready=warm))
        await _evaluate(run, server, 0)
    finally:
        server.teardown()


async def _evaluate(run: Run, server: _HeldServer, point: int) -> None:
    """A graded test's evaluation from the point at index ``point``, after its last bench, on the server it left up;
    none after a failed bench or a stop. One that fails fails the test's accuracy, never a bench's reading."""
    if run.call.accuracy and run.stopped_rc is None and not test_failed(run):
        run.add(await _round(run, point, ROLE_EVAL, lifecycle=server.settings(cleanup=True), ready=True))


async def _sweep(run: Run) -> None:
    """One arm: boot once on the highest level, bench every level on that server, evaluate a graded arm once after the
    last bench from the level it booted on (the quickest to evaluate), tear the server down. An arm that cannot share a
    server runs each level in a round that boots and stops its own, which is the level's only bench.

    A failed boot is the arm's failed row: no level boots another server, as ``CONC`` never reaches the server's launch.
    """
    order = sorted(range(len(run.points)), key=lambda index: -_level(run.points[index]))
    server = None if run.points[0].sweeps_on_cold_servers else _HeldServer(run)
    if server is None or not server.eligible:
        why = "every level sends the same requests" if server is None else server.reason
        run.notes.append(f"server restarted per level: {why}")
        for point in order:
            if not run.add(await _round(run, point)):
                return
        return
    try:
        boot = await _round(run, order[0], ROLE_BOOT, lifecycle=server.settings(cleanup=False))
        if is_failure(boot.result):
            run.add(boot)
            return
        for point in order:
            # The last level stops the server unless the evaluation follows it.
            cleanup = point == order[-1] and not run.call.accuracy
            if not run.add(await _round(run, point, lifecycle=server.settings(cleanup=cleanup), ready=True)):
                return
        await _evaluate(run, server, order[0])
    finally:
        server.teardown()


async def _repro(run: Run) -> None:
    """Boot the server the way a test does, run the case against it, tear the server down.

    No warmup and no measured round: the server only has to be up. A server that does not boot ends the test as a
    failed test does; a case that cannot run to a verdict ends it as a failure of the measurement, never a verdict.
    """
    server = _HeldServer(run)
    if not server.eligible:
        _fail_case(run, f"the server cannot be held up for the case ({server.reason})")
        return
    try:
        boot = await _round(run, 0, ROLE_BOOT, lifecycle=server.settings(cleanup=False))
        run.add(boot)
        if not is_failure(boot.result) and run.stopped_rc is None:
            run.phases.begin(REPRO_CASE)
            await asyncio.to_thread(_run_case, run, server.port)
            run.phases.begin(OTHER)
    finally:
        server.teardown()


def _fail_case(run: Run, reason: str) -> None:
    run.case_failed = True
    run.notes.append(f"repro_case_error: {reason}")


def _run_case(run: Run, port: int) -> None:
    call = run.call
    left = call.timeout_sec - (time.monotonic() - run.started)
    timeout = max(1.0, min(_CASE_TIMEOUT_SEC, left * _CASE_TIME_SHARE))
    try:
        script = find_case(Path(call.cwd) / "attach", [attachment.id for attachment in call.attachments])
        run_case(
            script,
            base_url=f"http://127.0.0.1:{port}",
            model=_model_of(run.points[0]),
            timeout_sec=timeout,
            output_dir=Path(call.output_dir),
        )
    except ReproError as exc:
        _fail_case(run, str(exc))


def _model_of(point: BenchmarkPoint) -> str:
    """The name the server of ``point`` answers to, which the case is told to send: a model package's own name, not the
    path of the test's copy of it."""
    framework = framework_named(point.framework)
    if framework is None:
        return point.model
    try:
        return framework_facts(framework).served_name(point.model)
    except ModelFileError as exc:
        raise ReproError(f"cannot name the model the case asks for: {exc}") from exc


# --- a profile, and the second tracer beside it -------------------------------------------------------------------


def _tracer(call: TestCall, notes: list[str]) -> SecondTracer | None:
    """The installed second tracer made ready for a profile test, or ``None``, with a note when it says why not."""
    if call.kind != _PROFILE or not torch_profiled(_point(call.points[0]).framework):
        return None
    prepared = second_tracer.prepare(call.points, os.environ)
    if isinstance(prepared, str):
        notes.append(prepared)
        return None
    return prepared


def _traced(call: TestCall, tracer: SecondTracer | None, notes: list[str]) -> tuple[TestCall, SecondTracer | None]:
    """The call whose points launch their servers under ``tracer``; unchanged, with a note, when it cannot be given
    them. Read in the test's own process environment, which the server inherits."""
    if tracer is None:
        return call, None
    try:
        return dataclasses.replace(call, points=tracer.traced_points(call.points, os.environ)), tracer
    except (second_tracer.TracerError, OSError, ValueError, yaml.YAMLError) as exc:
        notes.append(f"{tracer.name}: skipped ({str(exc).strip()[:300]})")
        return call, None


def _traced_attempt_failed(run: Run) -> str:
    """Why the traced attempt of a profile failed in a way a run without the tracer may not, or ``""``.

    A round that failed, or passed with no trace, is run again; a timeout, a cancellation or a run out of the session's
    time is not: the time is spent.
    """
    results = [ran.result for ran in run.results]
    if run.traced is None or run.stopped_rc is not None:
        return ""
    if any(result.error_class in _TIMEOUT_CLASSES for result in results):
        return ""
    for result in results:
        if is_failure(result):
            first = (result.error or result.error_class or "the round failed").strip().splitlines()
            return (first[0] if first else "the round failed")[:300]
    if not any(result.workspace and round_has_traces(Path(result.workspace)) for result in results):
        return "the profiled round left no trace file"
    return ""


def _set_aside(run: Run) -> None:
    """Remove what the failed traced attempt left in the test's output, keeping the tail of its server log, so the
    attempt without the tracer starts from an empty one and the bundle carries one attempt's traces."""
    output = Path(run.call.output_dir)
    for ran in run.results:
        second_tracer.keep_attempt(ran.result.server_log_path, output)
        if ran.result.workspace:
            shutil.rmtree(ran.result.workspace, ignore_errors=True)
    shutil.rmtree(output / "capture_traces", ignore_errors=True)


def _ranks(point: BenchmarkPoint) -> int:
    """The worker processes a second tracer's check expects: the point's tensor-parallel size."""
    try:
        return max(1, int(point.envs.get(ENV_TP) or 1))
    except (TypeError, ValueError):
        return 1


def _gather_traces(run: Run, point: BenchmarkPoint) -> None:
    """Move the profiled round's traces into ``<output_dir>/profile``, where the bundle and the analysis find them; for
    a server under no torch profiler, write the table of its dispatches instead.

    ``point`` is the caller's point: the framework-table isolation's private copy is gone once the round ends.
    """
    destination = Path(run.call.output_dir) / PROFILE_DIR
    ok = [Path(ran.result.workspace) for ran in run.results if ran.result.workspace and not is_failure(ran.result)]
    if hal_statistics_flag(point.framework):
        moved = sum(collect_hal_statistics(workspace, destination, point) for workspace in ok)
    elif point.rocprofv3_profiler:
        try:
            moved = sum(collect_kernel_dispatches(workspace, destination) for workspace in ok)
        except TraceCutError as exc:
            run.traceless = True
            run.error_class = PROFILE_TRACE_CUT
            run.notes.append(f"{PROFILE_TRACE_CUT}: {exc}")
            return
    else:
        moved = sum(collect_traces(workspace, destination) for workspace in ok)
    if ok and not moved:
        run.traceless = True
        run.notes.append("profile_no_trace: the profiled round left no trace file")


def _raise_on_timeout(run: Run) -> None:
    for ran in run.results:
        if ran.result.error_class in _TIMEOUT_CLASSES:
            raise MeasurementTimeout(
                run.call.task_id, run.call.timeout_sec, output=ran.result.error, phases=stamped_phases(run)
            )
