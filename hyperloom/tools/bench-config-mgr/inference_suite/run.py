# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One round, from its config to its ``report.json``: :func:`run_round` runs exactly one, into an empty run_dir.

Before anything starts the round checks what it runs on: the staged tools, the source files, the frozen base, the
installed framework's version (D6) and its parser (D7) unless the server is external, and the eval's served context.
It then acquires the server, runs the load and the eval on it, and releases it; an AgentX round that boots its server
builds the replay's dataset while it boots. The power recorder samples the node for
the whole round and bounds each phase by the instant its mark carries; once the round ends, ``power.json`` is written
with the load's token counts and the report carries its summary. The KV sampler scrapes the ready server and tags each
reading with its phase. An AgentX profile round opens the server's capture window on the replay's phase clock, a fixed
profile round around its measured pass. A scriptable round runs its base's script in place of a server and a load, and
a scriptable profile round captures the script's whole run. Every child is reaped and every artifact written before :func:`run_round`
returns, so the run_dir does not change after it; ``report.json`` is written last.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import math
import os
import shutil
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from hyperloom_common.amd_smi import AmdSmiError
from hyperloom_common.gpu_telemetry import (
    GpuPhase,
    PowerRecorder,
    PowerRecording,
    RecorderScope,
    RecorderTiming,
    TokenCounts,
)
from hyperloom_common.io import atomic_write_json
from inference_suite import framework_version, parser_check, staging
from inference_suite.compose import Refusal, RoundFacts, compose
from inference_suite.contracts.base_launch import (
    BaseLaunch,
    CredentialNotHeld,
    EnvValue,
    document_digest,
    held_env,
)
from inference_suite.contracts.config import ConfigError, LifecycleMode, SuiteConfig, WorkloadKind
from inference_suite.contracts.launch import ClientInvocation, Launch, LaunchError, VersionCheck
from inference_suite.contracts.layout import RunLayout
from inference_suite.contracts.report import (
    AgentxResult,
    EvalResult,
    ExitCodes,
    FailedStep,
    FixedMetrics,
    GPU_METRIC_KEYS,
    GpuMonitorBlock,
    MetricStats,
    MlperfResult,
    PowerSummary,
    ProbeOutcome,
    ProfileResult,
    Report,
    RunStatus,
    ServerFacts,
)
from inference_suite.eval.definition import EvalPlan, EvalRefusal, StagedEval, plan_eval
from inference_suite.framework_probe import FrameworkProbeError, probe_install
from inference_suite.framework_version import VersionRefusal
from inference_suite.frameworks import Framework, FrameworkKind, framework_facts
from inference_suite.load import agentx, mlperf
from inference_suite.load.agentx import AgentxRound, AgentxTool, DatasetPrep, run_agentx
from inference_suite.load.fixed import (
    ClientTool,
    FixedOutcome,
    FixedRound,
    MeasuredWindow,
    OutputActivity,
    client_refusal,
    dataset_refusal,
    measured_invocation,
    read_client_accuracy,
    run_fixed,
    scored_by_client,
)
from inference_suite.load.mlperf import MlperfRound, run_mlperf
from inference_suite.load.scriptable import run_scriptable
from inference_suite.profile.agentx_window import AgentxWindow
from inference_suite.profile.fixed_window import FixedWindow
from inference_suite.profile.inject import (
    WindowCapture,
    PROFILE_STOP_TIMEOUT_SEC,
    admin_key,
    is_wrapper_profiler,
    make_trace_dirs,
    profiler_layer,
    settle_traces,
    wrap_server_argv,
)
from inference_suite.pins import LM_EVAL_DISTRIBUTION
from inference_suite.runtime.gpus import GpuAssignmentError, amd_smi_cards, gpu_assignment
from inference_suite.runtime.phases import Phase, PhaseClock, PhaseListener
from inference_suite.runtime.process import spawn
from inference_suite.runtime.server import (
    Server,
    ServerLaunch,
    ServerLifecycle,
    inherited_env,
    server_process_env,
    server_url,
)
from inference_suite.runtime.watch import POLL_SEC, Cancel, RoundGate, Stop, wait_child
from inference_suite.telemetry.kv_poll import KvMetricsPoller
from inference_suite.telemetry.kv_record import PHASES as KV_PHASES
from inference_suite.telemetry.kv_record import KvMetricsRecorder

log = logging.getLogger(__name__)

#: The eval process's request, beside the definition it was planned from.
EVAL_REQUEST_FILE = "request.json"
#: lm-eval names each results file ``results_<time>.json`` below the output path it is given.
_LM_EVAL_RESULTS = "results_*.json"
#: Recorded when the serving interpreter's framework carries no version and the base names no recipe version to hold
#: it to (D6 is not applicable).
UNVERSIONED = "unversioned"
#: The marks that move the power recorder's phase; the eval's end returns it to ``finished``, so the eval phase holds
#: only the eval.
_GPU_PHASES: Mapping[Phase, GpuPhase] = {
    Phase.SPAWN: GpuPhase.BOOT,
    Phase.READY: GpuPhase.READY,
    Phase.WARMUP: GpuPhase.WARMUP,
    Phase.MEASURED: GpuPhase.MEASURED,
    Phase.FINISHED: GpuPhase.FINISHED,
    Phase.EVAL: GpuPhase.EVAL,
    Phase.EVAL_END: GpuPhase.FINISHED,
    Phase.TEARDOWN: GpuPhase.TEARDOWN,
}
_CLIENT_PROCESS_PHASES = (Phase.MEASURED, Phase.FINISHED)
_COUNTED_LOADS = (WorkloadKind.FIXED.value, WorkloadKind.AGENTX.value, WorkloadKind.MLPERF.value)
_UTF8 = "utf-8"


@dataclass(frozen=True)
class RoundResult:
    """What one round left: its report, and the run_dir it wrote."""

    report: Report
    layout: RunLayout


def _not_cancelled() -> str:
    return ""


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _write_config(config: SuiteConfig, layout: RunLayout) -> str:
    """Write ``config.yaml`` and return its sha256, the ``config_sha256`` the launch records."""
    data = yaml.safe_dump(config.to_document(), sort_keys=False).encode(_UTF8)
    layout.config.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _gpu_listener(recorder: PowerRecorder, workload: WorkloadKind) -> PhaseListener:
    # A fixed round's marks bracket the client process, its setup and teardown included; the recorder takes its
    # measured window from the client's own stamps instead (_Round._run_load).
    skipped = _CLIENT_PROCESS_PHASES if workload is WorkloadKind.FIXED else ()

    def hear(phase: Phase, mono: float) -> None:
        gpu_phase = None if phase in skipped else _GPU_PHASES.get(phase)
        if gpu_phase is not None:
            recorder.note_phase(gpu_phase, mono)

    return hear


def _power_cards(config: SuiteConfig) -> tuple[int, ...]:
    """The amd-smi cards the recorder keys the server's GPUs by; none when they cannot be named, so the energy is
    invalid rather than read off another card."""
    try:
        return amd_smi_cards(config.server.gpus)
    except AmdSmiError as exc:
        log.warning("the round's power is not measured: %s", exc)
        return ()


def _recorder(config: SuiteConfig, layout: RunLayout) -> PowerRecorder | None:
    telemetry = config.telemetry.gpu
    if not telemetry.enabled:
        return None
    scope = RecorderScope(gpus=_power_cards(config), external_server=config.lifecycle.mode is LifecycleMode.EXTERNAL)
    timing = RecorderTiming(fast_sec=telemetry.interval_sec)
    return PowerRecorder(output_path=str(layout.power), scope=scope, timing=timing)


def _token_counts(sections: Mapping[str, object]) -> TokenCounts | None:
    """What the measured window served, from the load's report section; ``None`` for a load that counts no tokens."""
    load = next((section for name in _COUNTED_LOADS if (section := sections.get(name)) is not None), None)
    if isinstance(load, FixedMetrics):
        values = load.values
        return TokenCounts(
            *(_count(values[key]) for key in ("completed_requests", "total_input_tokens", "total_output_tokens"))
        )
    if isinstance(load, AgentxResult):
        return TokenCounts(load.counts["successful"], load.counts["input_tokens"], load.counts["output_tokens"])
    if isinstance(load, MlperfResult):
        result = load.result
        return TokenCounts(_count(result.get("completed")), None, _count(result.get("total_output_tokens")))
    return None


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(frozen=True)
class _PowerSections:
    """The report's view of the round's ``power.json``."""

    gpu_monitor: tuple[GpuMonitorBlock, ...] = ()
    power: PowerSummary | None = None


def _finish_power(recorder: PowerRecorder | None, round_: _Round) -> _PowerSections:
    """Write ``power.json`` with the round's token counts, and return what the report carries of it."""
    if recorder is None:
        return _PowerSections()
    recording, document = recorder.finish(_token_counts(round_.sections), aborted=round_.stop is not None)
    return _PowerSections(_gpu_monitor(recording), PowerSummary.of(document))


def _gpu_monitor(recording: PowerRecording) -> tuple[GpuMonitorBlock, ...]:
    """One block per card whose energy is the round's, over the measured phase."""
    sampled = set(recording.sampled_gpus())
    return tuple(_monitor_block(gpu, recording) for gpu in recording.energy_scope() if gpu in sampled)


def _monitor_block(gpu: int, recording: PowerRecording) -> GpuMonitorBlock:
    stats = recording.monitor_stats(gpu)
    metrics = {
        key: None if (read := stats[key]) is None else MetricStats(read.min, read.max, read.avg)
        for key in GPU_METRIC_KEYS
    }
    return GpuMonitorBlock(gpu, stats["sample_count"], **metrics)


def _load_base(config: SuiteConfig) -> BaseLaunch | Stop:
    path = Path(config.server.base.path)
    try:
        base = BaseLaunch.from_document(json.loads(path.read_text(encoding=_UTF8)))
    except (OSError, ValueError) as exc:
        return Stop(FailedStep.CONFIG_INVALID, f"the base {path} cannot be read: {exc}")
    if base.digest() != config.server.base.digest:
        detail = f"the config names {config.server.base.digest}, {path} gives {base.digest()}"
        return Stop(FailedStep.BASE_DIGEST_MISMATCH, detail)
    try:
        config.check_base(base)
    except ConfigError as exc:
        return Stop(FailedStep.CONFIG_INVALID, str(exc))
    return base


def _changed_source_files(config: SuiteConfig) -> Stop | None:
    server = config.server
    changed = [path for path, sha256 in server.source_files.items() if _file_sha256(Path(path)) != sha256]
    changed += [path for path in server.absent_source_files if Path(path).exists()]
    if not changed:
        return None
    return Stop(FailedStep.SOURCE_FILES_CHANGED, f"changed since the config was written: {', '.join(changed)}")


def _runnable_env(env: Mapping[str, EnvValue]) -> dict[str, str] | Stop:
    try:
        return held_env(env, os.environ)
    except CredentialNotHeld as exc:
        return Stop(FailedStep.CONFIG_INVALID, str(exc))


def _measured_invocation(config: SuiteConfig, client: ClientTool | AgentxTool) -> ClientInvocation | None:
    """The load's measured run as ``launch.json`` records it; a round without a load records none."""
    if isinstance(client, AgentxTool):
        return agentx.measured_invocation(config, client)
    if config.workload is WorkloadKind.FIXED:
        return measured_invocation(config, client, server_url(config.server))
    return None


def _provisional_check(base: BaseLaunch) -> VersionCheck:
    """The version check a launch is composed with before the probe answers; :meth:`_Round._hold_framework` replaces it."""
    return framework_version.unheld(base.image) or VersionCheck.PASSED


@dataclass(frozen=True)
class _Prepared:
    """What the round runs once every check before the server has passed; ``admin_key`` is the key a profile round's
    server holds in its environment, which its profile window sends."""

    launch: Launch
    server_env: Mapping[str, str]
    client: ClientTool | AgentxTool
    eval_plan: EvalPlan | None
    admin_key: str | None


class _KvSampler:
    """Scrapes the server's ``/metrics`` into ``kv_metrics.json`` from the ready server until its load and eval end.

    The recorder is not thread-safe: the lock orders the sampling thread's scrapes with the phase marks of the round's.
    """

    def __init__(self, base_url: str, layout: RunLayout) -> None:
        self._recorder = KvMetricsRecorder(poller=KvMetricsPoller(f"{base_url}/metrics"), output_path=layout.kv_metrics)
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def hear(self, phase: Phase, mono: float) -> None:
        if self._thread is not None and phase.value in KV_PHASES:
            with self._lock:
                self._recorder.note_phase(phase.value, mono)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._sample, name="kv-metrics-sampler", daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._done.wait(POLL_SEC):
            with self._lock:
                self._recorder.tick(time.monotonic())

    def close(self, *, aborted: bool) -> None:
        if self._thread is None:
            return
        self._done.set()
        self._thread.join()
        with self._lock:
            self._recorder.close(aborted=aborted)


def _lm_eval_version() -> str | Stop:
    try:
        return importlib.metadata.version(LM_EVAL_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return Stop(FailedStep.STAGING_MISSING, f"{LM_EVAL_DISTRIBUTION} is not installed for {sys.executable}")


class _Round:
    """One round's progress: the first step it failed at, and the report sections it has filled so far."""

    def __init__(self, config: SuiteConfig, layout: RunLayout, gpu: PowerRecorder | None, cancel: Cancel) -> None:
        self.config = config
        self.layout = layout
        self.kv = _KvSampler(server_url(config.server), layout)
        self.gpu = gpu
        listeners = (self.kv.hear,) if gpu is None else (self.kv.hear, _gpu_listener(gpu, config.workload))
        self.clock = PhaseClock(listeners)
        self.cancel = cancel
        self.started_unix = time.time()
        self.gate = RoundGate(config.deadlines, cancel, time.monotonic())
        self.stop: Stop | None = None
        self.load_measured = False
        self.server: ServerFacts | None = None
        self.codes = ExitCodes()
        self.sections: dict[str, object] = {}
        self.capture: WindowCapture | None = None

    def fail(self, stop: Stop) -> None:
        if self.stop is None:
            self.stop = stop

    @property
    def tool_cache(self) -> Path:
        return Path(self.config.paths.tool_cache)

    def run(self, config_sha256: str) -> None:
        stop = self._run(config_sha256)
        if stop is not None:
            self.fail(stop)

    def _run(self, config_sha256: str) -> Stop | None:
        staged = staging.verify(self.tool_cache, self.config.paths.tool_manifest_sha256)
        if staged.missing:
            return Stop(FailedStep.STAGING_MISSING, staged.detail)
        stop = _changed_source_files(self.config)
        if stop is not None:
            return stop
        base = _load_base(self.config)
        if isinstance(base, Stop):
            return base
        if self.config.workload is WorkloadKind.SCRIPTABLE:
            self._run_scriptable(base)
            return None
        prepared = self._prepare(base, RoundFacts(config_sha256, UNVERSIONED, _provisional_check(base), staged.pins))
        if isinstance(prepared, Stop):
            return prepared
        atomic_write_json(self.layout.launch, prepared.launch.to_document())
        self._serve(prepared)
        return None

    def _run_scriptable(self, base: BaseLaunch) -> None:
        profile = self.config.profile.enabled
        if profile:
            make_trace_dirs(self.layout)
        outcome = run_scriptable(self.config, base, self.gate, self.clock)
        if profile and outcome.invocation is not None:
            self.sections["profile"] = _profile_result(self.layout)
        self.codes = replace(self.codes, client=outcome.returncode)
        if outcome.result is not None:
            self.sections[WorkloadKind.SCRIPTABLE.value] = outcome.result
            self.load_measured = True
        if outcome.stop is not None:
            self.fail(outcome.stop)

    def _prepare(self, base: BaseLaunch, facts: RoundFacts) -> _Prepared | Stop:
        config = self.config
        refused = _load_refusal(config)
        if refused is not None:
            return refused
        framework = Framework(base.framework)
        if framework_facts(framework).kind is not FrameworkKind.SERVING:
            return Stop(
                FailedStep.CONFIG_INVALID, f"{framework.value} serves nothing for a {config.workload.value} round"
            )
        assignment = self._gpu_assignment(framework)
        if isinstance(assignment, Stop):
            return assignment
        client = self._client(framework)
        facts = replace(
            facts,
            client=_measured_invocation(config, client),
            profiler=profiler_layer(config, framework),
            gpu_assignment=assignment,
        )
        composed = compose(config, base, facts)
        if isinstance(composed, Refusal):
            return Stop(composed.step, composed.detail)
        env = _runnable_env(composed.env)
        if isinstance(env, Stop):
            return env
        server_env = server_process_env(config.server, framework, env)
        launch = self._hold_framework(composed, server_env)
        if isinstance(launch, Stop):
            return launch
        eval_plan = self._plan_eval(launch)
        if isinstance(eval_plan, Stop):
            return eval_plan
        if eval_plan is not None:
            launch = replace(launch, eval=eval_plan.invocation(sys.executable, self._eval_request))
        if facts.profiler is None:
            return _Prepared(launch, server_env, client, eval_plan, None)
        make_trace_dirs(self.layout)
        if is_wrapper_profiler(framework):
            try:
                wrapped_entry = wrap_server_argv(launch.entrypoint, framework, self.layout, env=server_env)
            except LaunchError as exc:
                return Stop(FailedStep.PROFILE_REFUSED, str(exc))
            launch = replace(launch, entrypoint=wrapped_entry)
        key = admin_key(framework, launch.argv, server_env)
        if key is not None:
            server_env = {**server_env, framework_facts(framework).profiler.admin_key.env: key}
        return _Prepared(launch, server_env, client, eval_plan, key)

    def _gpu_assignment(self, framework: Framework) -> str | None | Stop:
        """The round's cards as a server that reads no ROCr mask is assigned them; ``None`` for any other server, or
        a round that starts none."""
        if framework_facts(framework).gpu_assignment_env is None:
            return None
        if self.config.lifecycle.mode is LifecycleMode.EXTERNAL:
            return None
        try:
            return gpu_assignment(self.config.server.gpus)
        except GpuAssignmentError as exc:
            return Stop(FailedStep.GPUS_UNAVAILABLE, f"{framework.value} takes its cards by OS identity: {exc}")

    def _client(self, framework: Framework) -> ClientTool | AgentxTool:
        root = staging.inferencex_root(self.tool_cache)
        if self.config.workload is WorkloadKind.AGENTX:
            return AgentxTool.staged(root)
        return ClientTool(sys.executable, str(root), framework_facts(framework).load_api)

    def _hold_framework(self, launch: Launch, env: Mapping[str, str]) -> Launch | Stop:
        """``launch`` once the serving interpreter's install reaches the recipe's version (D6) and its parser accepts
        every flag and has an option for each flag pinned unset (D7), recording where that interpreter imports the
        probed packages from.

        An external round holds nothing: it never starts ``launch``, and the server it reaches may run on another host.
        A base whose image settles the check by itself (no recipe version, or an assumed one) keeps that verdict.
        """
        if self.config.lifecycle.mode is LifecycleMode.EXTERNAL:
            check = framework_version.unheld(launch.base.image) or VersionCheck.NOT_HELD
            return replace(launch, framework=replace(launch.framework, version_check=check))
        server = self.config.server
        python = server.framework_python
        try:
            install = probe_install(
                python, launch.framework.name, env, cwd=self.layout.framework_cwd, packages=server.import_packages
            )
        except FrameworkProbeError as exc:
            return Stop(FailedStep.FRAMEWORK_VERSION_UNKNOWN, str(exc))
        verdict = framework_version.check(install.version, launch.base.image)
        if isinstance(verdict, VersionRefusal):
            return Stop(verdict.step, verdict.detail)
        held = replace(
            launch.framework,
            installed_version=install.version or UNVERSIONED,
            version_check=verdict,
            import_roots=install.import_roots,
        )
        launch = replace(launch, framework=held)
        try:
            refusal = parser_check.check(launch, python, env, cwd=self.layout.framework_cwd, unset=server.pinned_unset)
        except parser_check.ParserCheckError as exc:
            return Stop(FailedStep.FLAG_UNKNOWN, str(exc))
        except FrameworkProbeError as exc:
            # The interpreter could not run its own parser, so no flag was judged; the install is what failed.
            return Stop(FailedStep.FRAMEWORK_VERSION_UNKNOWN, str(exc))
        if refusal is None:
            return launch
        source = "an unnamed" if refusal.source is None else f"the {refusal.source.value}"
        return Stop(refusal.step, f"{source} layer: {refusal.detail}")

    @property
    def _eval_request(self) -> Path:
        return self.layout.eval_dir / EVAL_REQUEST_FILE

    def _plan_eval(self, launch: Launch) -> EvalPlan | Stop | None:
        if not self.config.eval.enabled:
            return None
        version = _lm_eval_version()
        if isinstance(version, Stop):
            return version
        task_yaml = staging.inferencex_root(self.tool_cache) / staging.GSM8K_TASK
        plan = plan_eval(self.config, launch, StagedEval(task_yaml, version), self.layout)
        if isinstance(plan, EvalRefusal):
            return Stop(plan.step, plan.detail)
        plan.write(self.layout, self._eval_request)
        return plan

    def _serve(self, prepared: _Prepared) -> None:
        launch = prepared.launch
        # The server's identity leaves out the load and the eval, so a reuse round finds the server a boot round left.
        server_digest = replace(launch, client=None, eval=None).digest()
        server_launch = ServerLaunch(launch.argv, prepared.server_env, launch.framework.name, server_digest)
        lifecycle = ServerLifecycle(self.config, server_launch, self.clock, self.cancel)
        try:
            acquired = self._acquire(lifecycle, prepared.client)
            if isinstance(acquired, Stop):
                self.fail(acquired)
            else:
                self._sampled(acquired, prepared)
        finally:
            # The AgentX dataset cache is gigabytes, and the run_dir is signed whole against a size cap.
            shutil.rmtree(self.layout.aiperf_dataset_cache, ignore_errors=True)
            shutil.rmtree(self.layout.client_scratch, ignore_errors=True)
            drain_sec = (
                PROFILE_STOP_TIMEOUT_SEC
                if self.capture is not None and is_wrapper_profiler(Framework(launch.framework.name))
                else 0.0
            )
            released = lifecycle.release(drain_timeout_sec=drain_sec)
            server = self.config.server
            reused = self.config.lifecycle.mode.finds_server
            self.server = ServerFacts(server.host, server.port, server.served_model_name, reused, released.log_range)
            self.codes = replace(self.codes, server=released.returncode)
            if released.teardown is not None:
                self.fail(released.teardown)
            if self.capture is not None:
                self.sections["profile"] = _profile_result(self.layout)

    def _acquire(self, lifecycle: ServerLifecycle, client: ClientTool | AgentxTool) -> Server | Stop:
        """The round's server; an AgentX round that boots one builds its replay's dataset while it does."""
        if not (isinstance(client, AgentxTool) and agentx.preps_dataset(self.config)):
            return lifecycle.acquire()
        prep = DatasetPrep.start(self.config, client)
        try:
            return lifecycle.acquire()
        finally:
            prep.stop()

    def _sampled(self, server: Server, prepared: _Prepared) -> None:
        if self.config.telemetry.kv:
            self.kv.start()
        try:
            self._on_server(server, prepared)
        finally:
            self.kv.close(aborted=self.stop is not None)

    def _on_server(self, server: Server, prepared: _Prepared) -> None:
        if not self._run_load(server, prepared) or prepared.eval_plan is None:
            return
        result = self._run_eval(server, prepared.eval_plan)
        if isinstance(result, Stop):
            self.fail(result)
        else:
            self.sections["eval"] = result

    def _run_load(self, server: Server, prepared: _Prepared) -> bool:
        """Run the round's load on ``server``, if it has one; whether the round goes on."""
        workload = self.config.workload
        if isinstance(prepared.client, AgentxTool):
            framework = Framework(prepared.launch.framework.name)
            return self._run_agentx(server, prepared.client, framework, prepared.admin_key)
        if workload is WorkloadKind.MLPERF:
            outcome = run_mlperf(MlperfRound(self.config, server, self.gate, self.clock))
            return self._loaded(outcome.returncode, outcome.result, outcome.stop)
        if workload is WorkloadKind.FIXED:
            fixed = self._run_fixed(server, prepared)
            if self.gpu is not None and fixed.timed is not None:
                self.gpu.note_timed_run(fixed.timed)
            loaded = self._loaded(fixed.returncode, fixed.metrics, fixed.stop)
            if loaded and scored_by_client(self.config):
                self._client_scored()
            return loaded
        return True

    def _client_scored(self) -> None:
        """Record what the client command scored as it evaluated, the round's one evaluation: its eval code is 0 when it
        wrote a score, and a score it could not give fails the round's accuracy, not its load."""
        accuracy = read_client_accuracy(self.layout.client_accuracy)
        if isinstance(accuracy, Stop):
            self.codes = replace(self.codes, eval=1)
            self.fail(accuracy)
            return
        self.sections["client_accuracy"] = accuracy
        self.codes = replace(self.codes, eval=0 if accuracy.score is not None else 1)
        if accuracy.score is None:
            why = accuracy.error or accuracy.veto or "it gave no reason"
            self.fail(Stop(FailedStep.EVAL_FAILED, f"the client command scored no accuracy: {why}"))

    def _loaded(self, returncode: int | None, section: object | None, stop: Stop | None) -> bool:
        """Record the load's exit code, report section and stop; whether the round goes on."""
        self.codes = replace(self.codes, client=returncode)
        if section is not None:
            self.sections[self.config.workload.value] = section
        if stop is not None:
            self.fail(stop)
            return False
        self.load_measured = True
        return True

    def _run_fixed(self, server: Server, prepared: _Prepared) -> FixedOutcome:
        """Run the fixed load, with a profile round's window around its measured pass."""
        config = self.config
        if not config.profile.enabled:
            return run_fixed(FixedRound(config, prepared.client, server, self.gate, self.clock))
        framework = Framework(prepared.launch.framework.name)
        window = FixedWindow(config.profile, framework, server.base_url, self.clock, prepared.admin_key)
        measured = MeasuredWindow(window.open, window.close)
        outcome = run_fixed(FixedRound(config, prepared.client, server, self.gate, self.clock, measured))
        self.capture = window.finish(self.layout)
        return outcome

    def _run_agentx(self, server: Server, harness: AgentxTool, framework: Framework, key: str | None) -> bool:
        """Replay the traces, with the profile window following the replay's phases; whether the round goes on."""
        config = self.config
        window = (
            AgentxWindow(config.profile, framework, server.base_url, self.clock, key)
            if config.profile.enabled
            else None
        )
        listeners = () if window is None else (window.hear,)
        outcome = run_agentx(AgentxRound(config, harness, server, self.gate, self.clock, listeners))
        if window is not None:
            self.capture = window.finish(self.layout)
        self.codes = replace(self.codes, client=outcome.returncode)
        if outcome.result is not None:
            self.sections[WorkloadKind.AGENTX.value] = outcome.result
            self.load_measured = True
        if outcome.stop is not None:
            self.fail(outcome.stop)
            return False
        return True

    def _run_eval(self, server: Server, plan: EvalPlan) -> EvalResult | Stop:
        layout = self.layout
        invocation = plan.invocation(sys.executable, self._eval_request)
        self.clock.mark(Phase.EVAL)
        child = spawn(invocation.argv, inherited_env(self.config.server), layout.eval_stdout, layout.eval_stderr)
        budget = _EvalBudget(self.config.deadlines.eval_sec, time.monotonic())
        activity = OutputActivity(server, layout.eval_stderr)
        ended = wait_child(child, self.gate, lambda now: budget.check(now) or activity.check(now))
        self.clock.mark(Phase.EVAL_END)
        if isinstance(ended, Stop):
            return ended
        self.codes = replace(self.codes, eval=ended.returncode)
        if ended.returncode != 0:
            return Stop(
                FailedStep.EVAL_FAILED, f"the eval exited with code {ended.returncode}; see {layout.eval_stderr}"
            )
        return _eval_result(layout, plan, self.config.eval.task.value)

    def report(self, power: _PowerSections) -> Report:
        config = self.config
        workload = getattr(config, config.workload.value, None)
        stop = self.stop
        return Report(
            run_status=RunStatus.of(None if stop is None else stop.step, self.load_measured),
            workload_kind=config.workload,
            started_unix=round(self.started_unix, 3),
            ended_unix=round(time.time(), 3),
            codes=self.codes,
            failed_step=None if stop is None else stop.step,
            failure_detail=None if stop is None else stop.detail,
            workload_digest=None if workload is None else document_digest(workload.to_document()),
            concurrency=getattr(workload, "concurrency", None),
            server=self.server,
            gpu_monitor=power.gpu_monitor,
            power=power.power,
            **self.sections,  # type: ignore[arg-type]
        )


def _load_refusal(config: SuiteConfig) -> Stop | None:
    """Why the round's load cannot run as its config writes it, asked before the server starts."""
    if config.agentx is not None:
        return agentx.refusal(config.agentx)
    if config.mlperf is not None:
        return mlperf.refusal(config.mlperf)
    if config.fixed is not None:
        return dataset_refusal(config.fixed) or client_refusal(config.fixed)
    return None


def _profile_result(layout: RunLayout) -> ProfileResult:
    """The report's profile section once the server or the script has stopped writing its traces."""
    return ProfileResult(settle_traces(layout))


@dataclass(frozen=True)
class _EvalBudget:
    """The eval's own time budget, inside the round's."""

    eval_sec: float
    started: float

    def check(self, now: float) -> Stop | None:
        if now - self.started < self.eval_sec:
            return None
        return Stop(FailedStep.EVAL_FAILED, f"the eval ran past its {self.eval_sec}s budget")


def _finite_scores(scores: Mapping[str, object]) -> dict[str, float]:
    return {
        name: float(value)
        for name, value in scores.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }


def _eval_result(layout: RunLayout, plan: EvalPlan, task: str) -> EvalResult | Stop:
    """The eval's score as lm-eval wrote it, with the probe's counts, under the definition it was planned with."""
    results = sorted(layout.eval_dir.rglob(_LM_EVAL_RESULTS))
    if not results:
        return Stop(FailedStep.EVAL_FAILED, f"lm-eval wrote no {_LM_EVAL_RESULTS} below {layout.eval_dir}")
    path = results[-1]
    try:
        document = json.loads(path.read_text(encoding=_UTF8))
        probe = ProbeOutcome.from_document(json.loads(layout.eval_probe.read_text(encoding=_UTF8)))
        scores = document["results"][task]
        version = document.get("versions", {}).get(task)
        return EvalResult(
            task=task,
            scores=_finite_scores(scores),
            task_version=None if version is None else str(version),
            definition=plan.definition,
            definition_digest=plan.digest,
            results_file=path.relative_to(layout.root).as_posix(),
            probe=probe,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return Stop(FailedStep.EVAL_FAILED, f"the eval output in {layout.eval_dir} cannot be read: {exc!r}")


def _anchored(config: SuiteConfig, root: Path) -> SuiteConfig:
    """``config`` with its relative paths below ``root``: the server, the harness and the probes start elsewhere."""

    def under(path: str) -> str:
        return str(root / path)

    server = config.server
    model_path = server.model_path
    if (root / model_path).exists():
        model_path = under(model_path)
    python = server.framework_python
    if Path(python).parent != Path():
        python = under(python)
    pid_dir = config.lifecycle.pid_dir
    mlperf = config.mlperf
    return replace(
        config,
        server=replace(
            server,
            base=replace(server.base, path=under(server.base.path)),
            model_path=model_path,
            framework_python=python,
        ),
        lifecycle=replace(config.lifecycle, pid_dir=None if pid_dir is None else under(pid_dir)),
        paths=replace(config.paths, run_dir=under(config.paths.run_dir), tool_cache=under(config.paths.tool_cache)),
        mlperf=None
        if mlperf is None
        else replace(
            mlperf,
            dataset=under(mlperf.dataset),
            tokenizer=under(mlperf.tokenizer),
            endpoints_dir=under(mlperf.endpoints_dir),
        ),
    )


def run_round(config: SuiteConfig, *, cancel: Cancel = _not_cancelled) -> RoundResult:
    """Run the one round ``config`` describes into its run_dir, which must be absent or empty. A relative path in
    ``config`` names a path below the caller's working directory.

    ``cancel`` is asked at every poll; a non-empty answer stops the round, reaps what it started, and is the report's
    failure detail.

    Raises:
        RunDirError: The run_dir already holds something.
    """
    config = _anchored(config, Path.cwd())
    layout = RunLayout(Path(config.paths.run_dir))
    layout.claim()
    config_sha256 = _write_config(config, layout)
    recorder = _recorder(config, layout)
    round_ = _Round(config, layout, recorder, cancel)
    if recorder is not None:
        recorder.start()
    try:
        round_.run(config_sha256)
    finally:
        power = _finish_power(recorder, round_)
        round_.clock.write(layout)
    report = round_.report(power)
    atomic_write_json(layout.report, report.to_document())
    return RoundResult(report, layout)


__all__ = ["EVAL_REQUEST_FILE", "UNVERSIONED", "RoundResult", "run_round"]
