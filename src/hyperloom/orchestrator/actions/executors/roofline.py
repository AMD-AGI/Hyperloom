# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Roofline composite ActionRunner."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from hyperloom.common.provenance import detect_kineto_backend
from hyperloom_common.timeutil import now_iso
from ...phases.machine_state import LifecycleMark, record_lifecycle_event
from ...loop.sub_agent_runner import RunnerContext
from ...state.analysis_failures import remember_roofline_failure
from hyperloom.inference_optimizer.trace.task_progress import report_progress
from hyperloom.inference_optimizer.multi_node.pd_session import (
    PdSessionError,
    drop_geak_profile,
    stage_geak_profile,
)
from ._pd_role_trace import analyze_role_traces, hot_kernels
from hyperloom.orchestrator.trace_analysis.hl_trace.digest import DEGRADING_WARNINGS
from .profile import profile_trace_path
from .serving._profile_evidence import (
    marker_hit_context,
    preflight_probe,
    reap_session_orphans,
    server_liveness_probe,
    trace_dir_inventory,
    write_capture_failure_diagnosis,
)
from ..stop_attribution import ORCHESTRATOR_CANCELLED_CLASS
from hyperloom.inference_optimizer.breakdown.recorder.event_ids import INLINE_EVENT_PARAM
from hyperloom.inference_optimizer.breakdown.recorder.roofline_event import (
    ANALYSIS_ATTEMPT_INITIAL,
    PRODUCER as _RECORDER_PRODUCER,
    PROFILE_ATTEMPT_INITIAL,
    AnalysisRunOutcome,
    ProfileRunOutcome,
    RooflineConclusion,
    RooflineRequest,
    make_roofline_recorder,
    roofline_arm,
    roofline_event_id,
)

log = logging.getLogger(__name__)

#: The session subdirectory holding, per roofline task, the PD node traces handed to GEAK.
GEAK_PROFILE_TRACE_DIR = "geak_profile_trace"
#: Task params copied into a capture-failure diagnosis. A capture failure is judged against the shape that was
#: being captured, so the diagnosis has to carry the shape rather than expect a reader to rejoin it by task id.
_CAPTURE_DIAGNOSIS_WORKLOAD_KEYS = (
    "benchmark_mode",
    "framework",
    "precision",
    "model_path",
    "tp",
    "concurrency",
    "isl",
    "osl",
    "max_model_len",
)
#: Per-source cap on the raw text kept in a capture-failure diagnosis. Generous on purpose: this file is the only
#: record of the failure, since nothing downstream re-runs the arm to reproduce it.
_CAPTURE_DIAGNOSIS_SOURCE_BYTES = 32768
_TERMINAL_PROFILE_ERRORS = frozenset(
    {
        ORCHESTRATOR_CANCELLED_CLASS,
        "primary_rank_trace_missing",
    }
)
_TERMINAL_CAPTURE_REASONS = frozenset(
    {
        "api_port_allocation_failed",
        "capture_status_missing",
        "capture_status_unreadable",
        "profiler_output_unconfigured",
    }
)


def _gpu_trace_unsupported_reason(profile_result: dict[str, Any]) -> str:
    """Why this stack can never record GPU kernels, or empty when the capture merely failed this time. Demands a
    parsed trace carrying host ops beside zero kernels, so one transient empty capture cannot condemn the session.
    """
    if not isinstance(profile_result, dict):
        return ""
    measures = ((profile_result.get("trace_validate") or {}).get("verdict") or {}).get("measures") or {}
    kernel_count = measures.get("kernel_count") if isinstance(measures, dict) else None
    if not isinstance(kernel_count, int) or kernel_count != 0:
        return ""
    health = profile_result.get("trace_health")
    if not isinstance(health, dict) or health.get("zero_ops") is not False:
        return ""
    return (
        f"the profiler recorded {kernel_count} GPU kernels beside a populated host timeline, "
        "so this stack cannot capture GPU traces at all"
    )


# seconds + ``+00:00`` (canonical helper; kept importable for callers).
_now_iso = functools.partial(now_iso, "seconds")


# trace_analyze warnings that mark its analysis degraded; kernel work still dispatches on it, labelled.
_DEGRADING_WARNING_CODES = DEGRADING_WARNINGS


def _analysis_degraded(ta_result: dict[str, Any]) -> bool:
    """Whether trace_analyze recorded a warning that marks its analysis degraded."""
    return any(
        isinstance(w, dict) and w.get("code") in _DEGRADING_WARNING_CODES
        for w in ta_result.get("trace_health_warnings") or []
    )


def _fail(
    recorder: Any,
    phase: str,
    error: str,
    sub_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Close the timeline event as failed, then build the canonical failure result.

    Every failure exit goes through this, so one added later cannot be the one that leaves the event dangling.
    """
    if recorder is not None:
        recorder.finish_failed(phase=phase, message=error)
    out: dict[str, Any] = {
        "status": "failed",
        "error_class": f"{phase}_failed",
        "error": error,
        "phase": phase,
        "executed_at_iso": _now_iso(),
    }
    if isinstance(sub_result, dict):
        out["sub_result"] = {
            k: sub_result.get(k)
            for k in (
                "status",
                "error",
                "error_class",
                "main_trace_path",
                "trace_files",
                "trace_report_path",
                "hot_kernels",
            )
            if k in sub_result
        }
    return out


def _profile_err_text(profile_result: Any) -> str:
    """Flatten a profile result's error fields into one blob for cuda-graph capture-failure detection."""
    if not isinstance(profile_result, dict):
        return ""
    parts = [str(profile_result.get(k) or "") for k in ("error", "error_class", "error_excerpt", "stderr_tail")]
    sub = profile_result.get("sub_result")
    if isinstance(sub, dict):
        parts += [str(sub.get(k) or "") for k in ("error", "error_class")]
    return "\n".join(parts)


def _profile_server_log_tail(profile_result: Any, max_bytes: int = 16384) -> str:
    """Return the tail of the newest engine ``server.log`` for a profile run."""
    if not isinstance(profile_result, dict):
        return ""
    base = profile_result.get("trace_dir") or profile_result.get("workspace")
    if not base:
        return ""
    try:
        from .benchmark_result import _find_server_logs

        logs = _find_server_logs(Path(str(base)))
        if not logs:
            return ""
        return logs[0].read_bytes()[-max_bytes:].decode("utf-8", "replace")
    except OSError:
        return ""


async def _reported(label: str, start: Callable[[], Awaitable[Any]], **fields: Any) -> Any:
    """Announce a roofline sub-step, then await it.

    Every sub-step goes through this, so a call site added later cannot silently be the one that reports nothing.
    """
    await report_progress(unit="roofline_step", label=label, status="started", **fields)
    return await start()


@dataclass(frozen=True)
class _ProfileOutcome:
    """The profile a roofline adopts: its result, trace, degraded-status warning and launch params."""

    result: dict[str, Any]
    trace_path: str
    warning: dict[str, Any] | None
    params: dict[str, Any]

    @classmethod
    def of(cls, result: dict[str, Any], params: dict[str, Any]) -> _ProfileOutcome:
        """The outcome of adopting ``result``; a non-succeeded status that still produced a trace is recovered."""
        recovered = result.get("status") != "succeeded"
        warning = {key: result.get(key) for key in ("status", "error_class", "error")} if recovered else None
        return cls(result=result, trace_path=profile_trace_path(result), warning=warning, params=params)


@dataclass(frozen=True)
class _RunEnd:
    """How one profile or analysis attempt ended, as its breakdown row records it."""

    status: str
    result: dict[str, Any] | None = None
    failure: dict[str, Any] | None = None


@dataclass(frozen=True)
class _AnalysisAttempt:
    """Which trace-analysis attempt a run is: its reported label and recorded reason."""

    label: str
    attempt_reason: str


@dataclass(frozen=True)
class _AnalysisOutcome:
    """The trace analysis a roofline concludes from: the request it ran, its result and its run index."""

    payload: dict[str, Any]
    result: dict[str, Any]
    run_index: int


@dataclass(frozen=True)
class _AnalysedProfile:
    """A profile and the successful analysis of its trace: shared state only ever records the two together."""

    profile: _ProfileOutcome
    analysis: _AnalysisOutcome


@dataclass(frozen=True)
class _ProfileArm:
    """The configuration every profile attempt of one action runs under.

    Fixed for the whole action: roofline profiles the arm it was handed. Re-booting eager after a capture crash would
    produce a trace of a configuration nobody asked to measure, and choosing a configuration is enablement's job.
    ``HYPERLOOM_PROFILE_DISABLE_CUDA_GRAPH`` stays as an operator override, read once per action.
    """

    framework: str
    env_disable_cuda_graph: str

    @classmethod
    def resolve(cls, framework: str) -> _ProfileArm:
        """Read the operator override for an action profiling ``framework``."""
        return cls(framework, os.environ.get("HYPERLOOM_PROFILE_DISABLE_CUDA_GRAPH", "").strip())

    @property
    def disable_cuda_graph(self) -> bool:
        """bool: Whether the override turns graph capture off."""
        return self.env_disable_cuda_graph.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class _Unusable:
    """Why the profile cannot be carried forward."""

    stage: str
    error_class: str
    message: str
    #: What the profile returned, when it returned a dict.
    result: dict[str, Any] | None = None
    #: The text a cuda-graph capture failure is recognised in; empty where it cannot apply.
    evidence: dict[str, str] = field(default_factory=dict)

    @property
    def failure(self) -> dict[str, str]:
        """dict: The failure block of the profile's run row."""
        return {"stage": self.stage, "error_class": self.error_class, "message": self.message}


#: What a profile that reported success can still hand back unusable, checked in order:
#: (test on the result and its trace path, stage, error class, message).
_UNUSABLE_TRACES: tuple[tuple[Callable[[dict[str, Any], str], bool], str, str, str], ...] = (
    (
        lambda result, trace: not trace,
        "profile_no_trace",
        "no_trace",
        "profile succeeded but no trace_path in result (no main_trace_path, or trace_input_ready is False)",
    ),
    (
        lambda result, trace: result.get("profile_trace_selection_reason") == "capture_only_fallback",
        "profile_capture_only",
        "capture_only",
        "profile produced only CUDA-graph capture sidecars under capture_traces/ (no annotated serving trace); "
        "the trace digest cannot use these",
    ),
    (
        lambda result, trace: bool((result.get("trace_health") or {}).get("zero_ops")),
        "profile_zero_ops",
        "zero_ops",
        "profile produced a metadata-only trace (PyTorch Profiler Op count == 0); the active capture window never "
        "overlapped execution",
    ),
)


def _raised(exc: Exception) -> _Unusable:
    """Classify a profile call that raised; only ``repr(exc)`` is there to recognise a capture failure in."""
    message = f"profile_executor raised: {exc!r}"
    return _Unusable("profile", type(exc).__name__, message, evidence={"last_error": message})


def _classify_profile(result: Any) -> _Unusable | None:
    """Classify what one profile call returned; ``None`` when its trace can be analysed."""
    if not isinstance(result, dict):
        message = f"profile_executor returned non-dict: {type(result).__name__}"
        return _Unusable("profile", "bad_return", message)
    trace_path = profile_trace_path(result)
    if result.get("status") != "succeeded":
        error = str(result.get("error") or "profile sub-step failed")
        capture_reason = str((result.get("trace_capture") or {}).get("reason") or "")
        if result.get("error_class") in _TERMINAL_PROFILE_ERRORS or capture_reason in _TERMINAL_CAPTURE_REASONS:
            # Checked before the trace is adopted: a cancelled profile can already have flushed one, and
            # analysing it would run the analysis and a re-profile inside the cancelled scope.
            return _Unusable("profile", str(result.get("error_class") or ""), error, result)
        # A duplicate stop_profile failure can arrive after a trace was already flushed successfully.
        if trace_path:
            return None
        evidence = {
            "last_error": error,
            "profile_error": _profile_err_text(result),
            "server_log_tail": _profile_server_log_tail(result),
        }
        return _Unusable("profile", str(result.get("error_class") or ""), error, result, evidence)
    for matches, stage, error_class, message in _UNUSABLE_TRACES:
        if matches(result, trace_path):
            return _Unusable(stage, error_class, message, result)
    return None


async def _end_profile_run(
    recorder: Any,
    run_index: int,
    session_dir: Path,
    arm: _ProfileArm,
    end: _RunEnd,
) -> None:
    """Row one profile attempt with the process state it left behind."""
    if recorder is None:
        return
    recorder.end_profile_run(
        run_index,
        ProfileRunOutcome(
            status=end.status,
            disable_cuda_graph=arm.disable_cuda_graph,
            profile_result=end.result,
            failure=end.failure,
            # Probed on every attempt, not only the failed ones: the run this is meant to catch is the one that reports
            # success.
            server_liveness=await asyncio.to_thread(server_liveness_probe, session_dir, recorder.task_id),
        ),
    )


async def _adopt_profile(
    recorder: Any,
    run_index: int,
    session_dir: Path,
    arm: _ProfileArm,
    profiled: _ProfileOutcome,
) -> _ProfileOutcome:
    """Row the profile whose trace the action carries forward, and adopt it."""
    result, params = profiled.result, profiled.params
    recovered = result.get("status") != "succeeded"
    if recovered:
        log.warning(
            "roofline profile returned status=%r but produced trace=%s; continuing to trace_analyze",
            result.get("status"),
            profiled.trace_path,
        )
    status = "recovered" if recovered else "succeeded"
    await _end_profile_run(recorder, run_index, session_dir, arm, _RunEnd(status, result))
    if recorder is not None:
        recorder.adopt_profile_run(run_index=run_index, profile_result=result, recovered=recovered, params=params)
    return profiled


async def _fail_on_capture(
    recorder: Any,
    task: Any,
    session_dir: Path,
    arm: _ProfileArm,
    unusable: _Unusable,
) -> dict[str, Any] | None:
    """Fail on a classified cuda-graph capture failure, leaving its evidence on disk; ``None`` when there is none.

    Roofline does not re-boot eager here: a measurement stage that edits its own configuration reports a number for
    an arm that was never requested. The split between ``instrumentation`` (the profiler collided with capture, so the arm itself is
    fine) and ``config`` (these server args cannot capture at all) decides who owns the fix, so it is recorded
    rather than acted on here.
    """
    from .benchmark_run.bringup import _classify_cuda_graph_capture_failure

    # With capture already off, a marker in the log tail says nothing about this run -- the tail can span an earlier
    # boot -- and "does not re-profile with graph capture disabled" would be nonsense to read on such a run.
    sources = unusable.evidence
    if arm.disable_cuda_graph or not sources:
        return None
    category, marker = _classify_cuda_graph_capture_failure(*sources.values())
    if not category:
        return None
    task_id = str(getattr(task, "task_id", "") or "") or "unknown"
    params = dict(task.params or {})
    diagnosis = write_capture_failure_diagnosis(
        session_dir / "diagnostics" / f"roofline_cuda_graph_capture_{task_id}.json",
        {
            "category": category,
            "matched_marker": marker,
            "task_id": task_id,
            "recorded_at_iso": _now_iso(),
            "config": {
                "framework": arm.framework,
                "disable_cuda_graph": arm.disable_cuda_graph,
                "env_disable_cuda_graph": arm.env_disable_cuda_graph,
                "extra_server_args": params.get("extra_server_args"),
                "workload": {k: params.get(k) for k in _CAPTURE_DIAGNOSIS_WORKLOAD_KEYS if k in params},
            },
            "marker_hits": marker_hit_context(sources, marker),
            "sources": {k: v[-_CAPTURE_DIAGNOSIS_SOURCE_BYTES:] for k, v in sources.items() if v},
            "trace_dir": await asyncio.to_thread(trace_dir_inventory, unusable.result),
        },
    )
    message = (
        f"cuda-graph capture failed ({category}-rooted; marker={marker!r}); roofline profiles the configuration it "
        f"was given and does not re-profile with graph capture disabled. Evidence: {diagnosis or '<unwritten>'}"
    )
    log.warning("roofline: %s", message)
    return _fail(recorder, f"profile_cuda_graph_capture_{category}", message, unusable.result)


def _end_analysis_run(recorder: Any, run_index: int, payload: dict[str, Any], end: _RunEnd) -> None:
    """Row one trace-analysis attempt against the request it ran."""
    if recorder is not None:
        recorder.end_analysis_run(
            run_index,
            AnalysisRunOutcome(
                status=end.status,
                trace_input=str(payload["trace_input"]),
                ta_result=end.result,
                failure=end.failure,
            ),
        )


async def _preflight(recorder: Any, session_dir: Path) -> None:
    """Reap this session's orphaned servers, then record the conditions the action is about to profile under.

    An explore variant boots its server with ``cleanup=false`` to keep it hot and tears it down in a ``finally`` --
    which never runs if the driver process dies.
    """
    reaped = await reap_session_orphans(session_dir)
    if reaped:
        log.warning("roofline: preflight reaped %d orphaned server pid(s) before profiling: %s", len(reaped), reaped)
    if recorder is not None:
        recorder.record_preflight(
            await asyncio.to_thread(preflight_probe, session_dir, recorder.task_id, reaped=reaped)
        )


def _analysis_payload(task_params: dict[str, Any], *, trace_path: str) -> dict[str, Any]:
    """Build the trace_analyze request for the adopted trace.

    The arm is named explicitly so neither the snapshot's ceiling precision nor the recorded workload relies on a
    transient current_best inference. The PRELUDE roofline keeps the default report file and every later one writes a
    rolling file, so the baseline snapshot is never overwritten.
    """
    reason = str(task_params.get("reason") or "")
    payload: dict[str, Any] = {"trace_input": str(trace_path)}
    if task_params.get("workspace_path") not in (None, ""):
        payload["workspace_path"] = task_params["workspace_path"]
    payload["roofline_arm"] = roofline_arm(reason)
    if reason != "prelude_initial":
        payload["roofline_output_name"] = "kernel_roofline_current.json"
    return payload


def _pd_main_role(profiled: _ProfileOutcome) -> str:
    """The PD role whose trace the profile adopted as its main trace, or '' outside a PD cluster."""
    role_traces = profiled.result.get("role_traces")
    if not isinstance(role_traces, dict):
        return ""
    return next((role for role, path in role_traces.items() if path and path == profiled.trace_path), "")


def _pd_node_traces(profile_result: dict[str, Any]) -> dict[str, list[str]]:
    """The per-role node traces of a PD profile with decode nodes and two or more nodes in all; empty for any other."""
    node_traces = profile_result.get("role_node_traces")
    if not isinstance(node_traces, dict) or not node_traces.get("decode"):
        return {}
    return node_traces if sum(len(paths or []) for paths in node_traces.values()) >= 2 else {}


def _hand_pd_profile_to_geak(root: Path, profile_result: dict[str, Any], steady_state_trace: str) -> None:
    """Name a PD profile's node traces in the multi-node state under ``root``, with the trace the digest read; a profile
    of any other shape drops the profile an earlier roofline named, so GEAK finds a profile on its own."""
    role_node_traces = _pd_node_traces(profile_result)
    try:
        if role_node_traces:
            stage_geak_profile(role_node_traces, steady_state_trace, root)
            return
    except PdSessionError as exc:
        log.warning("roofline: the PD profile is not handed to GEAK: %s", exc)
    try:
        drop_geak_profile()
    except PdSessionError as exc:
        log.warning("roofline: an earlier PD profile stays handed to GEAK: %s", exc)


def _flag_attribution_degraded(ta_result: dict[str, Any], profile_result: dict[str, Any]) -> bool:
    """Warn on an ok analysis whose zero hot kernels are an attribution artifact; return whether it is one.

    Zero hot kernels on a trace whose health says per-kernel attribution degraded means cuda-graph capture folded
    per-kernel time into hipGraphLaunch wrappers.
    """
    trace_health = profile_result.get("trace_health") or {}
    if hot_kernels(ta_result) or not trace_health.get("per_kernel_attribution_degraded"):
        return False
    warning = {
        "code": "cuda_graph_attribution_degraded",
        "severity": "warning",
        "message": (
            "trace_analyze returned 0 hot kernels: the profile trace "
            "has no execute_*/user_annotation events, so per-kernel "
            "device time is folded into hipGraphLaunch wrappers under "
            "cuda-graph capture (#431). Re-profile without capture (append "
            "--disable-decode-cuda-graph --disable-prefill-cuda-graph to EXTRA_SGLANG_ARGS, or "
            "--compilation-config.cudagraph_mode NONE to EXTRA_VLLM_ARGS) so "
            "per-step annotations fire, or enable a capture-fold fallback over capture_traces/."
        ),
        "capture_traces_present": bool(trace_health.get("capture_traces_present")),
    }
    ta_result["trace_health_warnings"] = [*(ta_result.get("trace_health_warnings") or []), warning]
    return True


class RooflineExecutor:
    """Production composite ActionRunner."""

    def __init__(self, *, shared_state: Any):
        """Initialize the executor with a required SharedState reference."""
        if shared_state is None:
            raise ValueError(
                "RooflineExecutor requires a SharedState reference; "
                "construct RooflineExecutor(shared_state=...) from cli._register_executors"
            )
        self.shared_state = shared_state

    async def __call__(self, ctx: RunnerContext) -> dict[str, Any]:
        """Run the roofline action, closing its timeline event either way."""
        from hyperloom.inference_optimizer.session.session_binding import named_session_scope

        with named_session_scope(ctx.extra["session_dir"]):
            return await self._run_recorded(ctx)

    async def _run_recorded(self, ctx: RunnerContext) -> dict[str, Any]:
        """Open the event, run the action, and close the event either way."""
        params = ctx.task.params or {}
        recorder = make_roofline_recorder(
            self._resolve_sink(ctx),
            RooflineRequest(
                task_id=str(getattr(ctx.task, "task_id", "") or ""),
                task_kind=str(getattr(ctx.task, "kind", "") or ""),
                reason=str(params.get("reason") or ""),
                framework=self._resolve_framework(ctx),
                params=params,
            ),
            owns_event=not str(params.get(INLINE_EVENT_PARAM) or ""),
        )
        try:
            result = await self._execute(ctx, recorder=recorder)
        except BaseException as exc:
            if recorder is not None:
                recorder.finish_crashed(exc)
            raise
        remember_roofline_failure(self.shared_state, params, result)
        return result

    def _resolve_sink(self, ctx: RunnerContext) -> Any:
        """Decide which event this run's rows belong to."""
        from hyperloom.inference_optimizer.breakdown.recorder.event_sink import EventSink
        from hyperloom.inference_optimizer.session.session_binding import session_is_bound

        params = ctx.task.params or {}
        if not session_is_bound():
            log.warning(
                "roofline timeline: no session bound; this action's whole event will be "
                "missing from the breakdown. The coordinator binds at startup, so this "
                "means either that never happened or the context did not name a session"
            )
            return None
        inline = str(params.get(INLINE_EVENT_PARAM) or "")
        event = inline or roofline_event_id(
            str(getattr(self.shared_state, "phase", "") or "unphased"),
            int(getattr(self.shared_state, "macro_cycle", 0) or 0),
        )
        return EventSink(event, producer=_RECORDER_PRODUCER)

    async def _execute(self, ctx: RunnerContext, *, recorder: Any) -> dict[str, Any]:
        """Run the roofline action for the given context."""
        session_dir = Path(ctx.extra["session_dir"])
        started = time.monotonic()
        self._record_lifecycle(session_dir, status="START", detail="auto-roofline: profile + trace digest")
        arm = _ProfileArm.resolve(self._resolve_framework(ctx))
        if recorder is not None:
            recorder.begin()
        await _preflight(recorder, session_dir)

        profiled = await self._profile_until_usable(ctx, recorder, arm)
        if not isinstance(profiled, _ProfileOutcome):
            return profiled
        self._record_profile_findings(profiled)
        payload = _analysis_payload(ctx.task.params or {}, trace_path=profiled.trace_path)
        main_role = _pd_main_role(profiled)

        analysis = await self._analyze(ctx, recorder, payload)
        if not isinstance(analysis, _AnalysisOutcome):
            return analysis
        if main_role:
            await self._record_role_analyses(ctx, profiled, main_role, analysis)
        attribution_degraded = _flag_attribution_degraded(analysis.result, profiled.result)
        analysed = _AnalysedProfile(profiled, analysis)
        return self._conclude(ctx, recorder, analysed, attribution_degraded=attribution_degraded, started=started)

    async def _record_role_analyses(
        self,
        ctx: RunnerContext,
        profiled: _ProfileOutcome,
        main_role: str,
        analysis: _AnalysisOutcome,
    ) -> None:
        """Analyse the PD roles other than ``main_role`` and record every role's summary on ``last_trace_analyze_by_role``."""
        self.shared_state.last_trace_analyze_by_role = await analyze_role_traces(
            profiled.result["role_traces"],
            session_dir=Path(ctx.extra["session_dir"]),
            known={main_role: analysis.result},
        )

    async def _profile_until_usable(
        self, ctx: RunnerContext, recorder: Any, arm: _ProfileArm
    ) -> _ProfileOutcome | dict[str, Any]:
        """Profile once and adopt its trace, or return the failure result.

        A failed profile is not re-run: the same configuration fails the same way, and the session degrades instead.
        """
        from .profile import PROFILE_TRACE_NOT_SHARED, profile_executor

        session_dir = Path(ctx.extra["session_dir"])
        run = recorder.begin_profile_run(attempt_reason=PROFILE_ATTEMPT_INITIAL) if recorder is not None else 0
        profile_ctx = self._wrap_profile_ctx(ctx, disable_cuda_graph=arm.disable_cuda_graph, framework=arm.framework)
        returned: Any = None
        try:
            returned = await _reported("profile", lambda: profile_executor(profile_ctx))
        except Exception as exc:  # isolation boundary: one profile sub-executor run
            log.warning("roofline: profile_executor raised", exc_info=True)
            unusable = _raised(exc)
        else:
            unusable = _classify_profile(returned)
        if unusable is None:
            return await _adopt_profile(
                recorder, run, session_dir, arm, _ProfileOutcome.of(returned, dict(profile_ctx.task.params or {}))
            )
        log.warning("roofline profile failed (%s): %s", unusable.error_class, unusable.message)
        if unusable.error_class == PROFILE_TRACE_NOT_SHARED and not self.shared_state.gpu_trace_unsupported_reason:
            self.shared_state.gpu_trace_unsupported_reason = unusable.message
        await _end_profile_run(recorder, run, session_dir, arm, _RunEnd("failed", unusable.result, unusable.failure))
        captured = await _fail_on_capture(recorder, ctx.task, session_dir, arm, unusable)
        if captured is not None:
            return captured
        return _fail(recorder, unusable.stage, unusable.message, returned)

    def _record_profile_findings(self, profiled: _ProfileOutcome) -> None:
        """Record what the profile shows regardless of its analysis: Kineto backend, stack verdict, rewrite evidence."""
        from .framework_change._framework_rewrite_evidence import promote_evidence_path

        state = self.shared_state
        backend = detect_kineto_backend(profiled.trace_path)
        if backend:
            fingerprint = dict(state.stack_fingerprint_meta or {})
            if fingerprint.get("kineto_backend") != backend:
                fingerprint["kineto_backend"] = backend
                state.stack_fingerprint_meta = fingerprint
        unsupported = "" if state.gpu_trace_unsupported_reason else _gpu_trace_unsupported_reason(profiled.result)
        if unsupported:
            if backend:
                unsupported = f"{unsupported} (Kineto backend: {backend})"
            state.gpu_trace_unsupported_reason = unsupported
            log.error(
                "roofline: %s; automatic profile/roofline enqueues will be suppressed (stack=%s)",
                unsupported,
                state.stack_fingerprint_meta or "(unknown)",
            )
        # The host-side rewrite evidence is what the framework specialist is given instead of guessing landing points
        # from source.
        evidence_path = promote_evidence_path(state, profiled.result)
        if evidence_path:
            log.info(
                "roofline: promoted host-side rewrite evidence (%s candidate(s)) -> %s",
                profiled.result.get("framework_rewrite_candidate_count"),
                evidence_path,
            )

    async def _analyze(
        self, ctx: RunnerContext, recorder: Any, payload: dict[str, Any]
    ) -> _AnalysisOutcome | dict[str, Any]:
        """Analyse the adopted trace; return the analysis the action concludes from, or the failure result."""
        analysis = await self._trace_analyze_once(
            ctx, recorder, payload, _AnalysisAttempt("trace_analyze", ANALYSIS_ATTEMPT_INITIAL)
        )
        if isinstance(analysis, _AnalysisOutcome) and analysis.result.get("status") != "ok":
            error = str(analysis.result.get("error") or "trace_analyze sub-step failed")
            return _fail(recorder, "trace_analyze", error, analysis.result)
        return analysis

    async def _trace_analyze_once(
        self,
        ctx: RunnerContext,
        recorder: Any,
        payload: dict[str, Any],
        attempt: _AnalysisAttempt,
    ) -> _AnalysisOutcome | dict[str, Any]:
        """Run and row one trace analysis; return it, or the failure result when the handler produced no result."""
        from .trace_analyze import trace_analyze_handler

        session_dir = Path(ctx.extra["session_dir"])
        run_index = recorder.begin_analysis_run(attempt_reason=attempt.attempt_reason) if recorder is not None else 0
        try:
            result = await _reported(attempt.label, lambda: trace_analyze_handler(payload, session_dir=session_dir))
        except Exception as exc:  # isolation boundary: one trace analysis run
            log.warning("roofline: trace_analyze_handler raised", exc_info=True)
            error_class, message = type(exc).__name__, f"trace_analyze_handler raised: {exc!r}"
        else:
            if isinstance(result, dict):
                ok = result.get("status") == "ok"
                failure = {
                    "stage": "trace_analyze",
                    "error_class": str(result.get("error_class") or ""),
                    "message": str(result.get("error") or "trace_analyze sub-step failed"),
                }
                end = _RunEnd("succeeded" if ok else "failed", result, None if ok else failure)
                _end_analysis_run(recorder, run_index, payload, end)
                return _AnalysisOutcome(payload=payload, result=result, run_index=run_index)
            error_class = "bad_return"
            message = f"trace_analyze_handler returned non-dict: {type(result).__name__}"
        log.error("roofline: %s", message)
        failure = {"stage": "trace_analyze", "error_class": error_class, "message": message}
        _end_analysis_run(recorder, run_index, payload, _RunEnd("failed", failure=failure))
        return _fail(recorder, "trace_analyze", message)

    def _conclude(
        self,
        ctx: RunnerContext,
        recorder: Any,
        analysed: _AnalysedProfile,
        *,
        attribution_degraded: bool,
        started: float,
    ) -> dict[str, Any]:
        """Record the concluded pair, close the event and build the result; ``recovered`` if the trace was salvaged."""
        profile, analysis = analysed.profile, analysed.analysis
        status = "succeeded" if profile.warning is None else "recovered"
        trace_path = str(analysis.payload["trace_input"])
        hot = hot_kernels(analysis.result)
        analysis_degraded = _analysis_degraded(analysis.result)
        self.shared_state.last_profile_trace = trace_path
        self.shared_state.last_profile_launch_evidence_path = str(profile.result.get("launch_evidence_path") or "")
        self.shared_state.last_profile_status = status
        self.shared_state.record_profile_workload(profile.params, arm=analysis.payload["roofline_arm"])
        self.shared_state.record_trace_analyze(analysis.payload, analysis.result)
        cached = self.shared_state.last_trace_analyze or {}
        _hand_pd_profile_to_geak(
            Path(ctx.extra["session_dir"]) / GEAK_PROFILE_TRACE_DIR / ctx.task.task_id,
            profile.result,
            str(cached.get("steady_state_trace") or ""),
        )
        if recorder is not None:
            recorder.adopt_analysis_run(run_index=analysis.run_index, ta_result=analysis.result, trace_input=trace_path)
        self._record_lifecycle(
            Path(ctx.extra["session_dir"]),
            status="END",
            artifacts={
                "trace_input": trace_path,
                "analysis_md_path": str(cached.get("analysis_md_path") or ""),
                "candidates_path": str(cached.get("candidates_path") or ""),
                "kernel_roofline_path": str(cached.get("kernel_roofline_path") or ""),
            },
            detail=f"hot_kernels={len(hot)}",
            duration_s=time.monotonic() - started,
        )
        result = {
            "status": status,
            "executed_at_iso": _now_iso(),
            "snapshot_id": cached.get("roofline_snapshot_id"),
            "last_profile_trace": trace_path,
            "steady_state_trace": cached.get("steady_state_trace", ""),
            "analysis_md_path": cached.get("analysis_md_path", ""),
            "kernel_roofline_path": cached.get("kernel_roofline_path", ""),
            "profile_workspace": profile.result.get("workspace"),
            # True when trace_analyze produced 0 hot kernels because cuda-graph folding stripped per-kernel
            # attribution.
            "kernel_attribution_degraded": attribution_degraded,
            "degraded": attribution_degraded or analysis_degraded,
            **({"profile_warning": profile.warning} if profile.warning is not None else {}),
        }
        if recorder is not None:
            snapshots = self.shared_state.roofline_snapshots
            recorder.finish_succeeded(
                RooflineConclusion(
                    snapshot_id=cached.get("roofline_snapshot_id"),
                    hot_kernel_count=len(hot),
                    kernel_attribution_degraded=attribution_degraded,
                    analysis_degraded=analysis_degraded,
                    cached=cached,
                    trace_path=trace_path,
                    # The snapshot this run just appended. Read here rather than in the recorder because the history is
                    # capped and later runs evict entries, so the numbers have to be taken while this run is the latest.
                    snapshot=snapshots[-1] if isinstance(snapshots, list) and snapshots else None,
                )
            )
        return result

    def _record_lifecycle(self, session_dir: Path, **event: Any) -> None:
        """Emit a roofline lifecycle event and persist state.

        The auto-roofline path bypasses Coordinator._handle_request, so the action emits its own START / END pair.
        """
        try:
            record_lifecycle_event(self.shared_state, LifecycleMark(step="roofline", **event))
            if session_dir.name and session_dir.is_dir() and (session_dir / "state.json").exists():
                self.shared_state.save(session_dir)
        except OSError:
            log.debug("roofline: lifecycle %s emit failed", event.get("status"), exc_info=True)

    # Helpers (instance methods so tests can subclass / monkeypatch)
    def _resolve_framework(self, ctx: RunnerContext) -> str:
        """Resolve the active framework: task params > FRAMEWORK env > shared_state.framework."""
        params = ctx.task.params or {}
        fw = str(params.get("framework") or "").strip()
        if fw:
            return fw
        fw = os.environ.get("FRAMEWORK", "").strip()
        if fw:
            return fw
        return str(getattr(self.shared_state, "framework", "") or "").strip()

    @staticmethod
    def _wrap_profile_ctx(
        parent_ctx: RunnerContext,
        *,
        disable_cuda_graph: bool = False,
        framework: str = "",
    ) -> RunnerContext:
        """Construct a child RunnerContext for profile_executor."""
        from ...state.task_registry import Task

        parent_task = parent_ctx.task
        params = dict(parent_task.params or {})
        if disable_cuda_graph:
            from .benchmark_run.bringup import _with_cuda_graph_disabled

            params["base_extra_args"] = _with_cuda_graph_disabled(
                str(params.get("base_extra_args") or ""),
                framework or str(params.get("framework") or ""),
            )
        sub_task = Task(
            task_id=f"{parent_task.task_id}-profile",
            kind="profile",
            state="running",
            params=params,
            idempotency_key=f"{parent_task.idempotency_key}-profile",
            requires_lanes=list(parent_task.requires_lanes or []),
            lease_ttl_sec=parent_task.lease_ttl_sec,
        )
        return RunnerContext(task=sub_task, lease=parent_ctx.lease, extra=dict(parent_ctx.extra or {}))


__all__ = [
    "RooflineExecutor",
]
