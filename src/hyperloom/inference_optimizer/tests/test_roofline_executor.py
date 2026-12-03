# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Roofline-v2 N2b: real RooflineExecutor orchestration tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hyperloom.orchestrator.actions.executors import roofline as roofline_mod
from hyperloom.orchestrator.actions.executors.profile import PROFILE_TRACE_NOT_SHARED, profile_trace_path
from hyperloom.orchestrator.actions.executors.roofline import (
    RooflineExecutor,
    _gpu_trace_unsupported_reason,
)
from hyperloom.inference_optimizer.trace.task_progress import progress_scope
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
from hyperloom.orchestrator.state.task_registry import Task


def _ctx(tmp_path: Path | None = None) -> RunnerContext:
    task = Task(
        task_id="t-roofline-1",
        kind="roofline",
        state="running",
        params={"base_extra_args": "--mem-fraction-static=0.92"},
        idempotency_key="roofline:t-1",
        requires_lanes=["profile_lane"],
    )
    extra = {}
    if tmp_path is not None:
        extra["session_dir"] = str(tmp_path)
    return RunnerContext(task=task, lease=None, extra=extra)


def _state() -> SharedState:
    s = SharedState()
    s.baseline_tput = 100.0
    return s


def _profile_success(trace_path: str = "/tmp/trace.json.gz") -> dict:
    return {
        "status": "succeeded",
        "main_trace_path": trace_path,
        "workspace": "/tmp/workspace",
        "output_throughput": 110.0,
    }


def _trace_analyze_success(*, snapshot_id_in_state: int = 1) -> dict:
    """`trace_analyze_handler` success result shape."""
    return {
        "status": "ok",
        "candidates_path": "/tmp/kc.json",
        "trace_report_path": "/tmp/analysis.md",
        "artifact_paths": {
            "tracelens_steady_state_trace": "/tmp/mixed_steady_state.trace.json.gz",
        },
        "hot_kernels": [],
        "trace_health_warnings": [],
    }


def _patch_subs(profile_result, ta_result):
    """Return patches for both sub-step callables."""

    async def fake_profile(ctx):
        if isinstance(profile_result, Exception):
            raise profile_result
        return profile_result

    async def fake_ta(payload, *, session_dir):
        if isinstance(ta_result, Exception):
            raise ta_result
        return ta_result

    return patch(
        "hyperloom.orchestrator.actions.executors.profile.profile_executor",
        new=fake_profile,
    ), patch(
        "hyperloom.orchestrator.actions.executors.trace_analyze.trace_analyze_handler",
        new=fake_ta,
    )


@pytest.mark.asyncio
async def test_happy_path_promotes_profile_and_caches_trace_analyze(tmp_path):
    state = _state()
    state.cumulative_gain_validated = 2.5
    ctx = _ctx(tmp_path)

    md = tmp_path / "analysis.md"
    md.write_text("# Executive Summary\nCompute 51%, Idle 48%\n", encoding="utf-8")
    ta = _trace_analyze_success()
    ta["trace_report_path"] = str(md)
    ta["kernel_roofline_path"] = "/tmp/reports/kernel_roofline.json"

    p1, p2 = _patch_subs(_profile_success("/tmp/trace.gz"), ta)
    executor = RooflineExecutor(shared_state=state)
    with p1, p2:
        result = await executor(ctx)

    assert result["status"] == "succeeded"
    assert result["snapshot_id"] == 1
    assert result["last_profile_trace"] == "/tmp/trace.gz"
    assert result["analysis_md_path"] == str(md)
    assert result["kernel_roofline_path"] == "/tmp/reports/kernel_roofline.json"
    assert result["profile_workspace"] == "/tmp/workspace"
    assert "executed_at_iso" in result

    assert state.last_profile_trace == "/tmp/trace.gz"
    assert state.last_profile_status == "succeeded"
    assert state.last_profile_args == "--mem-fraction-static=0.92"
    assert state.last_profile_workload == state.profile_workload_context(ctx.task.params)
    assert state.last_trace_analyze["trace_input"] == state.last_profile_trace
    assert state.last_trace_analyze["steady_state_trace"] == ("/tmp/mixed_steady_state.trace.json.gz")
    assert result["steady_state_trace"] == "/tmp/mixed_steady_state.trace.json.gz"
    cached = state.last_trace_analyze
    assert cached["analysis_md_path"] == str(md)
    assert cached["kernel_roofline_path"] == "/tmp/reports/kernel_roofline.json"
    assert cached["has_analysis_md"] is True
    assert cached["roofline_snapshot_id"] == 1
    assert cached["roofline_baseline_gain_at_snapshot"] == 2.5


@pytest.mark.asyncio
@pytest.mark.parametrize("previous", [0.0, 1500.0])
async def test_a_finished_roofline_keeps_the_slowest_runtime(tmp_path, previous):
    """CLOSE sizes its own roofline from this."""
    state = _state()
    state.roofline_runtime_sec = previous
    p1, p2 = _patch_subs(_profile_success("/tmp/trace.gz"), _trace_analyze_success())
    with p1, p2:
        result = await RooflineExecutor(shared_state=state)(_ctx(tmp_path))

    assert result["status"] == "succeeded"
    if previous:
        assert state.roofline_runtime_sec == previous
    else:
        assert 0.0 < state.roofline_runtime_sec < 60.0


@pytest.mark.asyncio
async def test_cuda_graph_capture_failure_is_reported_not_retried_eager(tmp_path, monkeypatch):
    """A capture failure ends the action with its classification; roofline never re-boots the arm eager.

    Re-booting eager would publish a trace of a configuration nobody asked to measure, so the whole outcome is
    the classified failure plus enough evidence on disk to decide the fix offline.
    """
    state = _state()
    state.framework = "vllm"
    ctx = _ctx(tmp_path)
    calls = 0

    async def fake_profile(profile_ctx):
        nonlocal calls
        calls += 1
        return {
            "status": "failed",
            "error": "Capture cuda graph failed",
        }

    monkeypatch.setattr(
        "hyperloom.orchestrator.actions.executors.profile.profile_executor",
        fake_profile,
    )

    result = await RooflineExecutor(shared_state=state)(ctx)

    assert result["status"] == "failed"
    assert result["error_class"] == "profile_cuda_graph_capture_config_failed"
    assert calls == 1
    assert not state.last_profile_workload

    evidence = tmp_path / "diagnostics" / "roofline_cuda_graph_capture_t-roofline-1.json"
    # The message has to name the evidence: a failure nobody can act on offline is the thing being removed here.
    assert str(evidence) in result["error"]
    diagnosis = json.loads(evidence.read_text(encoding="utf-8"))
    assert diagnosis["category"] == "config"
    assert diagnosis["matched_marker"] == "capture cuda graph failed"
    assert diagnosis["config"]["disable_cuda_graph"] is False
    assert diagnosis["config"]["framework"] == "vllm"
    assert "Capture cuda graph failed" in diagnosis["sources"]["last_error"]
    assert diagnosis["marker_hits"][0]["source"] == "last_error"
    assert diagnosis["marker_hits"][0]["line_no"] == 1


@pytest.mark.asyncio
async def test_unshared_trace_dir_stops_later_automatic_profiles(tmp_path):
    state = _state()
    unshared = {
        "status": "failed",
        "error_class": PROFILE_TRACE_NOT_SHARED,
        "error": "multi-node profile trace dir /t is not shared with the engine pods: decode pod 10.0.0.2: ssh failed",
    }

    p1, p2 = _patch_subs(unshared, AssertionError("trace_analyze must not run without trace"))
    executor = RooflineExecutor(shared_state=state)
    with p1, p2:
        result = await executor(_ctx(tmp_path))

    assert result["status"] == "failed"
    assert state.gpu_trace_unsupported_reason == unshared["error"]


def _selfcert_result(kernel_count: int, *, zero_ops: bool) -> dict:
    """A profile result carrying only the two fields the stack-capability verdict reads."""
    return {
        "status": "succeeded",
        "trace_validate": {"verdict": {"measures": {"kernel_count": kernel_count}}},
        "trace_health": {"zero_ops": zero_ops},
    }


@pytest.mark.parametrize(
    "profile_result",
    [
        pytest.param(_selfcert_result(0, zero_ops=True), id="empty-window"),
        pytest.param(_selfcert_result(91, zero_ops=False), id="kernels-present"),
        pytest.param({"status": "succeeded"}, id="no-certificate"),
        pytest.param(
            {"status": "succeeded", "trace_validate": {"verdict": {"measures": {"kernel_count": 0}}}},
            id="no-trace-health",
        ),
        pytest.param(
            {
                "status": "succeeded",
                "trace_validate": {"verdict": {"measures": {"kernel_count": None}}},
                "trace_health": {"zero_ops": False},
            },
            id="kernel-count-unmeasured",
        ),
    ],
)
def test_a_transient_capture_failure_is_never_a_stack_verdict(profile_result):
    """Only a parsed trace with host ops and zero kernels condemns the stack; anything less must stay retryable,
    because condemning it wrongly gives up kernel attribution for the rest of the session.
    """
    assert _gpu_trace_unsupported_reason(profile_result) == ""


def _trace_reporting_backend(path: Path, backend_line: str) -> str:
    """A gzipped trace whose top-level metadata names the Kineto backend, as PyTorch writes it."""
    import gzip as _gzip

    body = '{\n  "schemaVersion": 1,\n' + backend_line + '  "traceEvents": [\n    {"cat": "kernel"}\n  ]\n}\n'
    with _gzip.open(path, "wb") as handle:
        handle.write(body.encode("utf-8"))
    return str(path)


_NO_STEADY_STATE = {
    "status": "failed",
    "error_class": "trace_split_no_steady_state",
    "error": "no steady-state window in the trace",
}


@pytest.mark.asyncio
async def test_a_failed_analysis_still_records_what_the_profile_itself_showed(tmp_path):
    """The stack verdict, the Kineto backend and the host-side rewrite evidence do not depend on the analysis.

    The verdict in particular is what stops futile re-enqueues, and a zero-kernel trace is exactly the one whose
    analysis fails.
    """
    state = _state()
    trace = _trace_reporting_backend(tmp_path / "r.trace.json.gz", '  "rocprofiler-sdk_version": 1.3,\n')
    profile = _profile_success(trace)
    profile["trace_validate"] = {"verdict": {"measures": {"kernel_count": 0}}}
    profile["trace_health"] = {"zero_ops": False}
    profile["framework_rewrite_evidence"] = str(tmp_path / "framework_rewrite_evidence.json")
    profile["framework_rewrite_evidence_status"] = "ok"

    p1, p2 = _patch_subs(profile, _NO_STEADY_STATE)
    with p1, p2:
        result = await RooflineExecutor(shared_state=state)(_ctx(tmp_path))

    assert result["status"] == "failed"
    assert state.gpu_trace_unsupported_reason.endswith("(Kineto backend: rocprofiler-sdk 1.3)")
    assert state.stack_fingerprint_meta["kineto_backend"] == "rocprofiler-sdk 1.3"
    assert state.last_framework_rewrite_evidence == str(tmp_path / "framework_rewrite_evidence.json")
    assert state.last_framework_rewrite_evidence_status == "ok"
    assert state.last_profile_trace == ""
    assert state.last_profile_status == ""


def test_profile_trace_path_prefers_main_trace_path():
    r = {
        "main_trace_path": "/main.gz",
        "trace_files": ["/alt-0.gz", "/alt-1.gz"],
    }
    assert profile_trace_path(r) == "/main.gz"


@pytest.mark.parametrize(
    "profile_result",
    [
        pytest.param(
            {"trace_input_ready": False, "main_trace_path": "/merged.gz", "trace_files": ["/merged.gz"]},
            id="explicitly-unready",
        ),
        pytest.param({}, id="nothing-named"),
    ],
)
def test_profile_trace_path_is_empty_without_a_ready_trace(profile_result):
    assert profile_trace_path(profile_result) == ""


def test_profile_trace_path_handles_non_dict():
    assert profile_trace_path(None) == ""
    assert profile_trace_path("garbage") == ""


def test_roofline_executor_requires_shared_state():
    with pytest.raises(ValueError, match="requires a SharedState"):
        RooflineExecutor(shared_state=None)


# N10: Coordinator persists roofline executor SharedState mutations to state.json.
import json

from hyperloom.inference_optimizer.session.paths import make_session_dir


@pytest.fixture
def session_dir(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    return make_session_dir()


# N26: RooflineExecutor auto-retries trace_analyze on steady_state_chunk_{empty,missing} with an alternate mode.
from hyperloom.orchestrator.actions.executors.roofline import (
    _extract_steady_state_retry_mode,
)


def _n26_ctx(tmp_path: Path) -> RunnerContext:
    task = Task(
        task_id="t-n26-1",
        kind="roofline",
        state="running",
        params={"base_extra_args": ""},
        idempotency_key="roofline:n26-1",
        requires_lanes=["profile_lane"],
    )
    return RunnerContext(task=task, lease=None, extra={"session_dir": str(tmp_path)})


def _profile_ok(trace: str = "/tmp/t.gz") -> dict:
    return {
        "status": "succeeded",
        "main_trace_path": trace,
        "workspace": "/tmp/wsp",
        "output_throughput": 50.0,
    }


def _ta_empty_chunk_failure(
    *,
    requested: str = "mixed",
    non_empty: list[str] | None = None,
) -> dict:
    return {
        "status": "failed",
        "error": (
            f"RuntimeError: steady_state_chunk_low_quality: requested "
            f"--steady-state-mode={requested} but the selected chunk has "
            "zero GPU events"
        ),
        "trace_health_warnings": [
            {
                "code": "steady_state_chunk_low_quality",
                "severity": "blocking",
                "requested_mode": requested,
                "selected_chunk": f"/tmp/{requested}.json.gz",
                "num_gpu_events": 0,
                "gpu_busy_duration": 0.0,
                "non_empty_modes": list(non_empty if non_empty is not None else []),
                "remediation": "Re-issue with one of non_empty_modes.",
                "message": "stub",
            },
        ],
    }


def _ta_ok(*, report_md: Path) -> dict:
    return {
        "status": "ok",
        "candidates_path": "/tmp/kc.json",
        "trace_report_path": str(report_md),
        "hot_kernels": [],
        "trace_health_warnings": [],
    }


def _run_roofline_captured_payload(tmp_path, *, reason: str) -> dict:
    """Run RooflineExecutor with stubbed profile/trace_analyze; return the payload passed to record_trace_analyze."""
    import asyncio

    md = tmp_path / "analysis.md"
    md.write_text("# Executive Summary\nbody\n", encoding="utf-8")
    captured: dict[str, object] = {}

    async def fake_profile(ctx):
        return _profile_ok()

    async def fake_ta(payload, *, session_dir):
        return _ta_ok(report_md=md)

    state = _state()
    orig_record = state.record_trace_analyze

    def record_spy(payload, result):
        captured["payload"] = dict(payload)
        return orig_record(payload, result)

    state.record_trace_analyze = record_spy  # type: ignore[assignment]

    task = Task(
        task_id=f"t-{reason}-1",
        kind="roofline",
        state="running",
        params={"base_extra_args": "", "reason": reason},
        idempotency_key=f"roofline:{reason}-1",
        requires_lanes=["profile_lane"],
    )
    ctx = RunnerContext(
        task=task,
        lease=None,
        extra={"session_dir": str(tmp_path)},
    )

    executor = RooflineExecutor(shared_state=state)
    with (
        patch(
            "hyperloom.orchestrator.actions.executors.profile.profile_executor",
            new=fake_profile,
        ),
        patch(
            "hyperloom.orchestrator.actions.executors.trace_analyze.trace_analyze_handler",
            new=fake_ta,
        ),
    ):
        result = asyncio.run(executor(ctx))

    assert result["status"] == "succeeded"
    return captured["payload"]  # type: ignore[return-value]


def test_prelude_roofline_records_baseline_arm(tmp_path):
    """A prelude_initial roofline tags trace_analyze payload roofline_arm=baseline."""
    payload = _run_roofline_captured_payload(tmp_path, reason="prelude_initial")
    assert payload.get("roofline_arm") == "baseline"


def test_extract_returns_none_for_empty_result():
    assert _extract_steady_state_retry_mode({}) is None
    assert _extract_steady_state_retry_mode({"status": "ok"}) is None
    assert (
        _extract_steady_state_retry_mode(  # type: ignore[arg-type]
            None
        )
        is None
    )


def _n26_patch_subs(profile_result, ta_results, *, on_ta_call=None):
    ta_calls = {"n": 0, "payloads": []}

    async def fake_profile(ctx):
        return profile_result

    async def fake_ta(payload, *, session_dir):
        idx = ta_calls["n"]
        ta_calls["payloads"].append(dict(payload))
        ta_calls["n"] += 1
        if on_ta_call is not None:
            on_ta_call()
        if idx >= len(ta_results):
            return ta_results[-1]
        return ta_results[idx]

    return (
        patch(
            "hyperloom.orchestrator.actions.executors.profile.profile_executor",
            new=fake_profile,
        ),
        patch(
            "hyperloom.orchestrator.actions.executors.trace_analyze.trace_analyze_handler",
            new=fake_ta,
        ),
        ta_calls,
    )


@pytest.mark.asyncio
async def test_no_retry_on_unrelated_failure(tmp_path):
    fail = {
        "status": "failed",
        "error": "RuntimeError: TraceLens skill crashed",
        "trace_health_warnings": [
            {"code": "tracelens_analysis_failed", "severity": "warning"},
        ],
    }
    p1, p2, calls = _n26_patch_subs(_profile_ok(), [fail])

    state = _state()
    executor = RooflineExecutor(shared_state=state)
    with p1, p2:
        result = await executor(_n26_ctx(tmp_path))

    assert result["status"] == "failed"
    assert calls["n"] == 1


# cuda-graph folding -> trace_analyze ok but 0 hot kernels
@pytest.mark.asyncio
async def test_431_zero_hot_with_degraded_trace_appends_warning(tmp_path):
    """trace_analyze succeeds but returns 0 hot kernels because cuda-graph capture folded per-kernel activity; the executor appends a ``cuda_graph_attribution_degraded`` trace_health_warnings entry so the LLM re-profiles eager instead of reading top=[] as 'no optimizable kernels'."""
    state = _state()
    ctx = _ctx(tmp_path)
    md = tmp_path / "analysis.md"
    md.write_text("# Executive Summary\nCompute 80%, Idle 18%\n", encoding="utf-8")

    profile = _profile_success("/tmp/trace.gz")
    profile["trace_health"] = {
        "per_kernel_attribution_degraded": True,
        "capture_traces_present": True,
        "issues": ["[3] main trace ... no execute_*/user_annotation ..."],
    }
    ta = _trace_analyze_success()
    ta["trace_report_path"] = str(md)

    p1, p2 = _patch_subs(profile, ta)
    executor = RooflineExecutor(shared_state=state)
    with p1, p2:
        result = await executor(ctx)

    assert result["status"] == "succeeded"
    assert result["kernel_attribution_degraded"] is True
    warnings = state.last_trace_analyze.get("trace_health_warnings") or []
    codes = [w.get("code") for w in warnings if isinstance(w, dict)]
    assert "cuda_graph_attribution_degraded" in codes, warnings
    w = next(w for w in warnings if w.get("code") == "cuda_graph_attribution_degraded")
    assert w["capture_traces_present"] is True
    assert "--compilation-config.cudagraph_mode NONE" in w["message"]


def _progress_sink(notes: list[dict]):
    """Build an ambient progress sink appending every note to ``notes``."""

    async def _sink(**note):
        notes.append(note)

    return _sink


@pytest.mark.asyncio
async def test_the_n26_retry_reports_before_it_runs(tmp_path):
    """The retry re-runs TraceLens; unannounced, it is indistinguishable from a hang."""
    md = tmp_path / "analysis.md"
    md.write_text("# Executive Summary\n", encoding="utf-8")
    notes: list[dict] = []
    at_call: list[list[str]] = []
    fail = _ta_empty_chunk_failure(requested="mixed", non_empty=["prefilldecode"])
    p1, p2, _calls = _n26_patch_subs(
        _profile_ok(),
        [fail, _ta_ok(report_md=md)],
        on_ta_call=lambda: at_call.append([n["label"] for n in notes]),
    )

    executor = RooflineExecutor(shared_state=_state())
    with p1, p2, progress_scope(_progress_sink(notes)):
        result = await executor(_n26_ctx(tmp_path))

    assert result["status"] == "succeeded"
    assert at_call == [
        ["profile", "trace_analyze"],
        ["profile", "trace_analyze", "trace_analyze_n26_retry"],
    ]
    assert all(n["unit"] == "roofline_step" and n["status"] == "started" for n in notes)


@pytest.mark.asyncio
async def test_a_pd_session_skips_the_compute_bound_reprofile_it_cannot_apply(tmp_path, monkeypatch):
    """A node-list PD session keeps its frozen DP attention, so a host-bound trace is not re-profiled there."""
    md = tmp_path / "analysis.md"
    md.write_text("# Executive Summary\n", encoding="utf-8")
    host_bound = _ta_ok(report_md=md)
    host_bound["trace_health_warnings"] = [{"code": "high_gpu_idle_pct", "severity": "warning"}]
    profile = _profile_ok("/tmp/decode.gz")
    profile["role_traces"] = {"decode": "/tmp/decode.gz"}
    p1, p2, calls = _n26_patch_subs(profile, [host_bound])
    monkeypatch.setattr(roofline_mod, "is_multi_node", lambda: True)

    executor = RooflineExecutor(shared_state=_state())
    with p1, p2, progress_scope(_progress_sink([])):
        result = await executor(_n26_ctx(tmp_path))

    assert result["status"] == "succeeded"
    assert len(calls["payloads"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warning_codes", "degraded"),
    [
        (["trace_quality_poor"], True),
        (["kernel_source_unresolved"], True),
        (["trace_split_phase_unconfirmed"], True),
        (["trace_split_manifest_missing"], True),
        (["gpu_arch_json_vendor_peak"], True),
        (["trace_analysis_input_promoted"], False),
        ([], False),
    ],
)
async def test_a_degrading_analysis_warning_marks_the_roofline_degraded(tmp_path, warning_codes, degraded):
    """Hot kernels on a degraded analysis still dispatch, but the result says the analysis is degraded."""
    md = tmp_path / "analysis.md"
    md.write_text("# Executive Summary\n", encoding="utf-8")
    ta = _trace_analyze_success()
    ta["hot_kernels"] = [{"kernel_id": "k001", "name": "fused_moe", "gpu_pct": 30.0}]
    ta["trace_report_path"] = str(md)
    ta["trace_health_warnings"] = [{"code": code, "severity": "warning"} for code in warning_codes]

    p1, p2 = _patch_subs(_profile_success("/tmp/trace.gz"), ta)
    with p1, p2:
        result = await RooflineExecutor(shared_state=_state())(_ctx(tmp_path))

    assert (result["status"], result["kernel_attribution_degraded"], result["degraded"]) == (
        "succeeded",
        False,
        degraded,
    )
