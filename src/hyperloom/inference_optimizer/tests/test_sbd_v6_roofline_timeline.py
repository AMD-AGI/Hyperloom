# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coverage for the SBD V6 ``roofline`` action, standalone and inline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hyperloom.inference_optimizer.breakdown.recorder.event_sink import EventSink
from hyperloom.inference_optimizer.breakdown.recorder.roofline_event import (
    PRODUCER,
    PROFILE_ATTEMPT_COMPUTE_BOUND,
    PROFILE_ATTEMPT_INITIAL,
    ProfileRunOutcome,
    RooflineConclusion,
    RooflineRequest,
    _summarize_trace_files,
    make_roofline_recorder,
    roofline_event_id,
)
from hyperloom.inference_optimizer.session.sbd_v6 import read_timeline_events
from hyperloom.inference_optimizer.session.session_binding import session_scope
from hyperloom.orchestrator.actions.executors.profile import (
    CHECK_TRACE_HAS_OPS,
)
from hyperloom.orchestrator.actions.executors.trace_analyze import _analysis_steady_state


@pytest.fixture(autouse=True)
def _bound_session(tmp_path):
    """Bind the session the way startup does, so no call below takes a path."""
    with session_scope(tmp_path):
        yield tmp_path


def _roofline_events(session_dir: Path) -> list[dict[str, Any]]:
    return [event for event in read_timeline_events(session_dir) if event.get("type") == "roofline"]


def _recorder(
    *,
    task_id: str = "t-1",
    task_kind: str = "",
    reason: str = "",
    framework: str = "sglang",
    phase: str = "prelude",
    macro_cycle: int = 0,
):
    """Build a standalone recorder, the way a dispatched roofline gets one."""
    recorder = make_roofline_recorder(
        EventSink(roofline_event_id(phase, macro_cycle), producer=PRODUCER),
        RooflineRequest(task_id=task_id, task_kind=task_kind, reason=reason, framework=framework),
    )
    assert recorder is not None
    return recorder


def _actions(session_dir: Path, index: int = 0) -> list[dict[str, Any]]:
    return _roofline_events(session_dir)[index]["ext"]["actions"]


def _profile_result(**overrides: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "succeeded",
        "framework": "sglang",
        "workspace": "/w",
        "trace_dir": "/w/traces",
        "main_trace_path": "/w/traces/merged-a.pt.trace.json.gz",
        "trace_files": ["/w/traces/merged-a.pt.trace.json.gz"],
        "profile_trace_selection_reason": "merged_trace_preferred",
        "trace_health": {"issues": [], "zero_ops": False, "checks": []},
    }
    result.update(overrides)
    return result


def _ta_result(**overrides: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "ok",
        "run_id": "tl-1",
        "orchestrator_mode": "claude_agent_sdk",
        "hot_kernels": [{"name": "gemm", "gpu_time_us": 10.0, "gpu_pct": 50.0, "count": 2}],
        "trace_health_warnings": [],
        "analysis_meta": {
            "route": "agent",
            "tool": "tracelens",
            "steady_state": {"requested_mode": "decode_only"},
            "preflight": {"trace_input_type": "file", "trace_file_count": 1},
            "split": {"chunks_extracted": 3},
            "selection": {"selected_chunk": "decode_only_steady_state_0.json.gz"},
            "steps": [{"step_id": "discover_inputs", "order": 1, "status": "ok"}],
            "route_ext": {},
        },
    }
    result.update(overrides)
    return result


def test_shape_capture_dispatch_does_not_claim_a_measured_arm(tmp_path: Path) -> None:
    recorder = _recorder(task_id="t-capture-1", task_kind="gemm_shape_capture", framework="vllm")
    recorder.begin()
    recorder.finish_failed(phase="profile", message="stopped")

    request = _actions(tmp_path)[0]["request"]
    assert request["task_kind"] == "gemm_shape_capture"
    assert request["arm"] == ""


def _validate(**overrides: Any) -> dict[str, Any]:
    """A certificate shaped like the one selfcert produces, with the tables populated."""
    validate: dict[str, Any] = {
        "schema_version": 1,
        "probe_version": "selfcert-1.0.0",
        "probe_status": "ok",
        "verdict": {
            "usable_by": ["tracelens"],
            "decode_conclusions_valid": True,
            "silently_wrong": False,
            "severity": "ok",
            "blocking_reasons": [],
            "warnings": [],
            "measures": {"attributed_pct": 91.0, "graph_launch_coverage": 0.9},
            "thresholds_effective": {"graph_launch_coverage_max": 0.2},
        },
        "trace_dir_level": {
            "selected_role": "source",
            "file_count_by_role": {"source": 1, "capture_sidecar": 3, "split_chunk": 0},
            "candidates": [{"path": f"/w/t/{i}.json", "bytes": 10, "role": "source"} for i in range(40)],
            "capture_sidecar_probe": {
                "files_present": 3,
                "files_scanned": 3,
                "truncated_scan": False,
                "op_meta_coverage": 0.75,
                "cpu_op_total": 40,
                "kernel_count": 9,
                "files": [{"path": f"/w/t/capture_traces/bs_{i}.json"} for i in range(3)],
            },
        },
        "rank_level": [
            {
                "rank": 0,
                "parse": {
                    "event_total": 5000,
                    "truncated": False,
                    "truncation_reason": "",
                },
                "attribution": {
                    "attributed_pct": 91.0,
                    "attributed_gpu_ms": 45.5,
                    "gpu_kernel_sum_ms": 50.0,
                    "attributed_kernels": 91,
                    "unlinked_kernels": 9,
                    "graph_attributed_kernels": 80,
                    "cuda_runtime_links": 100,
                    "op_meta_coverage": 0.8,
                    "op_meta_basis": {"cpu_op_total": 100, "cpu_op_with_meta": 80},
                },
                "density": {
                    "kernel_count": 100,
                    "graph_mode": True,
                    "graph_launch_count": 20,
                    "graph_launch_coverage": 0.9,
                    "graph_under_recorded": False,
                    "graph_under_recorded_threshold": 0.2,
                    "busy_fraction": 0.7,
                    "kernel_per_launch": 5.0,
                },
                "time_structure": {"idle_pct_full_trace": 30.0},
            }
        ],
        "checks": [],
    }
    validate.update(overrides)
    return validate


def test_selfcert_scalars_reach_the_event_and_the_tables_do_not(tmp_path: Path) -> None:
    """The numbers a reader needs come inline; the per-rank and per-file tables stay behind a path."""
    recorder = _recorder()
    recorder.begin()
    recorder.end_profile_run(
        recorder.begin_profile_run(attempt_reason=PROFILE_ATTEMPT_INITIAL),
        ProfileRunOutcome(
            status="succeeded",
            disable_cuda_graph=False,
            profile_result=_profile_result(
                trace_validate=_validate(),
                trace_validate_path="/w/traces/selfcert.json",
            ),
        ),
    )
    recorder.finish_failed(phase="analysis", message="stop")

    validate = _actions(tmp_path)[0]["profile"]["runs"][0]["validate"]
    quality = validate["trace_quality"]

    assert validate["certificate_path"] == "/w/traces/selfcert.json"
    assert validate["severity"] == "ok"
    assert validate["schema_version"] == 1
    # Attribution with the terms of its ratio, so 91% of 50ms cannot be mistaken for 91% of an hour.
    assert quality["attributed_pct"] == 91.0
    assert quality["attributed_gpu_ms"] == 45.5
    assert quality["gpu_kernel_sum_ms"] == 50.0
    assert quality["op_meta_basis"] == {"cpu_op_total": 100, "cpu_op_with_meta": 80}
    assert quality["truncated"] is False
    # The boolean and the threshold it was compared against.
    assert quality["graph_under_recorded"] is False
    assert quality["graph_under_recorded_threshold"] == 0.2
    # Capture sidecars, previously never measured anywhere.
    assert quality["capture_op_meta_coverage"] == 0.75
    assert quality["capture_sidecar_files_present"] == 3
    assert quality["analyzed_rank"] == 0
    assert quality["rank_count_certified"] == 1
    assert quality["file_count_by_role"]["capture_sidecar"] == 3

    # The unbounded tables must not have been copied in.
    flat = json.dumps(validate)
    assert "candidates" not in flat
    assert "rank_level" not in flat
    assert "capture_traces/bs_" not in flat


def test_an_attempt_that_produced_no_trace_still_carries_its_patch_state(tmp_path: Path) -> None:
    """Patch facts cannot live in the certificate: the attempts whose patching is in question produce none."""
    recorder = _recorder()
    recorder.begin()
    recorder.end_profile_run(
        recorder.begin_profile_run(attempt_reason=PROFILE_ATTEMPT_INITIAL),
        ProfileRunOutcome(
            status="failed",
            disable_cuda_graph=False,
            profile_result=None,
            failure={"stage": "profile", "error_class": "RuntimeError", "message": "boom"},
            instrumentation={
                "check_id": "instrumentation_preflight",
                "status": "failed",
                "detail": {
                    "tracelens_patch_status": "unavailable",
                    "degraded_reason": "tracelens_runtime_patch_unavailable",
                    "patchers": {"benchmark_lib": True, "benchmark_serving": False},
                    "failed_patchers": ["benchmark_serving"],
                },
            },
        ),
    )
    recorder.finish_failed(phase="profile", message="boom")

    run = _actions(tmp_path)[0]["profile"]["runs"][0]
    assert run["validate"] == {}, "no trace was produced, so there is no certificate"
    assert run["instrumentation"]["status"] == "failed"
    assert run["instrumentation"]["detail"]["failed_patchers"] == ["benchmark_serving"]
    assert run["instrumentation"]["detail"]["tracelens_patch_status"] == "unavailable"


def test_profile_runs_collapse_into_one_action(tmp_path: Path) -> None:
    recorder = _recorder(reason="kernel_followup")
    recorder.begin()
    recorder.end_profile_run(
        recorder.begin_profile_run(attempt_reason=PROFILE_ATTEMPT_INITIAL),
        ProfileRunOutcome(
            status="failed",
            disable_cuda_graph=False,
            profile_result=_profile_result(trace_health={"zero_ops": True, "issues": ["[7] no ops"], "checks": []}),
            failure={"stage": "profile_zero_ops", "error_class": "zero_ops", "message": "metadata-only trace"},
        ),
    )
    recorder.end_profile_run(
        recorder.begin_profile_run(attempt_reason=PROFILE_ATTEMPT_COMPUTE_BOUND),
        ProfileRunOutcome(status="succeeded", disable_cuda_graph=True, profile_result=_profile_result()),
    )
    recorder.adopt_profile_run(run_index=2, profile_result=_profile_result(), params={"reason": "kernel_followup"})
    recorder.finish_succeeded(
        RooflineConclusion(
            snapshot_id=1,
            hot_kernel_count=3,
            kernel_attribution_degraded=False,
            cached={"roofline_snapshot_id": 1},
            trace_path="/w/traces/merged-a.pt.trace.json.gz",
        )
    )

    actions = _actions(tmp_path)
    assert len(actions) == 1
    profile = actions[0]["profile"]
    assert profile["attempt_count"] == 2
    assert [row["attempt_reason"] for row in profile["runs"]] == [
        PROFILE_ATTEMPT_INITIAL,
        PROFILE_ATTEMPT_COMPUTE_BOUND,
    ]
    assert [row["effective"] for row in profile["runs"]] == [False, True]
    assert profile["effective_run_index"] == 2
    assert profile["graph_capture_disabled"] is True
    assert profile["effective_run"]["trace"]["main_path"].endswith("merged-a.pt.trace.json.gz")


def _succeed(recorder, *, snapshot_id: int = 1) -> None:
    recorder.finish_succeeded(
        RooflineConclusion(
            snapshot_id=snapshot_id,
            hot_kernel_count=3,
            kernel_attribution_degraded=False,
            cached={"roofline_snapshot_id": snapshot_id},
            trace_path="/w/traces/a.gz",
        )
    )


def test_rooflines_of_one_phase_and_cycle_are_actions_of_one_event(tmp_path: Path) -> None:
    for index, reason in enumerate(("kernel_followup", "cycle_start")):
        recorder = _recorder(task_id=f"t-{index}", reason=reason, phase="sweep", macro_cycle=2)
        recorder.begin()
        _succeed(recorder, snapshot_id=index + 1)

    events = _roofline_events(tmp_path)
    assert len(events) == 1
    assert events[0]["id"] == roofline_event_id("sweep", 2)
    assert [action["request"]["reason"] for action in events[0]["ext"]["actions"]] == [
        "kernel_followup",
        "cycle_start",
    ]
    assert events[0]["status"] == "succeeded"


def test_one_failed_action_is_not_hidden_by_a_later_success(tmp_path: Path) -> None:
    first = _recorder(task_id="t-0", phase="sweep", macro_cycle=2)
    first.begin()
    first.finish_failed(phase="profile", message="server never booted")
    second = _recorder(task_id="t-1", phase="sweep", macro_cycle=2)
    second.begin()
    _succeed(second)

    event = _roofline_events(tmp_path)[0]
    assert event["status"] == "failed"
    assert [action["status"] for action in event["ext"]["actions"]] == ["failed", "succeeded"]


def test_degraded_when_attribution_folded(tmp_path: Path) -> None:
    recorder = _recorder(reason="kernel_followup")
    recorder.begin()
    recorder.finish_succeeded(
        RooflineConclusion(
            snapshot_id=2,
            hot_kernel_count=0,
            kernel_attribution_degraded=True,
            cached={"roofline_snapshot_id": 2, "analysis_md_path": "/w/reports/analysis.md"},
            trace_path="/w/traces/a.gz",
        )
    )

    event = _roofline_events(tmp_path)[0]
    assert event["status"] == "degraded"
    assert event["ext"]["actions"][0]["outcome"]["kernel_attribution_degraded"] is True


def _write_sidecar(session_dir: Path, **overrides: Any) -> str:
    """Write a kernel-roofline sidecar the way the analyzer subprocess does."""
    import json

    payload: dict[str, Any] = {
        "schema_version": "1",
        "source": "tracelens_analysis",
        "trace_input": "/w/traces/a.gz",
        "trace_input_type": "file",
        "analysis_md_path": "/w/reports/analysis.md",
        "kernel_candidates_path": "/w/reports/candidates.json",
        "kernels": [
            {
                "kernel_id": "k-cheap",
                "name": "rms_norm",
                "gpu_pct": 4.0,
                "duration_us": 12.5,
                "call_count": 900,
                "kernel_category": "norm",
                "bound_type": "memory",
                "arithmetic_intensity": 0.5,
                "efficiency_percent": 3.0,
                "bandwidth_utilization_pct": 41.0,
                "recommended_actions": ["fuse"],
                "roofline_source": "analytical",
            },
            {
                "kernel_id": "k-hot",
                "name": "gemm",
                "gpu_pct": 61.0,
                "duration_us": 900.0,
                "call_count": 120,
                "kernel_category": "gemm",
                "bound_type": "compute",
                "arithmetic_intensity": 180.0,
                "efficiency_percent": 78.0,
                "compute_utilization_pct": 77.5,
                "reusable_native_kernel": True,
                "roofline_source": "analytical",
            },
        ],
    }
    payload.update(overrides)
    path = session_dir / "kernel_roofline.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_the_action_carries_the_per_kernel_roofline_table(tmp_path: Path) -> None:
    recorder = _recorder(reason="kernel_followup")
    recorder.begin()
    recorder.finish_succeeded(
        RooflineConclusion(
            snapshot_id=1,
            hot_kernel_count=2,
            kernel_attribution_degraded=False,
            cached={"roofline_snapshot_id": 1, "kernel_roofline_path": _write_sidecar(tmp_path)},
            trace_path="/w/traces/a.gz",
        )
    )

    table = _actions(tmp_path)[0]["kernel_roofline"]
    assert table["source"] == "tracelens_analysis"
    assert table["kernel_count"] == 2
    assert table["truncated"] is False
    # Ranked by GPU share, so the reader meets the expensive kernel first.
    assert [row["kernel_id"] for row in table["kernels"]] == ["k-hot", "k-cheap"]
    hot, cheap = table["kernels"]
    assert hot["bound_type"] == "compute"
    assert hot["efficiency_percent"] == 78.0
    assert hot["arithmetic_intensity"] == 180.0
    assert hot["duration_us"] == 900.0
    assert hot["call_count"] == 120
    assert hot["reusable_native_kernel"] is True
    # The cheap kernel is exactly what a top-N-by-cost cut would have dropped
    # and exactly what a reader is hunting: 4% of the GPU at 3% efficiency.
    assert cheap["bound_type"] == "memory"
    assert cheap["efficiency_percent"] == 3.0
    assert cheap["recommended_actions"] == ["fuse"]


def test_the_outcome_carries_the_snapshot_and_not_only_its_id(tmp_path: Path) -> None:
    recorder = _recorder(reason="kernel_followup")
    recorder.begin()
    recorder.finish_succeeded(
        RooflineConclusion(
            snapshot_id=7,
            hot_kernel_count=2,
            kernel_attribution_degraded=False,
            cached={"roofline_snapshot_id": 7},
            trace_path="/w/traces/a.gz",
            snapshot={
                "snapshot_id": 7,
                "ts": "2026-09-06T10:00:00Z",
                "framework": "sglang",
                "achieved_tok_per_sec": 1200.0,
                "theoretical_peak_tok_per_sec": 4000.0,
                "roofline_mem_ceiling_tok_per_sec": 4000.0,
                "roofline_cmp_ceiling_tok_per_sec": 9000.0,
                "roofline_bound_kind": "memory",
                "within_roofline_pct": 30.0,
                "gap_to_roofline_pct": 70.0,
                "compute_pct": 55.0,
                "idle_pct": 30.0,
                "comm_pct": 15.0,
                "top_bottleneck": "memory",
                "top_kernel": {"name": "gemm", "gpu_pct": 61.0, "efficiency_pct": 78.0, "bound_type": "compute"},
                "roofline_provenance": {"formula": "decode_mem"},
                "perfmodel_breakdown": {"bound_kind": "memory", "ops": [{"name": "attn", "time_s": 0.001}]},
            },
        )
    )

    snapshot = _actions(tmp_path)[0]["outcome"]["snapshot"]
    assert snapshot["snapshot_id"] == 7
    assert snapshot["achieved_tok_per_sec"] == 1200.0
    assert snapshot["theoretical_peak_tok_per_sec"] == 4000.0
    assert snapshot["roofline_bound_kind"] == "memory"
    assert snapshot["gap_to_roofline_pct"] == 70.0
    assert snapshot["top_kernel"]["bound_type"] == "compute"
    assert snapshot["roofline_provenance"] == {"formula": "decode_mem"}
    assert snapshot["perfmodel_breakdown"]["op_count"] == 1


def test_an_inline_action_leaves_no_roofline_event(tmp_path: Path) -> None:
    from hyperloom.inference_optimizer.breakdown.recorder.assembler import event_parts
    from hyperloom.inference_optimizer.breakdown.recorder.sections import ROOFLINE_EVENT_SECTIONS
    from hyperloom.inference_optimizer.breakdown.recorder.kernel_event import kernel_event_id
    from hyperloom.inference_optimizer.breakdown.recorder.roofline_event import assemble_roofline_action

    event = kernel_event_id(3)
    recorder = make_roofline_recorder(
        EventSink(event, producer=PRODUCER),
        RooflineRequest(task_id="t-reprofile", task_kind="roofline", reason="kernel_entry_g0_abc", framework="sglang"),
        owns_event=False,
    )
    assert recorder is not None
    recorder.begin()
    _succeed(recorder)

    assert _roofline_events(tmp_path) == []
    action = assemble_roofline_action(event_parts(ROOFLINE_EVENT_SECTIONS), event=event, task_id="t-reprofile")
    assert action is not None
    assert action["status"] == "succeeded"
    assert action["request"]["reason"] == "kernel_entry_g0_abc"


def test_trace_file_summary_stays_bounded_on_multi_rank() -> None:
    files = [f"/w/traces/xdit_rank{rank}_{index}.pt.trace.json.gz" for rank in range(8) for index in range(53)]
    summary = _summarize_trace_files({"trace_files": files, "main_trace_path": files[0]})

    assert summary["file_count"] == 424
    assert summary["rank_count"] == 8
    assert len(summary["sample_files"]) == 4
    assert summary["files_by_rank"]["3"] == 53


def test_steady_state_reports_the_split_chunk_selection() -> None:
    steady = _analysis_steady_state(
        {"run_meta": {"selection": {"selected_chunk": "decode_only_steady_state_0.json.gz"}}},
        requested_mode="decode_only",
    )
    assert steady["selected"]["selected_chunk"].startswith("decode_only")
    assert steady["fell_back_to_full_trace"] is False


def test_validate_lands_per_profile_attempt(tmp_path: Path) -> None:
    recorder = _recorder(reason="kernel_followup")
    recorder.begin()
    recorder.end_profile_run(
        recorder.begin_profile_run(attempt_reason=PROFILE_ATTEMPT_INITIAL),
        ProfileRunOutcome(
            status="failed",
            disable_cuda_graph=False,
            profile_result=_profile_result(
                trace_validate={
                    "verdict": {"usable_by": [], "decode_conclusions_valid": None, "silently_wrong": False},
                    "probe_status": "ok",
                    "checked_at": "2026-01-01T00:00:01+00:00",
                    "checks": [{"check_id": CHECK_TRACE_HAS_OPS, "status": "failed"}],
                }
            ),
            failure={"stage": "profile_zero_ops", "error_class": "zero_ops", "message": "no ops"},
        ),
    )
    recorder.end_profile_run(
        recorder.begin_profile_run(attempt_reason=PROFILE_ATTEMPT_COMPUTE_BOUND),
        ProfileRunOutcome(
            status="succeeded",
            disable_cuda_graph=False,
            profile_result=_profile_result(
                trace_validate={
                    "verdict": {
                        "usable_by": ["tracelens"],
                        "decode_conclusions_valid": True,
                        "silently_wrong": False,
                    },
                    "probe_status": "ok",
                    "checked_at": "2026-01-01T00:01:01+00:00",
                    "checks": [{"check_id": CHECK_TRACE_HAS_OPS, "status": "passed"}],
                }
            ),
        ),
    )
    _succeed(recorder)

    runs = _actions(tmp_path)[0]["profile"]["runs"]
    assert runs[0]["validate"]["usable_by"] == []
    assert runs[0]["validate"]["failed_check_ids"] == [CHECK_TRACE_HAS_OPS]
    assert runs[1]["validate"]["usable_by"] == ["tracelens"]
    assert runs[1]["validate"]["decode_conclusions_valid"] is True
    assert runs[1]["validate"]["failed_check_ids"] == []


def test_crash_closes_the_event(tmp_path: Path) -> None:
    recorder = _recorder(reason="kernel_followup")
    recorder.begin()
    recorder.finish_crashed(RuntimeError("record_trace_analyze blew up"))

    event = _roofline_events(tmp_path)[0]
    assert event["status"] == "failed"
    action = event["ext"]["actions"][0]
    assert action["failure"]["error_class"] == "RuntimeError"
    assert action["failure"]["stage"] == "profile"
    assert action["failed_substep"] == "profile"


def test_crash_does_not_overwrite_a_closed_action(tmp_path: Path) -> None:
    recorder = _recorder(reason="kernel_followup")
    recorder.begin()
    _succeed(recorder)
    recorder.finish_crashed(RuntimeError("raised after the result was built"))

    event = _roofline_events(tmp_path)[0]
    assert event["status"] == "succeeded"
    assert event["ext"]["actions"][0]["failure"] is None


def test_open_ended_route_ext_is_size_capped(tmp_path: Path) -> None:
    recorder = _recorder(reason="kernel_followup")
    recorder.begin()
    bloated = _ta_result()
    bloated["analysis_meta"]["route_ext"] = {
        "attribution": {f"kernel_{index}": {"share": 0.001, "note": "x" * 200} for index in range(500)},
        "rank_count": 8,
    }
    recorder.adopt_analysis_run(run_index=1, ta_result=bloated, trace_input="/w/traces/a.gz")
    _succeed(recorder)

    route_ext = _actions(tmp_path)[0]["analysis"]["effective_run"]["route_ext"]
    assert route_ext["omitted"] is True
    assert route_ext["keys"] == ["attribution", "rank_count"]


def test_no_sink_records_nothing(tmp_path: Path) -> None:
    assert make_roofline_recorder(None, RooflineRequest(reason="kernel_followup", framework="sglang")) is None
    assert not (tmp_path / "reports").exists()


def test_recorder_write_failure_does_not_raise(tmp_path: Path, monkeypatch) -> None:
    recorder = _recorder(reason="kernel_followup")

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(
        "hyperloom.inference_optimizer.session.sbd_v6.write_timeline_event",
        _boom,
    )
    recorder.begin()
    recorder.finish_failed(phase="profile", message="unrelated")

    warnings = (tmp_path / "reports" / "sbd_v6" / "write_warnings.jsonl").read_text(encoding="utf-8")
    assert "timeline.roofline.open" in warnings
