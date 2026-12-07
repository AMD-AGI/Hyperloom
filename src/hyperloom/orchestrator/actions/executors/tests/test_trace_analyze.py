# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The trace_analyze handler digests a trace and writes the kernel candidates and roofline the kernel lane reads."""

from __future__ import annotations

import asyncio
import gzip
import json
from pathlib import Path
from typing import Any

from hyperloom.orchestrator.actions.executors.trace_analyze import trace_analyze_handler
from hyperloom.orchestrator.kernel.gemm_shape_coverage import traced_gemm_shapes
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.tests._fixtures import MI355X_CARD, publish_card
from hyperloom.orchestrator.trace_analysis.tracelens.report import ROUTE_ENV, STATUS_FILE
from hyperloom.orchestrator.trace_analysis.tracelens.report import TRACELENS_REPORT_ENV as REPORT_ENV

_GEMM = "Cijk_Alik_Bljk_BBS_BH_MT64x16x256_MI16x16x1_SN_K1"


def _x(cat: str, name: str, ts: float, dur: float, **args: Any) -> dict[str, Any]:
    return {"ph": "X", "cat": cat, "name": name, "pid": 1, "tid": 1, "ts": ts, "dur": dur, "args": args}


def _eager_call(external: int, op: str, dims: list, types: list, kernel: str, ts: float, dur: float) -> list[dict]:
    """A host op, its kernel launch and the kernel it launched."""
    ids = {"correlation": external, "External id": external}
    return [
        _x("cpu_op", op, ts, 10.0, **{"External id": external, "Input Dims": dims, "Input type": types}),
        _x("cuda_runtime", "hipLaunchKernel", ts + 2, 3.0, **ids),
        _x("kernel", kernel, ts + 20, dur, device=0, stream=7, **ids),
    ]


def _trace(tmp_path: Path) -> Path:
    """An eager trace with no step annotation: a bf16 GEMM, then a norm kernel a third as long."""
    bf16 = ["c10::BFloat16", "c10::BFloat16"]
    events = _eager_call(1, "aten::mm", [[64, 5120], [5120, 1024]], bf16, _GEMM, 0.0, 30.0)
    events += _eager_call(2, "vllm::rms_norm", [[64, 5120], [5120]], bf16, "rms_norm_kernel", 100.0, 10.0)
    path = tmp_path / "trace.json.gz"
    with gzip.open(path, "wt") as handle:
        json.dump({"traceEvents": events}, handle)
    return path


def test_a_digested_trace_gives_the_candidates_roofline_and_report_the_kernel_lane_reads(tmp_path, monkeypatch):
    publish_card(monkeypatch, MI355X_CARD)
    session = tmp_path / "session"
    session.mkdir()
    trace = _trace(tmp_path)

    result = asyncio.run(trace_analyze_handler({"trace_input": str(trace)}, session_dir=session))

    assert result["status"] == "ok"
    assert result["steady_state_trace"] == str(trace)
    assert Path(result["trace_report_path"]).name == "digest.md"
    assert {w["code"] for w in result["trace_health_warnings"]} == {"no_step_annotations", "low_with_module"}
    assert any("no serving step" in w["message"] for w in result["trace_health_warnings"])
    gemm, norm = json.loads(Path(result["candidates_path"]).read_text())["hot_kernels"]
    assert (gemm["kernel_id"], gemm["op"], gemm["kernel_category"]) == ("k001", "aten::mm", "GEMM")
    assert (gemm["gpu_pct"], norm["gpu_pct"]) == (75.0, 25.0)
    assert gemm["input_shapes"] == [{"inputs": ["(64,5120) c10::BFloat16", "(5120,1024) c10::BFloat16"], "call_num": 1}]
    assert traced_gemm_shapes(gemm, precision="bf16") == [((64, 1024, 5120), 1)]
    assert (gemm["reusable_native_kernel"], gemm["skip_reason"]) == (False, "hipBLASLt / Tensile library kernel")
    assert (norm["reusable_native_kernel"], norm["skip_reason"], norm["source_file"]) == (True, "", "")
    roofline = json.loads(Path(result["kernel_roofline_path"]).read_text())
    assert Path(result["kernel_roofline_path"]) == session / "reports" / "kernel_roofline.json"
    assert [row["kernel_id"] for row in roofline["kernels"]] == ["k001"] and gemm["bound_type"] == "memory"

    state = SharedState()
    state.record_trace_analyze({"trace_input": str(trace)}, result)
    assert state.last_trace_analyze["reusable_native_kernel_ids"] == ["k002"]
    snapshot = state.roofline_snapshots[-1]
    assert (snapshot["top_bottleneck"], snapshot["top_kernel"]["gpu_pct"]) == ("GEMM", 75.0)
    assert snapshot["compute_pct"] is not None and snapshot["idle_pct"] is not None


def test_a_trace_input_with_no_gpu_kernel_is_a_failure_naming_why(tmp_path):
    trace = tmp_path / "trace.json.gz"
    with gzip.open(trace, "wt") as handle:
        json.dump({"traceEvents": [_x("cpu_op", "aten::mm", 0.0, 1.0)]}, handle)

    result = asyncio.run(trace_analyze_handler({"trace_input": str(trace)}, session_dir=tmp_path))

    assert (result["status"], result["error_class"], result["hot_kernels"]) == (
        "failed",
        "trace_without_gpu_kernels",
        [],
    )


def _report_command(tmp_path: Path, monkeypatch, route: str | None) -> dict[str, Any]:
    """The status the optional TraceLens report of a digested trace records, its checkout missing so it starts nothing."""
    publish_card(monkeypatch, MI355X_CARD)
    monkeypatch.setenv(REPORT_ENV, "1")
    monkeypatch.setenv("TRACELENS_ROOT", str(tmp_path / "no-checkout"))
    if route is None:
        monkeypatch.delenv(ROUTE_ENV, raising=False)
    else:
        monkeypatch.setenv(ROUTE_ENV, route)
    session = tmp_path / "session"
    session.mkdir()
    state = SharedState()
    state.framework, state.model_name = "vllm", "Qwen3-8B"
    state.save(session)

    result = asyncio.run(trace_analyze_handler({"trace_input": str(_trace(tmp_path))}, session_dir=session))

    return json.loads((Path(result["tracelens_report_dir"]) / STATUS_FILE).read_text())


def test_the_tracelens_report_takes_the_agent_route_with_the_sessions_framework_and_model(tmp_path, monkeypatch):
    """As the single-branch analysis ran TraceLens before: its skill writes the analysis.md GEAK's profiler reads."""
    command = _report_command(tmp_path, monkeypatch, None)["command"]

    assert command[command.index("--route") + 1] == "agent"
    assert command[command.index("--framework") + 1] == "vllm"
    assert command[command.index("--model-name") + 1] == "Qwen3-8B"


def test_the_tracelens_report_takes_the_route_the_session_names(tmp_path, monkeypatch):
    command = _report_command(tmp_path, monkeypatch, "non-llm")["command"]

    assert command[command.index("--route") + 1] == "non-llm"


def test_a_route_that_names_none_is_refused_rather_than_taken_as_agent(tmp_path, monkeypatch):
    status = _report_command(tmp_path, monkeypatch, "llm")

    assert status["state"] == "failed" and ROUTE_ENV in status["error"] and "no-checkout" not in status["error"]
