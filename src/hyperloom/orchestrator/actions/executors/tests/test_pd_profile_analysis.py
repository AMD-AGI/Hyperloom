# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A PD profile is analysed once over every node, and each node's top kernels reach the orchestration prompt."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from hyperloom.orchestrator.actions.executors import profile
from hyperloom.orchestrator.actions.executors import roofline as rf
from hyperloom.orchestrator.actions.executors import trace_analyze
from hyperloom.orchestrator.actions.executors.trace_analyze import PD_ROLE_TRACE_KEY
from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
from hyperloom.orchestrator.state._shared_state import variant_line
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.task_registry import Task
from hyperloom.orchestrator.trace_analysis.analysis_route import AnalysisRoute

_PD_INPUT = {
    "role_node_traces": {"decode": ["/t/decode/1-TP-0.trace.json.gz"], "prefill": ["/t/prefill/1-TP-0.trace.json.gz"]},
}


def test_the_cli_imports_without_tracelens() -> None:
    probe = "import sys; sys.modules['TraceLens'] = None; import hyperloom.inference_optimizer.cli.executors"
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]


def test_capture_health_check_finds_a_role_capture_folder(tmp_path: Path) -> None:
    capture = tmp_path / "decode" / "graph_capture_profile"
    capture.mkdir(parents=True)
    (capture / "DecodeCudaGraphRunner_bs_1_rank0.json.gz").write_bytes(b"x")

    found, files = profile._capture_trace_files(tmp_path)

    assert found == capture
    assert [f.name for f in files] == ["DecodeCudaGraphRunner_bs_1_rank0.json.gz"]


def _run(route: AnalysisRoute) -> trace_analyze._AnalysisRun:
    return trace_analyze._AnalysisRun(
        trace_input="/t/decode/1-TP-0.trace.json.gz",
        workspace_path="/ws",
        tracelens_root=Path("/tl"),
        route=route,
        scriptable=False,
        model_name="m",
        framework="sglang",
        target_platform="MI300X",
    )


def test_agent_route_passes_the_pd_node_traces_to_the_tool() -> None:
    payload = {"pd_node_traces": _PD_INPUT, "steady_state_mode": "decode_only_or_generic", PD_ROLE_TRACE_KEY: True}

    cmd, mode = trace_analyze._build_trace_analyze_cmd(
        payload, _run(AnalysisRoute.AGENT), session_dir=Path("/s"), workload={}
    )

    assert cmd[2] == trace_analyze._PD_TRACE_ANALYSIS_MODULE
    assert json.loads(cmd[cmd.index("--pd-node-traces") + 1]) == _PD_INPUT
    assert mode == "decode_only_or_generic" and "--split-llm-inference" not in cmd
    assert "--clamp-stream-overlaps" not in cmd


def test_non_llm_route_analyses_only_the_main_trace() -> None:
    payload = {"pd_node_traces": _PD_INPUT, "steady_state_mode": "decode_only_or_generic", PD_ROLE_TRACE_KEY: True}

    cmd, _mode = trace_analyze._build_trace_analyze_cmd(
        payload, _run(AnalysisRoute.NON_LLM), session_dir=Path("/s"), workload={}
    )

    assert cmd[2] == trace_analyze._TRACELENS_ANALYSIS_MODULE and "--pd-node-traces" not in cmd
    assert "--clamp-stream-overlaps" in cmd

    plain, _mode = trace_analyze._build_trace_analyze_cmd(
        {"steady_state_mode": "generic"}, _run(AnalysisRoute.NON_LLM), session_dir=Path("/s"), workload={}
    )
    assert "--clamp-stream-overlaps" not in plain


def _analysis_json(path: Path) -> None:
    def task(node: str, name: str) -> dict:
        return {
            "operation": name,
            "node": node,
            "members": [{"kernel_name": [f"{name}_k"], "pct_e2e": 10.0, "category": "GEMM", "bound": "compute"}],
        }

    tasks = [task("decode_0", f"d{i}") for i in range(3)] + [task("prefill_0", "p0")]
    tasks += [task("decode_0", f"d{i}") for i in range(3, 6)] + [task("prefill_0", "p1")]
    path.write_text(json.dumps({"compute_optimizations": tasks}), encoding="utf-8")


@pytest.mark.asyncio
async def test_pd_profile_is_analysed_once_and_summarised_per_node(tmp_path: Path) -> None:
    md = tmp_path / "analysis.md"
    md.write_text("# Executive Summary\n", encoding="utf-8")
    _analysis_json(tmp_path / "analysis.json")
    profile_result = {
        "status": "succeeded",
        "main_trace_path": _PD_INPUT["role_node_traces"]["decode"][0],
        "trace_dir": "/t",
        "role_traces": {role: paths[0] for role, paths in _PD_INPUT["role_node_traces"].items()},
        "role_node_traces": _PD_INPUT["role_node_traces"],
        "workspace": "/tmp/workspace",
    }
    payloads: list[dict] = []

    async def fake_profile(ctx):
        return profile_result

    async def fake_ta(payload, *, session_dir):
        payloads.append(dict(payload))
        return {
            "status": "ok",
            "trace_report_path": str(md),
            "analysis_meta": {"selection": {"pd_jobs": [{"phase": "decode", "node": 0}]}},
            "hot_kernels": [{"name": "d0", "tracelens_node": "decode_0"}],
            "artifact_paths": {"tracelens_steady_state_trace": "/s/steady.trace.json.gz"},
            "trace_health_warnings": [
                {"code": "high_gpu_idle_pct", "severity": "warning", "node": "prefill_0"},
                {"code": "pd_node_shares", "severity": "info", "nodes": {}},
            ],
        }

    state = SharedState()
    state.baseline_tput = 100.0
    task = Task(
        task_id="t-pd",
        kind="roofline",
        state="running",
        params={"base_extra_args": ""},
        idempotency_key="roofline:pd",
        requires_lanes=["profile_lane"],
    )
    ctx = RunnerContext(task=task, lease=None, extra={"session_dir": str(tmp_path)})
    staged: list[tuple] = []
    with (
        patch("hyperloom.orchestrator.actions.executors.profile.profile_executor", new=fake_profile),
        patch("hyperloom.orchestrator.actions.executors.trace_analyze.trace_analyze_handler", new=fake_ta),
        patch.object(rf, "stage_geak_profile_trace", new=lambda *args: staged.append(args)),
    ):
        await rf.RooflineExecutor(shared_state=state)(ctx)

    assert staged == [
        (_PD_INPUT["role_node_traces"], "/s/steady.trace.json.gz", tmp_path / rf.GEAK_PROFILE_TRACE_DIR / "t-pd")
    ]
    assert len(payloads) == 1
    assert payloads[0]["pd_node_traces"] == _PD_INPUT
    assert payloads[0]["steady_state_mode"] == "decode_only_or_generic"
    assert payloads[0][PD_ROLE_TRACE_KEY] is True
    by_node = state.last_trace_analyze_by_role
    assert list(by_node) == ["decode_0", "prefill_0"]
    assert [k["name"] for k in by_node["decode_0"]["top"]] == ["d0", "d1", "d2", "d3", "d4"]
    assert [k["name"] for k in by_node["prefill_0"]["top"]] == ["p0", "p1"]
    assert by_node["prefill_0"]["warnings"] == ["high_gpu_idle_pct"] and by_node["decode_0"]["warnings"] == []
    text = variant_line.role_trace_text(by_node)
    assert text.startswith("prefill_0: p0/GEMM/compute 10.0%") and "decode_0: d0" in text


def test_a_main_trace_analysis_is_summarised_under_its_role_only(tmp_path: Path) -> None:
    member = {"kernel_name": ["d0_k"], "pct_e2e": 10.0, "category": "GEMM", "bound": "compute"}
    task = {"operation": "d0", "members": [member]}
    (tmp_path / "analysis.json").write_text(json.dumps({"compute_optimizations": [task]}), encoding="utf-8")
    profile_result = {"role_traces": {role: paths[0] for role, paths in _PD_INPUT["role_node_traces"].items()}}
    analysis = rf._AnalysisOutcome(
        payload={"pd_node_traces": _PD_INPUT},
        result={"trace_report_path": str(tmp_path / "analysis.md"), "analysis_meta": {"selection": {}}},
        run_index=0,
    )

    by_node = rf._pd_node_summaries(profile_result, "decode", analysis)

    assert list(by_node) == ["decode"]
    assert [k["name"] for k in by_node["decode"]["top"]] == ["d0"]


def test_a_single_role_profile_keeps_the_main_trace_payload() -> None:
    assert rf._pd_multi_trace_input({"role_node_traces": {"decode": ["/t/d.gz"]}, "trace_dir": "/t"}) is None
    assert rf._pd_multi_trace_input({"role_node_traces": {"prefill": ["/a", "/b"]}, "trace_dir": "/t"}) is None
    assert rf._pd_multi_trace_input({"role_node_traces": _PD_INPUT["role_node_traces"], "trace_dir": "/t"}) == _PD_INPUT
