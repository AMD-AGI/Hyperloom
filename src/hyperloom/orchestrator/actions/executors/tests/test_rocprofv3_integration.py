# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for rocprofv3 orchestrator, forge handoff, and llama.cpp profile config integration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import yaml

from hyperloom.frameworks import framework_registry as fr
from hyperloom.orchestrator.actions.executors import profile as profile_exec
from hyperloom.orchestrator.actions.executors import trace_analyze
from hyperloom.orchestrator.kernel.forge_handoff import build_trace_evidence_md
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.rounds.serving.server_lifecycle import resolve_lifecycle_params
from hyperloom.rounds.suite import config as suite_config


def _write_csv(path: Path) -> Path:
    base_ns = 1_765_000_000_000_000_000
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        "Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp",
        f'1,Agent 1,1,"void mul_mat_q<(ggml_type)12>(void const*, void const*, float*, int)",{base_ns + 1_000_000},{base_ns + 51_000_000}',
        f'2,Agent 1,1,"void flash_attn_ext_f16(float const*, float*)",{base_ns + 52_000_000},{base_ns + 77_000_000}',
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_profile_executor_and_trace_analyze_handler_route_llamacpp_to_rocprofv3(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    rocprof_dir = workspace / "profile" / "rocprof_trace"
    _write_csv(rocprof_dir / "300_kernel_trace.csv")

    prof_result: dict = {"status": "succeeded"}
    profile_exec._record_workspace_traces(prof_result, str(workspace), "llamacpp")
    assert prof_result["trace_backend"] == "rocprofv3"
    assert prof_result["main_trace_path"] == str(rocprof_dir)

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    res = asyncio.run(
        trace_analyze.trace_analyze_handler(
            {"trace_input": str(rocprof_dir), "framework": "llamacpp", "target_platform": "gfx1201"},
            session_dir=session_dir,
        )
    )
    assert res["status"] == "ok"
    assert res["trace_backend"] == "rocprofv3"
    assert res["hot_kernels_top15"][0]["family"] == "MMQ"

    state = SharedState.load_or_init(session_dir)
    state.record_trace_analyze({"trace_input": str(rocprof_dir), "framework": "llamacpp"}, res)
    assert state.last_trace_analyze.get("roofline_snapshot_id") == 1
    assert state.last_trace_analyze.get("analysis_md_path") == res["analysis_md_path"]
    assert state.last_trace_analyze.get("has_analysis_md") is True
    assert state.last_trace_analyze.get("candidates_path") == res["candidates_path"]
    assert len(state.last_trace_analyze.get("hot_kernels_top15") or []) > 0

    handoff_state = SimpleNamespace(
        last_profile_trace=str(rocprof_dir),
        last_trace_analyze=res,
        current_best_measurement=None,
        last_profile_launch_evidence_path="",
    )
    md = build_trace_evidence_md(handoff_state)
    assert "(available)" in md
    assert str(res["candidates_path"]) in md
    assert str(res["analysis_md_path"]) in md


def test_framework_registry_declares_rocprofv3_for_llamacpp_only() -> None:
    assert fr.profiler_backend("llamacpp") is fr.ProfilerBackend.ROCPROF_V3
    assert fr.is_profiled("llamacpp") is True
    assert fr.torch_profiled("llamacpp") is False

    assert fr.profiler_backend("vllm") is fr.ProfilerBackend.TORCH
    assert fr.is_profiled("vllm") is True
    assert fr.torch_profiled("vllm") is True

    assert fr.profiler_backend("sglang") is fr.ProfilerBackend.TORCH
    assert fr.is_profiled("sglang") is True
    assert fr.torch_profiled("sglang") is True

    assert fr.profiler_backend("xdit") is fr.ProfilerBackend.TORCH
    assert fr.is_profiled("xdit") is True


def test_shipped_profile_llamacpp_yaml_translates_to_enabled_profile() -> None:
    cfg_path = (
        Path(fr.__file__).resolve().parents[1] / "rounds" / "configs" / fr.shipped_config_name("profile", "llamacpp")
    )
    assert cfg_path.is_file()
    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    bench = doc["benchmark"]
    point = suite_config._point_of(bench, 3600.0, 3600.0)
    profile_cfg = suite_config._fixed_profile(bench, point)
    assert profile_cfg.enabled is True
    assert profile_cfg.delay_iters == 0
    assert profile_cfg.max_iters is not None and profile_cfg.max_iters > 0

    eligibility = resolve_lifecycle_params(cfg_path)
    assert eligibility["eligible"] is False
    assert "rocprofv3" in eligibility["reason"]
