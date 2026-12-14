# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for rocprofv3 kernel trace analysis."""

from __future__ import annotations

import json
from pathlib import Path

from hyperloom.trace_analysis.rocprofv3_analysis import (
    analyze_rocprofv3_trace,
    classify_ggml_kernel,
    is_rocprof_trace_input,
)


def _write_sample_csv(path: Path, *, epoch_base_ns: int = 1_765_000_000_000_000_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        "Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp",
        # Outside measured window (before window_open)
        f'1,Agent 1,1,"warmup_init_kernel",{epoch_base_ns - 50_000_000},{epoch_base_ns - 10_000_000}',
        # Inside measured window: MMQ dominates (~50%), FlashAttention (~25%), MMVQ (~15%), Norm (~10%)
        f'2,Agent 1,1,"void mul_mat_q<(ggml_type)12>(void const*, void const*, float*, int)",{epoch_base_ns + 1_000_000},{epoch_base_ns + 51_000_000}',
        f'3,Agent 1,1,"void flash_attn_ext_f16(float const*, float*)",{epoch_base_ns + 52_000_000},{epoch_base_ns + 77_000_000}',
        f'4,Agent 1,1,"void mul_mat_vec_q<(ggml_type)12>(void const*, void const*, float*)",{epoch_base_ns + 78_000_000},{epoch_base_ns + 93_000_000}',
        f'5,Agent 1,1,"void rms_norm_f32(float const*, float*, int)",{epoch_base_ns + 94_000_000},{epoch_base_ns + 104_000_000}',
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_classify_ggml_kernel_families_and_source_hints() -> None:
    assert classify_ggml_kernel("void mul_mat_q<(ggml_type)12>(...)") == ("MMQ", "ggml/src/ggml-cuda/mmq.cuh")
    assert classify_ggml_kernel("void mul_mat_vec_q<(ggml_type)12>(...)") == ("MMVQ", "ggml/src/ggml-cuda/mmvq.cu")
    assert classify_ggml_kernel("void flash_attn_ext_f16(...)") == ("FlashAttention", "ggml/src/ggml-cuda/fattn.cu")
    assert classify_ggml_kernel("void gated_delta_net_cuda<128>(...)") == (
        "GDN/LinearAttn",
        "ggml/src/ggml-cuda/gated_delta_net.cu",
    )
    assert classify_ggml_kernel("Cijk_Ailk_Bljk_SB_MT64x64") == ("rocBLAS/hipBLASLt", "rocblas/hipblaslt")


def test_analyze_rocprofv3_csv_clips_to_capture_window_and_emits_forge_artifacts(tmp_path: Path) -> None:
    base_ns = 1_765_000_000_000_000_000
    profile_dir = tmp_path / "run" / "profile"
    rocprof_dir = profile_dir / "rocprof_trace"
    _write_sample_csv(rocprof_dir / "100_kernel_trace.csv", epoch_base_ns=base_ns)
    (profile_dir / "capture.json").write_text(
        json.dumps(
            {
                "window_open_unix": base_ns / 1e9,
                "window_close_unix": (base_ns + 110_000_000) / 1e9,
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "analysis_out"
    result = analyze_rocprofv3_trace(rocprof_dir, out_dir)

    assert result["status"] == "ok"
    assert result["trace_backend"] == "rocprofv3"
    assert is_rocprof_trace_input(rocprof_dir) is True

    # Warmup kernel before window_open must be excluded.
    names = [row["name"] for row in result["hot_kernels_top15"]]
    assert "warmup_init_kernel" not in names
    assert result["hot_kernels_top15"][0]["family"] == "MMQ"
    assert result["hot_kernels_top15"][0]["gpu_pct"] == 50.0
    assert result["hot_kernels_top15"][0]["source_hint"] == "ggml/src/ggml-cuda/mmq.cuh"
    assert 90.0 <= result["gpu_busy_pct"] <= 100.0

    assert Path(result["analysis_json_path"]).is_file()
    assert Path(result["candidates_path"]).is_file()
    assert Path(result["analysis_md_path"]).is_file()
    assert result["trace_report_path"] == result["analysis_md_path"]
    assert "MMQ" in Path(result["analysis_md_path"]).read_text(encoding="utf-8")


def test_analyze_rocprofv3_json_fallback(tmp_path: Path) -> None:
    trace_json = tmp_path / "rocprof_trace" / "200_results.json"
    trace_json.parent.mkdir(parents=True)
    trace_json.write_text(
        json.dumps(
            {
                "rocprofiler-sdk-tool": [
                    {
                        "strings": {
                            "kernel_symbols": [
                                {"kernel_id": 7, "demangled_kernel_name": "void mul_mat_q_q4_k(...)"},
                            ]
                        },
                        "buffer_records": {
                            "kernel_dispatch": [
                                {"dispatch_info": {"kernel_id": 7}, "start_timestamp": 1000, "end_timestamp": 6000},
                                {"dispatch_info": {"kernel_id": 7}, "start_timestamp": 7000, "end_timestamp": 12000},
                            ]
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res = analyze_rocprofv3_trace(trace_json, tmp_path / "out")
    assert res["status"] == "ok"
    assert res["hot_kernels_top15"][0]["calls"] == 2
    assert res["hot_kernels_top15"][0]["total_us"] == 10.0


def test_analyze_rocprofv3_clips_monotonic_boottime_window_excluding_before_and_after(tmp_path: Path) -> None:
    boot_base_ns = 1_169_227_000_000_000
    profile_dir = tmp_path / "run" / "profile"
    rocprof_dir = profile_dir / "rocprof_trace"
    rocprof_dir.mkdir(parents=True)
    rows = [
        "Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp",
        f'1,Agent 1,1,"load_weights_kernel",{boot_base_ns - 500_000_000},{boot_base_ns - 100_000_000}',
        f'2,Agent 1,1,"void mul_mat_q<(ggml_type)12>(void const*)",{boot_base_ns + 10_000_000},{boot_base_ns + 90_000_000}',
        f'3,Agent 1,1,"void gated_delta_net_cuda<128>(float const*)",{boot_base_ns + 95_000_000},{boot_base_ns + 115_000_000}',
        f'4,Agent 1,1,"teardown_flush_kernel",{boot_base_ns + 500_000_000},{boot_base_ns + 900_000_000}',
    ]
    (rocprof_dir / "9_kernel_trace.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (profile_dir / "capture.json").write_text(
        json.dumps(
            {
                "window_open_unix": 1796715540.0,
                "window_close_unix": 1796715543.5,
                "window_open_boottime_ns": boot_base_ns,
                "window_close_boottime_ns": boot_base_ns + 200_000_000,
            }
        ),
        encoding="utf-8",
    )

    result = analyze_rocprofv3_trace(rocprof_dir, tmp_path / "analysis_boot")
    assert result["status"] == "ok"
    assert result["trace_health_warnings"] == []
    names = [row["name"] for row in result["hot_kernels_top15"]]
    assert "load_weights_kernel" not in names
    assert "teardown_flush_kernel" not in names
    assert len(names) == 2
    assert result["hot_kernels_top15"][0]["family"] == "MMQ"
    assert result["hot_kernels_top15"][0]["gpu_pct"] == 80.0
    assert result["hot_kernels_top15"][1]["family"] == "GDN/LinearAttn"
    assert result["hot_kernels_top15"][1]["gpu_pct"] == 20.0
