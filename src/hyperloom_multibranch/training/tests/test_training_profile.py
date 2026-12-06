# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import gzip
import json
from pathlib import Path

import pytest

from hyperloom_multibranch.toolbox.tools.kernel_shares import KernelTraceError
from hyperloom_multibranch.training.profile import category, gpu_arch, jax_gpu_events, profile_report

GEMM = "Cijk_Alik_Bljk_BBS_BH_MT64x64x32_MI16x16x1"
ADD = "void at::native::vectorized_elementwise_kernel<4>(int)"


def _trace(path: Path, steps: int = 3) -> Path:
    """A profiler trace of ``steps`` iterations of a matmul then an add, each launching one kernel."""

    events: list[dict] = [{"ph": "M", "name": "process_name", "pid": 100, "args": {"name": "python3"}}]
    ts, external = 1000.0, 1
    for _ in range(steps):
        for name, dims, kernel, dur in (
            ("aten::mm", [[256, 128], [128, 64]], GEMM, 40.0),
            ("aten::add", [[256, 64], [256, 64]], ADD, 10.0),
        ):
            args = {"External id": external, "Input Dims": dims, "Input type": ["c10::BFloat16"] * 2}
            events += [
                {"ph": "X", "cat": "cpu_op", "name": name, "pid": 100, "tid": 1, "ts": ts, "dur": 20.0, "args": args},
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "hipLaunchKernel",
                    "pid": 100,
                    "tid": 1,
                    "ts": ts + 5,
                    "dur": 5.0,
                    "args": {"correlation": external + 1000, "External id": external},
                },
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": kernel,
                    "pid": 0,
                    "tid": 7,
                    "ts": ts + 30,
                    "dur": dur,
                    "args": {"correlation": external + 1000, "External id": external, "stream": 7, "device": 0},
                },
            ]
            ts, external = ts + 100.0, external + 1
    with gzip.open(path, "wt") as handle:
        json.dump({"traceEvents": events}, handle)
    return path


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs", "gemm"),
        ("hipblasltGroupedGemm_kernel", "gemm"),
        ("ncclDevKernel_AllReduce_Sum_f32_RING_LL", "communication"),
        ("deepep::internode_dispatch", "moe_dispatch"),
        ("moe_permute_kernel", "moe_dispatch"),
        ("_fwd_kernel_flash_attn", "attention"),
        ("rms_norm_bwd_kernel", "normalization"),
        ("at::native::vectorized_elementwise_kernel", "elementwise"),
        ("swiglu_with_mask_bwd_kernel.kd", "elementwise"),
        ("transformer_engine::fused_rope_forward_kernel", "elementwise"),
        ("Memset", "memory"),
        ("ck_tile::FmhaBwdDQDKDVKernel", "attention"),
        ("primus_turbo::deep_ep::intranode::combine", "moe_dispatch"),
        ("loop_broadcast_fusion_12.kd", "elementwise"),
        ("input_convert_reduce_fusion_1.kd", "elementwise"),
        ("wrapped_transpose_6.kd", "elementwise"),
        ("mystery_kernel", "other"),
    ],
)
def test_a_kernel_is_put_in_the_category_its_label_says(name, expected):
    assert category(name) == expected


def test_the_report_ranks_kernels_and_the_operators_that_launched_them_with_their_shapes(tmp_path):
    report = profile_report(_trace(tmp_path / "rank-0.json.gz"), tmp_path / "tracelens", "mi325x")
    assert [(row.name, row.count, round(row.percent)) for row in report.kernels.rows] == [
        ("Cijk_Alik_Bljk_BBS_BH", 3, 80),
        ("at::native::vectorized_elementwise_kernel", 3, 20),
    ]
    assert report.by_category() == pytest.approx({"gemm": 80.0, "elementwise": 20.0})
    matmul = report.ops[0]
    assert (matmul.name, matmul.calls, matmul.inputs) == ("aten::mm", 3, "(256, 128) bf16, (128, 64) bf16")
    assert matmul.kernel_ms == pytest.approx(0.12) and matmul.kernel == "Cijk_Alik_Bljk_BBS_BH"
    assert matmul.tflops is not None and matmul.roofline_percent is not None
    assert (tmp_path / "tracelens" / "unified_perf_summary.csv").is_file()
    rendered = report.render()
    assert "| `aten::mm` |" in rendered and "(256, 128) bf16" in rendered and "| gemm | 80.0% |" in rendered
    assert json.loads(json.dumps(report.to_document()))["ops"][0]["name"] == "aten::mm"


def test_a_gpu_tracelens_has_no_spec_of_gets_no_roofline(tmp_path):
    assert gpu_arch("mi325x") is not None and gpu_arch("gfx-unknown") is None
    report = profile_report(_trace(tmp_path / "rank-0.json.gz"), tmp_path / "tracelens", "gfx-unknown")
    assert report.ops[0].roofline_percent is None


def test_a_trace_without_gpu_work_is_refused(tmp_path):
    trace = tmp_path / "rank-0.json"
    trace.write_text(json.dumps({"traceEvents": [{"ph": "X", "cat": "cpu_op", "name": "x", "ts": 0, "dur": 1}]}))
    with pytest.raises(ValueError, match="records no GPU work"):
        profile_report(trace, tmp_path / "tracelens", "mi325x")


def test_a_file_that_is_not_a_trace_is_refused(tmp_path):
    trace = tmp_path / "rank-0.json.gz"
    trace.write_bytes(b"not gzip")
    with pytest.raises(KernelTraceError):
        profile_report(trace, tmp_path / "tracelens", "mi325x")


def test_a_jax_traces_kernels_are_the_events_on_each_gpus_streams():
    trace = {
        "traceEvents": [
            {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "host /device:GPU:0"}},
            {"ph": "M", "name": "process_name", "pid": 2, "args": {"name": "host /device:GPU:1"}},
            {"ph": "M", "name": "process_name", "pid": 701, "args": {"name": "host /host:CPU"}},
            {"ph": "M", "name": "thread_name", "pid": 1, "tid": 1, "args": {"name": "Stream #1"}},
            {"ph": "M", "name": "thread_name", "pid": 1, "tid": 5, "args": {"name": "XLA Ops - from #1"}},
            {"ph": "M", "name": "thread_name", "pid": 2, "tid": 1, "args": {"name": "Stream #0"}},
            {"ph": "M", "name": "thread_name", "pid": 701, "tid": 1, "args": {"name": "Stream #9"}},
            {
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "name": "Cijk_gemm",
                "ts": 10.0,
                "dur": 5.0,
                "args": {"correlation_id": "3"},
            },
            {"ph": "X", "pid": 1, "tid": 5, "name": "fusion.1", "ts": 10.0, "dur": 5.0},
            {"ph": "X", "pid": 2, "tid": 1, "name": "ncclDevKernel", "ts": 12.0, "dur": 2.0},
            {"ph": "X", "pid": 701, "tid": 1, "name": "host_op", "ts": 12.0, "dur": 2.0},
        ]
    }
    kernels = jax_gpu_events(trace)
    assert sorted(kernels) == [0, 1]
    assert [(event.name, event.duration, event.correlation) for event in kernels[0]] == [("Cijk_gemm", 5.0, 3)]
    assert [event.name for event in kernels[1]] == ["ncclDevKernel"]
