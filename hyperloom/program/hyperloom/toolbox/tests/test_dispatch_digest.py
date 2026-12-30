# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A profile taken under no torch profiler goes through the trace tool as a dispatch table, without phase attribution."""

import csv
import gzip
import json
from pathlib import Path

import pytest

from hyperloom.common.benchmark_config import BenchmarkPoint
from hyperloom.measure.framework.loom_profile import HAL_TRACE, collect_hal_statistics
from hyperloom.measure.framework.rocprofv3_profile import collect_kernel_dispatches
from hyperloom.toolbox.tools.base import ToolRequest
from hyperloom.toolbox.tools.trace import trace_tool
from hyperloom_common.gpu_card import GpuCard
from inference_suite.contracts import RunLayout

LOG = """startup
IREE HAL device statistics:
session=1 dispatch kernel_A count=3 total=3000 ns avg=1000 ns
session=1 dispatch kernel_B count=2 total=0.001 s avg=500 us
session=2 dispatch kernel_A count=1 total=997 us avg=997 us
session=2 dispatch kernel_C count=4 total=2.00 ms avg=0.50 ms
"""


def _capture(root, log=LOG, *, arch="qwen35", tp=1):
    pkg = root / "model"
    (pkg / "parameter").mkdir(parents=True)
    (pkg / "parameter/model.gguf").write_bytes(b"x" * 1024)
    (pkg / "parameter/draft.gguf").write_bytes(b"x" * 2048)
    params = {key: {"files": [{"path": f"parameter/{key}.gguf"}]} for key in ("draft", "model")}
    card = {
        "presets": {"chat-r9700": {"variant": "gguf", "service": "chat"}},
        "variants": {"gguf": {"services": {"chat": {"parameters": params}}}},
    }
    config = {"arch": arch, "gguf": "model.gguf", "kv_layers": 8, "layers": 32, "kv_heads": 4, "head_dim": 256}
    (pkg / "model.json").write_text(json.dumps(card))
    (pkg / "llm_config.json").write_text(json.dumps(config))
    point = BenchmarkPoint.from_block({"framework": "loom", "model": str(pkg), "envs": {"TP": tp}})
    layout = RunLayout(root / "run")
    layout.server_log.parent.mkdir(parents=True, exist_ok=True)
    layout.server_log.write_text(log)
    return collect_hal_statistics(layout.root, root / "profile", point)


def _request(root):
    params = {
        "commit_id": "c1",
        "trace_input": str(root / "profile"),
        "split_conc": "2",
        "split_isl": "512",
        "split_osl": "128",
    }
    return ToolRequest("trace", "b1", params)


@pytest.mark.parametrize("compressed", [True, False])
async def test_native_hal_dispatch_times_and_dense_bandwidth_model(tmp_path, monkeypatch, compressed):
    assert _capture(tmp_path)
    path = tmp_path / "profile" / HAL_TRACE
    if compressed:
        path.with_suffix(".json.gz").write_bytes(gzip.compress(path.read_bytes()))
        path.unlink()
    card = GpuCard("test", "", "", None, 0, 640, None)
    monkeypatch.setattr("hyperloom.toolbox.tools.trace.session_card", lambda: card)
    result = await trace_tool().run(_request(tmp_path), tmp_path / "analysis")
    assert result.ok and not result.op_shares and "kernel_shares_path" not in result.result
    assert result.result["dispatch_ms"] == pytest.approx(4.0)
    digest = result.result["digest"]
    assert "whole server lifetime" in digest and "50.00%  2.0000 ms  4 calls  kernel_C" in digest
    # One target archive per step shared by two requests; only the eight KV layers read history.
    expected = 640e9 / (1024 / 2 + 2 * 8 * 4 * 256 * 2 * (512 + 128 / 2))
    assert f"{expected:.1f} tok/s" in digest and "Not measured TPS" in digest
    assert Path(result.result["digest_md_path"]).read_text().strip() == digest
    with Path(result.result["ops_csv_path"]).open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["dispatch"] for row in rows] == ["kernel_C", "kernel_A", "kernel_B"]
    assert rows[1]["count"] == "4" and float(rows[1]["dispatch_percent"]) == pytest.approx(25)


#: A real server log: loom-serve 0.3.0 on a Radeon RX 7900 XTX, Qwen4-35B-A3B UD-IQ4_XS, six chat requests, launched
#: with the profile test's three options. It printed its table 7 ms after SIGTERM, well inside the reaper's 5 s.
SERVER_LOG = Path(__file__).parent / "fixtures" / "loom-serve-hal-statistics.txt"


async def test_a_captured_loom_serve_log_is_taken_whole_and_ranked(tmp_path):
    log = SERVER_LOG.read_text()
    assert "--device_profiling_output" not in log and "dispatch_function_total=4499.178 ms" in log
    assert _capture(tmp_path, log, arch="qwen35moe")
    dispatches = json.loads((tmp_path / "profile" / HAL_TRACE).read_text())["dispatches"]
    assert len(dispatches) == 225 and sum(row["count"] for row in dispatches.values()) == 769_645
    assert sum(row["total_ms"] for row in dispatches.values()) == pytest.approx(4499.178, abs=0.1)
    result = await trace_tool().run(_request(tmp_path), tmp_path / "analysis")
    assert result.ok and result.result["dispatch_ms"] == pytest.approx(4499.107, abs=1e-3)
    with Path(result.result["ops_csv_path"]).open() as stream:
        top = next(csv.DictReader(stream))
    assert top["dispatch"] == "g_moe_gu_iq4_xs_k2048_r4" and float(top["dispatch_percent"]) == pytest.approx(
        15.33, abs=0.01
    )


@pytest.mark.parametrize("kept", [0.5, 0.9])
def test_a_table_cut_short_at_shutdown_is_not_captured(tmp_path, kept):
    lines = SERVER_LOG.read_text().splitlines(keepends=True)
    assert not _capture(tmp_path, "".join(lines[: int(len(lines) * kept)]))
    assert not (tmp_path / "profile").exists()


@pytest.mark.parametrize("arch,tp", [("qwen35moe", 1), ("qwen35", 2)])
async def test_unsupported_geometry_still_has_a_digest_but_no_roofline(tmp_path, arch, tp):
    assert _capture(tmp_path, arch=arch, tp=tp)
    assert json.loads((tmp_path / "profile" / HAL_TRACE).read_text())["dense_geometry"] is None
    result = await trace_tool().run(_request(tmp_path), tmp_path / "analysis")
    assert result.ok and "tok/s" not in result.result["digest"]


@pytest.mark.parametrize(
    "log",
    [
        "no rows",
        "session=0 dispatch x count=1 total=0 ms avg=0 us",
        LOG + "session=0 dispatch x count=2 total=4 ms",
        "  dropped_records=4908\n" + LOG,
    ],
)
def test_no_capture_for_empty_or_truncated_statistics(tmp_path, log):
    assert not _capture(tmp_path, log)
    assert not (tmp_path / "profile").exists()


async def test_malformed_native_profile_is_not_a_torch_trace(tmp_path):
    assert _capture(tmp_path)
    (tmp_path / "profile" / HAL_TRACE).write_text('{"dispatches":{"bad":{"count":2,"total_ms":-1}}}')
    result = await trace_tool().run(_request(tmp_path), tmp_path / "analysis")
    assert not result.ok and result.result["error_class"] == "invalid_dispatch_profile"


_HEADER = "Kind,Kernel_Name,Start_Timestamp,End_Timestamp,Grid_Size_X\n"
#: Two processes' traces: the load and the drain lie outside the window of 1 ms to 9 ms.
_TRACES = {
    "11_kernel_trace.csv": _HEADER
    + 'KERNEL_DISPATCH,"mul_mat<float, 1>",1000000,4000000,64\n'
    + "KERNEL_DISPATCH,load,10,900000,64\n"
    + "KERNEL_DISPATCH,drain,8000000,9500000,64\n",
    "host/12_kernel_trace.csv": _HEADER + 'KERNEL_DISPATCH,"mul_mat<float, 1>",5000000,5500000,64\n'
    "KERNEL_DISPATCH,norm,6000000,6500000,64\n",
}


def _rocprof(root, traces, *, close=9_000_000, with_agent_info=True):
    layout = RunLayout(root / "run")
    for name, text in traces.items():
        path = layout.profile_rocprof_trace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if with_agent_info and name.endswith("_kernel_trace.csv"):
            agent = path.with_name(path.name.replace("_kernel_trace.csv", "_agent_info.csv"))
            agent.write_text("Agent_Id\n0\n")
    window = {"window_open_boottime_ns": 1_000_000, "window_close_boottime_ns": close}
    layout.profile_capture.write_text(json.dumps(window))
    return collect_kernel_dispatches(layout.root, root / "profile")


async def test_a_rocprofv3_trace_is_ranked_over_the_measured_window(tmp_path):
    assert _rocprof(tmp_path, _TRACES)
    assert not (tmp_path / "run" / "profile" / "rocprof_trace").exists()

    result = await trace_tool().run(_request(tmp_path), tmp_path / "analysis")

    assert result.ok and not result.op_shares and "measured window" in result.summary
    assert result.result["digest"].startswith("rocprofv3: 4.000 ms summed dispatch time")
    with Path(result.result["ops_csv_path"]).open() as stream:
        rows = [(row["dispatch"], row["count"], float(row["dispatch_percent"])) for row in csv.DictReader(stream)]
    assert rows == [("mul_mat<float, 1>", "2", 87.5), ("norm", "1", 12.5)]


@pytest.mark.parametrize(
    ("traces", "close"),
    [
        ({}, 9_000_000),
        (_TRACES, None),
        (_TRACES, 1_000_001),
    ],
    ids=["no trace", "no window", "no kernel in the window"],
)
def test_a_rocprofv3_trace_that_cannot_be_ranked_is_not_captured(tmp_path, traces, close):
    (tmp_path / "run" / "profile").mkdir(parents=True)

    assert not _rocprof(tmp_path, traces, close=close)
    assert not (tmp_path / "profile").exists()


@pytest.mark.parametrize(
    ("traces", "with_agent_info"),
    [
        ({"1_kernel_trace.csv": _TRACES["11_kernel_trace.csv"] + "KERNEL_DISPATCH,norm,60000"}, True),
        ({"1_kernel_trace.csv": _TRACES["11_kernel_trace.csv"]}, False),
    ],
    ids=["cut off in a row", "whole row ending without agent_info"],
)
def test_a_cut_rocprofv3_trace_raises_trace_cut_error(tmp_path, traces, with_agent_info):
    from hyperloom.measure.framework.rocprofv3_profile import TraceCutError

    (tmp_path / "run" / "profile").mkdir(parents=True)
    with pytest.raises(TraceCutError):
        _rocprof(tmp_path, traces, with_agent_info=with_agent_info)
    assert not (tmp_path / "profile").exists()
