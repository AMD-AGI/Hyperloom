# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the ``trace`` tool answers and writes, word for word: the fields of its result in their order, the result of a
trace it cannot digest, the files of a dispatch-table digest, the summaries its pointer carries, and the lengths a
baseline gives a point that names none. A specialist reads the result through ``analysis_result``, and the scheduler
reads the ``error_class`` of a failed one."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from hyperloom.measure.framework.loom_profile import HAL_TRACE
from hyperloom.toolbox.tests.test_dispatch_digest import _capture, _request
from hyperloom.toolbox.tools.base import ToolOutput, ToolRequest
from hyperloom.toolbox.tools.baseline_lengths import PrefixCacheReading, baseline_lengths
from hyperloom.toolbox.tools.op_shares import KERNEL_SHARES_KEY, read_op_shares, with_op_shares
from hyperloom.toolbox.tools.trace import split_hint, trace_handler, trace_tool
from hyperloom.trace_analysis.hl_trace.tests import final_probe as probe
from hyperloom_common.gpu_card import GpuCard

HINTS = {"split_conc": "64", "split_isl": "1024", "split_osl": "1024"}
IDS = {"commit_id": "c9", "profile_request_id": "req-4"}
READING = {
    "input_throughput": 1520.0,
    "output_throughput": 1.0,
    "duration_seconds": 1000.0,
    "completed_requests": 10.0,
}


def _digested(payload: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    return asyncio.run(trace_handler(payload, session_dir=tmp_path / "job"))


def test_a_torch_profile_s_result_has_these_fields_in_this_order(tmp_path: Path) -> None:
    profile = probe.write_profile(tmp_path)

    result = _digested({"trace_input": str(profile), **IDS, **HINTS}, tmp_path)

    assert list(result) == [
        "status",
        "tool",
        "trace_input",
        "workload_hints",
        "analysed_trace",
        "capture_folder",
        "digest",
        "digest_md_path",
        "ops_csv_path",
        "trace_digest_path",
        "coverage",
        "trace_health_warnings",
        "kernel_shares_path",
        "phase_fractions",
        "phase_windows",
        "excluded_events",
        "excluded_claimed_ms",
        "window_degraded_reason",
        "phase_note",
        "duration_sec",
    ]
    assert (result["status"], result["tool"], result["trace_input"]) == ("ok", "trace", str(profile.resolve()))
    assert list(result["coverage"]) == ["stepped", "graph_replayed", "graph_labelled", "with_shapes", "with_module"]
    assert all(list(warning) == ["code", "message"] for warning in result["trace_health_warnings"])
    assert Path(result["digest_md_path"]).parent == tmp_path / "job" / "trace"
    assert isinstance(result["duration_sec"], float)


def test_a_digest_that_warns_says_so_after_the_notes_of_its_shares_and_names_the_raw_trace(tmp_path: Path) -> None:
    profile = probe.write_profile(tmp_path)
    payload = {"trace_input": str(profile), **IDS, **HINTS}
    result = _digested(payload, tmp_path)
    warned = "; ".join(warning["message"] for warning in result["trace_health_warnings"])

    output = trace_tool().output(result, ToolRequest("trace", "b1", payload))

    assert warned and output.summary == (
        f"trace digested | the digest warns ({warned}): what it lacks, the raw trace {result['analysed_trace']} "
        "holds, where your sandbox shows it"
    )


@pytest.mark.parametrize(
    ("payload", "error_class", "error"),
    [
        ({"split_conc": "1.5"}, "invalid_workload_hint", "split_conc='1.5' is not a CONC value"),
        ({"split_isl": "none"}, "invalid_workload_hint", "split_isl='none' is not a ISL value"),
        ({"split_osl": "-4"}, "invalid_workload_hint", "split_osl='-4' is not a OSL value"),
    ],
)
async def test_a_workload_hint_that_is_no_such_value_fails_the_job_by_name_with_these_fields(
    tmp_path: Path, payload: dict[str, str], error_class: str, error: str
) -> None:
    params = {"trace_input": str(probe.write_profile(tmp_path)), **HINTS, **payload}

    result = await trace_handler(dict(params), session_dir=tmp_path / "job")
    output = await trace_tool().run(ToolRequest("trace", "b1", {**params, **IDS}), tmp_path / "work")

    assert result == {"status": "failed", "tool": "trace", "error_class": error_class, "error": error}
    assert (output.ok, output.summary, dict(output.result)) == (False, error, result)
    assert (output.commit_id, output.op_shares) == ("", {})


@pytest.mark.parametrize(
    ("variable", "raw", "hint"),
    [
        ("CONC", " 64 ", "64"),
        ("CONC", 64.0, "64"),
        ("ISL", "1024.5", "1024.5"),
        ("OSL", 64, "64"),
        ("CONC", "0", None),
        ("ISL", "inf", None),
        ("ISL", "nan", None),
    ],
)
def test_a_workload_value_is_spelled_as_a_whole_number_where_it_is_one(variable: str, raw: object, hint: str) -> None:
    assert split_hint(variable, raw) == hint


LOG = """startup
IREE HAL device statistics:
session=1 dispatch kernel_A count=3 total=3000 ns avg=1000 ns
session=1 dispatch kernel_B count=2 total=0.001 s avg=500 us
session=2 dispatch kernel_A count=1 total=997 us avg=997 us
session=2 dispatch kernel_C count=4 total=2.00 ms avg=0.50 ms
"""
CARD = GpuCard("test", "", "", None, 0, 640, None)
#: The digest of ``LOG`` for two requests of 512 prompt and 128 output tokens on a card of 640 GB/s.
DIGEST = (
    "Loom HAL: 4.000 ms summed dispatch time (not wall time). HAL times cover the whole server lifetime, not separate "
    "prefill and decode windows.\n"
    "Undrafted decode bandwidth model: 33907.5 tok/s at batch 2, ISL/OSL 512/128, 640 GB/s. Assumes one full target "
    "GGUF read (1024 bytes, including metadata) per step, 16-bit KV for 8 attention layers, one output per sequence. "
    "Excludes recurrent state, compute, prefill and drafting. Not measured TPS or a ceiling for speculative decode.\n"
    "50.00%  2.0000 ms  4 calls  kernel_C\n"
    "25.00%  1.0000 ms  4 calls  kernel_A\n"
    "25.00%  1.0000 ms  2 calls  kernel_B"
)


async def test_a_dispatch_table_s_digest_its_table_and_its_result_are_these(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _capture(tmp_path, LOG)
    monkeypatch.setattr("hyperloom.toolbox.tools.trace.session_card", lambda: CARD)

    output = await trace_tool().run(_request(tmp_path), tmp_path / "analysis")

    result = output.result
    assert list(result) == [
        "status",
        "tool",
        "trace_input",
        "workload_hints",
        "analysed_trace",
        "digest",
        "digest_md_path",
        "ops_csv_path",
        "dispatch_ms",
        "window_degraded_reason",
        "duration_sec",
    ]
    assert result["digest"] == DIGEST
    assert result["analysed_trace"] == str(tmp_path / "profile" / HAL_TRACE)
    assert result["workload_hints"] == {"split_conc": "2", "split_isl": "512", "split_osl": "128"}
    assert result["digest_md_path"] == str(tmp_path / "analysis" / "trace" / "digest.md")
    assert result["ops_csv_path"] == str(tmp_path / "analysis" / "trace" / "dispatches.csv")
    assert Path(result["digest_md_path"]).read_text(encoding="utf-8") == DIGEST + "\n"
    assert Path(result["ops_csv_path"]).read_bytes() == (
        b"dispatch,count,total_ms,dispatch_percent\r\n"
        b"kernel_C,4,2.0,50.0\r\n"
        b"kernel_A,4,1.0,25.0\r\n"
        b"kernel_B,2,1.0,25.0\r\n"
    )
    assert result["window_degraded_reason"] == (
        "HAL times cover the whole server lifetime, not separate prefill and decode windows"
    )
    assert output.summary == (
        "trace digested | the trace digest gives no op shares (HAL times cover the whole server lifetime, not "
        "separate prefill and decode windows)"
    )


def _table(tmp_path: Path, text: str) -> ToolRequest:
    """A request for the digest of a profile whose dispatch table holds ``text``."""
    (tmp_path / "profile").mkdir()
    (tmp_path / "profile" / HAL_TRACE).write_text(text, encoding="utf-8")
    return _request(tmp_path)


@pytest.mark.parametrize(
    ("table", "error"),
    [
        ("[]", "Cannot read {path}: expected a dispatch table"),
        ('{"dispatches": []}', "Cannot read {path}: expected a dispatch table"),
        ('{"dispatches": {"": {"count": 1, "total_ms": 1}}}', "invalid dispatch"),
        ('{"dispatches": {"k": 3}}', "invalid dispatch"),
        ('{"dispatches": {"k": {"count": 0, "total_ms": 1}}}', "invalid dispatch count or duration"),
        ('{"dispatches": {"k": {"count": true, "total_ms": 1}}}', "invalid dispatch count or duration"),
        ('{"dispatches": {"k": {"count": 1, "total_ms": "1"}}}', "invalid dispatch count or duration"),
        ('{"dispatches": {"k": {"count": 1, "total_ms": 0}}}', "no positive dispatch time"),
        ('{"dispatches": {}}', "no positive dispatch time"),
    ],
)
async def test_a_dispatch_table_that_cannot_be_digested_fails_the_job_with_these_words(
    tmp_path: Path, table: str, error: str
) -> None:
    output = await trace_tool().run(_table(tmp_path, table), tmp_path / "analysis")

    assert not output.ok and output.result == {
        "status": "failed",
        "tool": "trace",
        "error_class": "invalid_dispatch_profile",
        "error": error.format(path=tmp_path / "profile" / HAL_TRACE),
    }


async def test_a_compressed_dispatch_table_that_is_cut_short_fails_the_job_by_name(tmp_path: Path) -> None:
    (tmp_path / "profile").mkdir()
    whole = gzip.compress(b'{"dispatches": {"k": {"count": 1, "total_ms": 1}}}')
    (tmp_path / "profile" / (HAL_TRACE + ".gz")).write_bytes(whole[:-6])

    output = await trace_tool().run(_request(tmp_path), tmp_path / "analysis")

    assert (output.ok, output.result["error_class"]) == (False, "invalid_dispatch_profile")
    assert output.result["error"].startswith(f"Cannot read {tmp_path / 'profile' / (HAL_TRACE + '.gz')}: ")


@pytest.mark.parametrize(
    "geometry",
    [
        {"archive_bytes": 1024, "kv_layers": 0, "kv_heads": 4, "head_dim": 256},
        {"archive_bytes": 1024.0, "kv_layers": 8, "kv_heads": 4, "head_dim": 256},
        {"archive_bytes": 1024, "kv_layers": 8, "kv_heads": 4},
        [1024, 8, 4, 256],
    ],
)
async def test_a_geometry_that_is_not_four_positive_whole_numbers_gives_no_bandwidth_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, geometry: object
) -> None:
    table = {"dispatches": {"k": {"count": 1, "total_ms": 1}}, "dense_geometry": geometry}
    monkeypatch.setattr("hyperloom.toolbox.tools.trace.session_card", lambda: CARD)

    output = await trace_tool().run(_table(tmp_path, json.dumps(table)), tmp_path / "analysis")

    assert output.ok and output.result["digest"].splitlines()[1:] == ["100.00%  1.0000 ms  1 calls  k"]


def _shares_result(tmp_path: Path, **fields: Any) -> dict[str, Any]:
    table = tmp_path / "kernel_shares.csv"
    table.write_text("name,Percentage (%)\nkernel_gemm_0,60.5\nreshape_and_cache_flash,39.5\n", encoding="utf-8")
    return {KERNEL_SHARES_KEY: str(table), **fields}


def test_the_summary_says_which_window_stands_for_the_wave_alone(tmp_path: Path) -> None:
    result = _shares_result(
        tmp_path, phase_note="decode stands for the wave", excluded_events=2, excluded_claimed_ms=1.5
    )
    request = ToolRequest("trace", "b1", {"commit_id": " c1 ", "profile_request_id": " p1 "})

    noted = with_op_shares(ToolOutput(result, "trace analysed"), request)

    assert noted.summary == (
        "trace analysed | decode stands for the wave | 2 GPU events the profiler misreported (claiming 1.5 ms) are left "
        "out of the shares"
    )
    assert (noted.commit_id, noted.profile_request_id) == ("c1", "p1")
    assert noted.op_shares == {"kernel_gemm_0": 60.5, "reshape_and_cache_flash": 39.5}


def test_an_output_that_failed_or_whose_request_names_no_commit_is_left_as_it_is(tmp_path: Path) -> None:
    result = _shares_result(tmp_path, window_degraded_reason="kernels fill 0.6% of the span")
    failed = ToolOutput(result, "no trace", ok=False)
    unnamed = ToolOutput(result, "trace analysed")

    assert with_op_shares(failed, ToolRequest("trace", "b1", {"commit_id": "c1"})) is failed
    assert with_op_shares(unnamed, ToolRequest("trace", "b1", {"commit_id": " "})) is unnamed


def test_a_share_table_that_cannot_be_read_gives_no_shares_and_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    table = tmp_path / "kernel_shares.csv"
    table.write_bytes(b"name,Percentage (%)\n\xff\xfe,5\n")

    with caplog.at_level(logging.WARNING):
        shares = read_op_shares({KERNEL_SHARES_KEY: str(table)})

    assert shares == {}
    assert [record.getMessage() for record in caplog.records] == ["op shares not read: kernel_shares.csv is unreadable"]


def test_a_share_table_that_is_not_there_gives_no_shares_and_nothing_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        shares = read_op_shares({KERNEL_SHARES_KEY: str(tmp_path / "nowhere" / "kernel_shares.csv")})

    assert shares == {} and caplog.records == []


def test_a_point_that_names_no_lengths_is_weighted_by_the_measured_ones_the_request_carries(tmp_path: Path) -> None:
    measured = {
        "split_conc": "64",
        "measured_isl": "7600",
        "measured_osl": "100",
        "measured_lengths_source": "the AgentX baseline's computed prompt tokens per request",
    }
    profile = probe.write_profile(tmp_path)

    weighted = _digested({"trace_input": str(profile), **IDS, **measured}, tmp_path)
    unweighted = _digested({"trace_input": str(profile), **IDS, "split_conc": "64"}, tmp_path / "other")

    assert weighted["workload_hints"] == measured and list(weighted["workload_hints"]) == list(measured)
    assert not weighted["window_degraded_reason"] and set(weighted["phase_fractions"]) == {"prefill", "decode"}
    assert unweighted["workload_hints"] == {"split_conc": "64"} and unweighted["window_degraded_reason"]


def test_the_lengths_a_baseline_measured_and_what_they_are_are_spelled_like_this() -> None:
    split = baseline_lengths(READING, PrefixCacheReading(1000.0, 950.0))
    unsplit = baseline_lengths(READING, None)

    assert split == {
        "measured_isl": "7600",
        "measured_osl": "100",
        "measured_lengths_source": (
            "the AgentX baseline's computed prompt tokens per request, 7600 (152000 less the 95.0% its prefix cache "
            "served), and its 100 output tokens per request"
        ),
    }
    assert unsplit == {
        "measured_isl": "152000",
        "measured_osl": "100",
        "measured_lengths_source": (
            "the AgentX baseline's mean prompt and output tokens per request, 152000 and 100; its rounds record no "
            "prefix-cache split, so the cached prefix counts as prefill work"
        ),
    }
    assert list(split) == ["measured_isl", "measured_osl", "measured_lengths_source"]
    assert baseline_lengths({**READING, "completed_requests": 0.0}, None) == {}
    assert baseline_lengths({**READING, "input_throughput": 1234.5678}, None)["measured_isl"] == "123457"
