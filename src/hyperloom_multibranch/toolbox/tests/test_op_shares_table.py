# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The op shares are a complete per-op (or per-kernel) GPU time table, not the few optimisation tasks of TraceLens' report.

``data/tracelens_ops_summary.csv`` is a synthetic table with the columns and rows of a TraceLens perf report's
``ops_summary.csv`` (an SGLang server at TP2, one steady-state window), its times made up so that the shares are round.
The shares are read from the kernel table the report names (here a copy of it), never from the ops summary. A report
marked degraded keeps the report's kernel shares, and its tool summary says they are kernel shares; a kernel table the
report found hollow gives none.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom_multibranch.contracts.blackboard.records import MAX_OP_SHARES
from hyperloom_multibranch.toolbox.tools import ToolOutput, ToolRequest
from hyperloom_multibranch.toolbox.tools.executor_tool import _copy_back
from hyperloom_multibranch.toolbox.tools.op_shares import (
    ANALYSIS_JSON,
    DEGRADED_NOTICE,
    KERNEL_SHARES_KEY,
    KERNEL_SHARES_NOTICE,
    OPS_SUMMARY,
    read_op_shares,
    with_op_shares,
)

FIXTURE = Path(__file__).parent / "data" / "tracelens_ops_summary.csv"


def _report(directory: Path, table: Path = FIXTURE, info: dict[str, Any] | None = None) -> dict[str, str]:
    (directory / OPS_SUMMARY).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(table, directory / OPS_SUMMARY)
    shutil.copy(table, directory / "kernel_shares.csv")
    (directory / ANALYSIS_JSON).write_text(json.dumps({"report_info": info or {"mode": "agentic"}}))
    (directory / "analysis.md").write_text("report")
    return {"analysis_md_path": str(directory / "analysis.md"), KERNEL_SHARES_KEY: str(directory / "kernel_shares.csv")}


def test_the_full_table_sums_to_the_whole_gpu_time_with_gemm_and_attention_present(tmp_path: Path) -> None:
    shares = read_op_shares(_report(tmp_path))
    assert sum(shares.values()) == pytest.approx(100.0, abs=0.01)
    assert shares["aten::mm"] == pytest.approx(25.0)
    assert shares["aiter::mha_batch_prefill"] == pytest.approx(2.5)
    assert max(shares, key=shares.__getitem__) == "aten::mm"
    assert shares["aten::copy_"] == pytest.approx(20.0)


def test_only_the_largest_ops_are_kept(tmp_path: Path) -> None:
    result = _report(tmp_path)
    top = read_op_shares(result, limit=3)
    assert list(top) == ["aten::mm", "aten::copy_", "aten::mul"]


def test_a_table_longer_than_the_cap_is_trimmed_to_the_cap(tmp_path: Path) -> None:
    table = tmp_path / "long.csv"
    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "Percentage (%)"])
        writer.writerows((f"op{i:03d}", 1.0 + i / 1000) for i in range(MAX_OP_SHARES + 10))
    shares = read_op_shares(_report(tmp_path, table))
    assert len(shares) == MAX_OP_SHARES
    assert "op000" not in shares and f"op{MAX_OP_SHARES + 9:03d}" in shares


def test_an_op_listed_twice_has_its_rows_summed_and_unreadable_rows_are_skipped(tmp_path: Path) -> None:
    table = tmp_path / "dup.csv"
    table.write_text("name,Percentage (%)\naten::mm,10\naten::mm,5.5\naten::bad,n/a\n,3\n")
    assert read_op_shares(_report(tmp_path, table)) == {"aten::mm": 15.5}


def test_a_report_without_the_table_gives_no_shares(tmp_path: Path) -> None:
    result = _report(tmp_path)
    (tmp_path / "kernel_shares.csv").unlink()
    assert read_op_shares(result) == {}


def test_the_table_is_copied_back_from_the_scratch_directory_with_the_report(tmp_path: Path) -> None:
    scratch, workdir = tmp_path / "scratch", tmp_path / "work"
    scratch.mkdir()
    result = _report(scratch)
    out = _copy_back(result, scratch, workdir)
    landed = Path(out["analysis_md_path"])
    assert landed.is_relative_to(workdir)
    assert (landed.parent / OPS_SUMMARY).is_file() and (landed.parent / ANALYSIS_JSON).is_file()
    assert sum(read_op_shares(out).values()) == pytest.approx(100.0, abs=0.01)


def _kernel_table(directory: Path) -> Path:
    table = directory / "kernel_shares.csv"
    table.write_text(
        "name,Percentage (%),total_time_ms,count\nkernel_gemm_0,60.5,3.0,160\nreshape_and_cache_flash,39.5,2.0,40\n"
    )
    return table


def test_a_result_naming_a_kernel_table_has_its_shares_read_from_it_not_from_the_ops_summary_beside_the_report(
    tmp_path: Path,
) -> None:
    result = {**_report(tmp_path), KERNEL_SHARES_KEY: str(_kernel_table(tmp_path))}
    assert read_op_shares(result) == {"kernel_gemm_0": 60.5, "reshape_and_cache_flash": 39.5}


@pytest.mark.parametrize("named", ["", None, "nowhere/kernel_shares.csv"])
def test_a_result_whose_kernel_table_is_empty_or_missing_gives_no_shares_even_beside_an_ops_summary(
    tmp_path: Path, named: str | None
) -> None:
    result = {**_report(tmp_path), KERNEL_SHARES_KEY: named}
    assert (tmp_path / OPS_SUMMARY).is_file() and read_op_shares(result) == {}


def test_the_kernel_table_is_copied_back_from_the_scratch_directory_and_read_there(tmp_path: Path) -> None:
    scratch, workdir = tmp_path / "scratch", tmp_path / "work"
    scratch.mkdir()
    out = _copy_back({**_report(scratch), KERNEL_SHARES_KEY: str(_kernel_table(scratch))}, scratch, workdir)
    assert Path(out[KERNEL_SHARES_KEY]).is_relative_to(workdir)
    assert read_op_shares(out) == {"kernel_gemm_0": 60.5, "reshape_and_cache_flash": 39.5}


def test_the_summary_says_how_many_misreported_events_the_shares_leave_out(tmp_path: Path) -> None:
    result = {KERNEL_SHARES_KEY: str(_kernel_table(tmp_path)), "excluded_events": 6, "excluded_claimed_ms": 2.59}
    request = ToolRequest("tracelens", "b1", {"commit_id": "c1"})
    noted = with_op_shares(ToolOutput(result, "trace analysed"), request)
    assert (
        noted.summary
        == "trace analysed | 6 GPU events the profiler misreported (claiming 2.59 ms) are left out of the shares"
    )
    quiet = with_op_shares(ToolOutput({**result, "excluded_events": 0}, "trace analysed"), request)
    assert quiet.summary == "trace analysed" and quiet.op_shares


FALLBACK_WARNING = "graph-under-recorded (graph-replay fraction 100%)"
REQUEST = ToolRequest(tool="tracelens", branch="b1", params={"commit_id": "c1", "profile_request_id": "p1"})


def test_a_degraded_report_keeps_the_report_routes_kernel_shares_and_says_they_are_kernel_shares(
    tmp_path: Path,
) -> None:
    info = {"mode": "deterministic-fallback", "trace_quality": "poor", "warnings": [FALLBACK_WARNING]}
    (tmp_path / ANALYSIS_JSON).write_text(json.dumps({"report_info": info}))
    (tmp_path / "analysis.md").write_text("report")
    table = tmp_path / "kernel_shares.csv"
    table.write_text("name,Percentage (%)\nCijk_gemm,61.5\npaged_attention,20.0\n", encoding="utf-8")
    result = {"analysis_md_path": str(tmp_path / "analysis.md"), "kernel_shares_path": str(table)}
    routed = ToolOutput(result=result, summary="analysed")

    output = with_op_shares(routed, REQUEST)

    assert output.op_shares == {"Cijk_gemm": 61.5, "paged_attention": 20.0} and output.commit_id == "c1"
    assert KERNEL_SHARES_NOTICE in output.summary and FALLBACK_WARNING in output.summary
    assert DEGRADED_NOTICE not in output.summary
    hollow = replace(routed, result={**routed.result, "window_degraded_reason": "kernels fill 0.6% of the span"})
    withheld = with_op_shares(hollow, REQUEST)
    assert not withheld.op_shares and "kernels fill 0.6% of the span" in withheld.summary
