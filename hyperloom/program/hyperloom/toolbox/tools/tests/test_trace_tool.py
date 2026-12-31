# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``trace`` tool digests the trace a profile test left into the files it names and the op shares its pointer
carries; a trace input that is not there fails the job by name.

The profile is the probe's two eager prefill steps followed by its four decode steps served as graph replays
(``final_probe.py``), with the graph capture beside it, as in the digest's own tests.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from hyperloom.trace_analysis.hl_trace.tests import final_probe as probe
from hyperloom.trace_analysis.hl_trace.tests.test_digest import module_naming_step
from hyperloom.toolbox.tools.base import ToolRequest
from hyperloom.toolbox.tools.trace import trace_handler, trace_tool

HINTS = {"split_conc": "64", "split_isl": "1024", "split_osl": "1024"}


@pytest.fixture
def profile(tmp_path: Path) -> Path:
    return probe.write_profile(tmp_path)


def test_a_profile_is_digested_into_the_files_it_names_and_its_pointer_carries_the_op_shares(
    profile: Path, tmp_path: Path
) -> None:
    payload = {"trace_input": str(profile), "commit_id": "c9", "profile_request_id": "req-4", **HINTS}

    result = asyncio.run(trace_handler(payload, session_dir=tmp_path / "job"))

    assert result["status"] == "ok" and result["workload_hints"] == HINTS
    for key in ("digest_md_path", "ops_csv_path", "trace_digest_path", "kernel_shares_path"):
        assert Path(result[key]).is_file(), key
    assert result["digest"] == Path(result["digest_md_path"]).read_text(encoding="utf-8"), (
        "a sandbox may not show the file"
    )
    assert not result["window_degraded_reason"] and set(result["phase_fractions"]) == {"prefill", "decode"}
    assert result["trace_health_warnings"], "the synthetic trace records no host op, so the digest warns"

    output = trace_tool().output(result, ToolRequest("trace", "b1", payload))

    assert output.ok and (output.commit_id, output.profile_request_id) == ("c9", "req-4")
    assert output.op_shares and sum(output.op_shares.values()) <= 100.0 + 1e-6
    assert f"the raw trace {result['analysed_trace']} holds" in output.summary


def test_a_trace_that_holds_a_sample_of_the_steps_gets_no_timeline_and_its_coverage_phase_by_phase(
    tmp_path: Path,
) -> None:
    """A timeline adds up all steps, and the sample holds every prefill step and one decode step in 64. The kernels of the
    second decode step's graph could not be labelled."""
    trace = tmp_path / "rank0.json"
    events = [
        *module_naming_step("step[EXTEND bs=1 toks=16]", 0.0, "hipLaunchKernel"),
        *module_naming_step("step[DECODE bs=1]", 100.0, "hipGraphLaunch [node 0]", unrecorded_us=3_100.0),
        *module_naming_step("step[DECODE bs=1]", 3_300.0, "hipGraphLaunch [node 0]", module=None),
    ]
    trace.write_text(json.dumps({"traceEvents": events}))

    result = asyncio.run(trace_handler({"trace_input": str(trace)}, session_dir=tmp_path / "job"))

    assert result["status"] == "ok" and result["coverage"] is None, result
    assert "GPU span" not in result["digest"] and "- decode 2 steps, 0.09 ms GPU per step" in result["digest"]
    assert "graph_labelled covers 50% of the decode kernel time, under 90%" in result["digest"]
    summary = json.loads(Path(result["trace_digest_path"]).read_text())
    assert summary["timeline"] is None and summary["coverage"] is None
    shares = {name: phase["coverage"]["with_module"] for name, phase in summary["phases"].items()}
    assert shares == {"prefill": 1.0, "decode": 0.5}


def test_a_trace_input_that_is_not_there_fails_by_name(tmp_path: Path) -> None:
    result = asyncio.run(trace_handler({"trace_input": str(tmp_path / "nowhere")}, session_dir=tmp_path / "job"))

    assert (result["status"], result["error_class"]) == ("failed", "trace_input_missing")
    assert not trace_tool().output(result, ToolRequest("trace", "b1", {"trace_input": "/nowhere"})).ok
