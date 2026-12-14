# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``trace`` tool digests the trace a profile test left into the files it names and the op shares its pointer
carries; a trace input that is not there fails the job by name.

The profile is the probe's two eager prefill steps followed by its four decode steps served as graph replays
(``final_probe.py``), with the graph capture beside it, as in the digest's own tests.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hyperloom.trace_analysis.hl_trace.tests import final_probe as probe
from hyperloom_multibranch.toolbox.tools import ToolRequest, trace_tool
from hyperloom_multibranch.toolbox.tools.trace import trace_handler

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


def test_a_trace_input_that_is_not_there_fails_by_name(tmp_path: Path) -> None:
    result = asyncio.run(trace_handler({"trace_input": str(tmp_path / "nowhere")}, session_dir=tmp_path / "job"))

    assert (result["status"], result["error_class"]) == ("failed", "trace_input_missing")
    assert not trace_tool().output(result, ToolRequest("trace", "b1", {"trace_input": "/nowhere"})).ok
