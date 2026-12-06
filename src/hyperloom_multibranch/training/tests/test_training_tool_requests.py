# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What ``start_analysis`` accepts for the tools of a training node's idle slots (``kernel_check``, ``gpu_run``,
``gemm_tune``): the candidate they run (a parent commit and a delta), and the refusals of a request that names none."""

import pytest

from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.toolbox.analysis import AnalysisAsk, analysis_request

DELTA = {"components": []}


async def _request(tool: str, params: dict, profile: str = ""):
    return await analysis_request(None, None, AnalysisAsk("b1", tool, params, profile))  # type: ignore[arg-type]


async def test_each_tool_runs_the_candidate_its_parent_commit_and_delta_name():
    check = await _request("kernel_check", {"parent_commit": "c0", "delta": DELTA})
    run = await _request("gpu_run", {"parent_commit": "c0", "command": "python bench.py"})
    tune = await _request("gemm_tune", {"parent_commit": "c0", "delta": DELTA})
    assert check.params == {"parent_commit": "c0", "delta": DELTA, "selectors": [], "timing": True}
    assert run.params == {"parent_commit": "c0", "delta": {}, "command": "python bench.py", "timeout_minutes": 15}
    assert tune.params == {"parent_commit": "c0", "delta": DELTA} and tune.branch == "b1"


@pytest.mark.parametrize(
    ("tool", "params", "profile", "reason"),
    [
        ("kernel_check", {"parent_commit": "c0"}, "", "give its delta"),
        ("kernel_check", {"parent_commit": "c0", "delta": DELTA, "selectors": "t.py"}, "", "list of tests"),
        ("gpu_run", {"command": "true"}, "", "name its parent_commit"),
        ("gpu_run", {"parent_commit": "c0", "command": "true", "timeout_minutes": 61}, "", "from 1 to 60"),
        ("gpu_run", {"parent_commit": "c0"}, "", "shell command"),
        ("gemm_tune", {"delta": DELTA}, "", "name its parent_commit"),
        ("gemm_tune", {"parent_commit": "c0", "delta": "x"}, "", "delta is the candidate's delta"),
        ("gemm_tune", {"parent_commit": "c0"}, "p1", "reads no profile test"),
    ],
    ids=[
        "check-without-delta",
        "check-selectors-not-a-list",
        "run-without-parent",
        "run-too-long",
        "run-without-command",
        "tune-without-parent",
        "tune-delta-not-a-mapping",
        "tune-of-a-profile",
    ],
)
async def test_a_request_without_a_candidate_to_run_is_refused_with_its_reason(tool, params, profile, reason):
    with pytest.raises(RequestRejected, match=reason):
        await _request(tool, params, profile)
