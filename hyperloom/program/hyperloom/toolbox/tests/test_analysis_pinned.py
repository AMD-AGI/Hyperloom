# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The request an analysis is started with, and each refusal of one, word for word.

``analysis_request`` is what the toolbox builds a tool request from: the parameters it adds to the caller's are what the
tool reads, and the code and reason of a refusal cross the MCP boundary to the agent as they are."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.blackboard.interfaces import NotRecorded, UnknownRequest
from hyperloom.contracts.blackboard.records import BaselineRecord, TestRecord
from hyperloom.contracts.measurement import Purpose, TestKind, TestResult, Validity
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.toolbox.analysis import AnalysisAsk, analysis_request
from hyperloom.toolbox.tests.helpers import PARENT, FakeRepo, req
from hyperloom.toolbox.tests.test_analysis_route import AGENTX_POINT, AGENTX_READING, POINT
from hyperloom.toolbox.tools.base import ToolRequest

LANDED = "tests/p1/attempt-1"
TRACE = f"{LANDED}/profile"
KNOB = {"knob": "mmvq_nwarps_rdna3", "shapes": [[64, 128]]}


def _profile(request_id: str = "p1", **result: Any) -> TestRecord:
    """The record of a measured PROFILE test of another branch, on the commit every branch's head is at."""
    request = replace(req("b2", purpose=Purpose.PROFILE, kind=TestKind.PROFILE), request_id=request_id)
    return TestRecord(request, TestResult(request_id=request_id, validity=Validity.SUCCEEDED, **result))


class Records:
    """The blackboard's record lookups over ``profiles`` of the head commit, with or without a ``baseline``."""

    def __init__(self, *profiles: TestRecord, baseline: BaselineRecord | None = None) -> None:
        self._profiles, self._baseline = profiles, baseline

    async def profiles(self, commit_id: str) -> tuple[TestRecord, ...]:
        return self._profiles if commit_id == PARENT else ()

    async def baseline(self) -> BaselineRecord:
        if self._baseline is None:
            raise NotRecorded("no baseline")
        return self._baseline

    async def record(self, request_id: str) -> TestRecord:
        raise UnknownRequest(request_id)


def _session(tmp_path: Path, point: str = POINT) -> Path:
    """A session directory where the profile test landed its trace and the one point it ran."""
    session = tmp_path / "session"
    (session / TRACE).mkdir(parents=True)
    (session / LANDED / "variant_00_test").mkdir()
    (session / LANDED / "variant_00_test" / "config.yaml").write_text(point, encoding="utf-8")
    return session


async def test_a_trace_request_is_the_caller_s_parameters_then_the_commit_the_profile_its_trace_and_its_workload(
    tmp_path: Path,
) -> None:
    session = _session(tmp_path)
    records = Records(_profile("p0"), _profile(profile_location=TRACE, output_dir=LANDED))

    request = await analysis_request(FakeRepo(), records, AnalysisAsk("b1", "trace", {"note": "mine"}, "p1"), session)

    assert request == ToolRequest(
        "trace",
        "b1",
        {
            "note": "mine",
            "commit_id": PARENT,
            "profile_request_id": "p1",
            "trace_input": str((session / TRACE).resolve()),
            "split_conc": "4",
            "split_isl": "256",
            "split_osl": "64",
        },
    )
    assert list(request.params) == [
        "note",
        "commit_id",
        "profile_request_id",
        "trace_input",
        "split_conc",
        "split_isl",
        "split_osl",
    ]


async def test_without_a_session_directory_the_trace_location_is_passed_on_as_the_record_holds_it() -> None:
    records = Records(_profile(profile_location=TRACE, output_dir=LANDED))

    request = await analysis_request(FakeRepo(), records, AnalysisAsk("b1", "trace", {}, "p1"))

    assert dict(request.params) == {"commit_id": PARENT, "profile_request_id": "p1", "trace_input": TRACE}


async def test_a_knob_tune_request_is_the_caller_s_parameters_alone() -> None:
    request = await analysis_request(None, None, AnalysisAsk("b1", "knob_tune", KNOB))  # type: ignore[arg-type]

    assert request == ToolRequest("knob_tune", "b1", KNOB)


class _NoHead(FakeRepo):
    async def head(self, branch: str) -> str:
        return ""


class _UnreadableHead(FakeRepo):
    async def head(self, branch: str) -> str:
        raise KeyError(branch)


@pytest.mark.parametrize(
    ("repo", "records", "ask", "code", "reason"),
    [
        (
            FakeRepo(),
            Records(),
            AnalysisAsk("b1", "profile", {}, "p1"),
            "tool_not_allowed",
            "a specialist starts only trace and knob_tune here, not 'profile'",
        ),
        (
            FakeRepo(),
            Records(),
            AnalysisAsk("b1", "trace", {"trace_input": "/etc", "commit_id": "c9", "measured_isl": "1"}, "p1"),
            "server_owned_param",
            "commit_id, measured_isl, trace_input in params is set by the server (from the branch's own commit, or "
            "the profile test it names), not by the caller",
        ),
        (
            FakeRepo(),
            Records(),
            AnalysisAsk("b1", "knob_tune", {**KNOB, "split_conc": "4"}),
            "server_owned_param",
            "split_conc in params is set by the server (from the branch's own commit, or the profile test it names), "
            "not by the caller",
        ),
        (
            FakeRepo(),
            Records(),
            AnalysisAsk("b1", "trace", {}),
            "profile_required",
            "trace reads the trace of a profile test: name the profile test with profile_request_id",
        ),
        (
            _UnreadableHead(),
            Records(),
            AnalysisAsk("b1", "trace", {}, "p1"),
            "commit_unknown",
            "the head commit of branch 'b1' cannot be read: 'b1'",
        ),
        (
            _NoHead(),
            Records(),
            AnalysisAsk("b1", "trace", {}, "p1"),
            "commit_unknown",
            "branch 'b1' has no head commit",
        ),
        (
            FakeRepo(),
            Records(_profile("p0")),
            AnalysisAsk("b1", "trace", {}, "p1"),
            "profile_request_unverified",
            "'p1' is not a profile test of c0, the head commit of branch 'b1'",
        ),
        (
            FakeRepo(),
            None,
            AnalysisAsk("b1", "trace", {}, "p1"),
            "profile_request_unverified",
            "'p1' is not a profile test of c0, the head commit of branch 'b1'",
        ),
        (
            FakeRepo(),
            Records(_profile()),
            AnalysisAsk("b1", "trace", {}, "p1"),
            "profile_without_trace",
            "profile test 'p1' left no trace location to analyse",
        ),
        (
            FakeRepo(),
            Records(replace(_profile(), result=None)),
            AnalysisAsk("b1", "trace", {}, "p1"),
            "profile_without_trace",
            "profile test 'p1' left no trace location to analyse",
        ),
        (
            FakeRepo(),
            Records(_profile(profile_location="../outside")),
            AnalysisAsk("b1", "trace", {}, "p1"),
            "profile_without_trace",
            "the trace location of profile test 'p1' leaves the session",
        ),
        (
            FakeRepo(),
            Records(),
            AnalysisAsk("b1", "knob_tune", KNOB, "p1"),
            "invalid_request",
            "knob_tune reads no profile test: leave profile_request_id out",
        ),
        (
            FakeRepo(),
            Records(),
            AnalysisAsk("b1", "knob_tune", {**KNOB, "rounds": "3"}),
            "invalid_request",
            "rounds and copies are whole numbers",
        ),
    ],
    ids=[
        "another-tool",
        "parameters-of-the-server",
        "a-workload-hint-for-a-sweep",
        "no-profile-test-named",
        "head-unreadable",
        "no-head",
        "another-profile-test",
        "no-records",
        "no-trace-location",
        "no-result",
        "location-outside-the-session",
        "a-profile-test-for-a-sweep",
        "a-sweep-no-toolbox-runs",
    ],
)
async def test_each_refusal_has_this_code_and_says_these_words(
    tmp_path: Path, repo: FakeRepo, records: Records | None, ask: AnalysisAsk, code: str, reason: str
) -> None:
    with pytest.raises(RequestRejected) as refused:
        await analysis_request(repo, records, ask, tmp_path)  # type: ignore[arg-type]

    assert (str(refused.value.code), refused.value.reason) == (code, reason)


async def test_a_point_file_over_a_mebibyte_is_not_read_for_the_workload(tmp_path: Path) -> None:
    session = _session(tmp_path, POINT + "#" * (1 << 20) + "\n")
    records = Records(_profile(profile_location=TRACE, output_dir=LANDED))

    request = await analysis_request(FakeRepo(), records, AnalysisAsk("b1", "trace", {}, "p1"), session)

    assert not [key for key in request.params if key.startswith("split_")]


async def test_a_baseline_whose_tests_the_blackboard_does_not_hold_gives_lengths_without_a_cache_split(
    tmp_path: Path,
) -> None:
    session = _session(tmp_path, AGENTX_POINT)
    baseline = BaselineRecord(PARENT, AGENTX_READING, {}, {}, ("gone",))
    records = Records(_profile(profile_location=TRACE, output_dir=LANDED), baseline=baseline)

    request = await analysis_request(FakeRepo(), records, AnalysisAsk("b1", "trace", {}, "p1"), session)

    assert (request.params["split_conc"], request.params["measured_isl"], request.params["measured_osl"]) == (
        "16",
        "152000",
        "100",
    )
    assert request.params["measured_lengths_source"] == (
        "the AgentX baseline's mean prompt and output tokens per request, 152000 and 100; its rounds record no "
        "prefix-cache split, so the cached prefix counts as prefill work"
    )
    assert list(request.params)[2:] == [
        "trace_input",
        "split_conc",
        "measured_isl",
        "measured_osl",
        "measured_lengths_source",
    ]
