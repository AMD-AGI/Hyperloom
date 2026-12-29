# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The specialist tools on a running MCP service: real HTTP requests, the local blackboard behind them."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.contracts.measurement import Purpose, TestRequest
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.mcp.server import (
    McpServer,
)
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom.contracts.blackboard.records import StartupBrief
from hyperloom.contracts.toolbox import (
    Backpressure,
    BuildState,
    BuildStatus,
    CancelOutcome,
    QueueState,
    RequestRejected,
    TestProgress,
    WorkloadKind,
)
from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.tests.factories import TTL, FakeClock, delta, intent, request, result
from hyperloom.blackboard.tests.sessions import Writers, scripted_session
from hyperloom.common.tests.handed_names import knob_words_named, pull_requests_named, server_options_named
from hyperloom.toolbox import mcp_tools
from hyperloom.toolbox.analysis import ANALYSIS_TOOLS
from hyperloom.toolbox.mcp_tools import (
    REPLY_INBOX_HEADER,
    REPLY_INBOX_LINES,
    SPECIALIST_TOKEN_ENV,
    WAIT_TEST_MAX_SECONDS,
    McpSpecialistTokens,
    jsonable,
    SpecialistToolOptions,
    register_specialist_tools,
    wait_budget,
)

CLAIM = {"parent_commit": "c1", "target": "attention", "mechanism": "flash decode", "layer": "source"}


class FakeToolbox:
    def __init__(self) -> None:
        self.submitted: list[TestRequest] = []
        self.cancelled: list[str] = []
        self.refuse: Exception | None = None
        self.progress_of: dict[str, TestProgress] = {}
        self.state = QueueState(queued_by_priority={0: 1, 1: 2, 2: 0, 3: 0, 4: 0}, running_by_branch={"s1": 1})

    async def submit_test(self, request: TestRequest) -> str:
        if self.refuse is not None:
            raise self.refuse
        self.submitted.append(request)
        return f"req-{len(self.submitted)}"

    async def cancel(self, request_id: str) -> CancelOutcome:
        self.cancelled.append(request_id)
        return CancelOutcome.WITHDRAWN

    async def queue_state(self) -> QueueState:
        return self.state

    async def progress(self, request_id: str) -> TestProgress | None:
        return self.progress_of.get(request_id)


class Rig:
    def __init__(self, server: McpServer, toolbox: FakeToolbox, root: Path, clock: FakeClock) -> None:
        self.server, self.toolbox, self.root, self.clock = server, toolbox, root, clock

    def token(self, branch: str) -> str:
        return self.server.issue_token(f"specialist-{branch}", branch)

    def post(self, token: str | None, message: Any) -> tuple[int, Any]:
        headers = {"Content-Type": "application/json"}
        if token is not None:
            headers["X-Hyperloom-Token"] = token
        request = urllib.request.Request(self.server.url, json.dumps(message).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read() or "null")
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or "null")

    def call(self, token: str | None, tool: str, **arguments: Any) -> tuple[int, Any]:
        message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
        return self.post(token, message)

    def ok(self, token: str, tool: str, **arguments: Any) -> str:
        status, reply = self.call(token, tool, **arguments)
        assert status == 200 and reply["result"]["isError"] is False, reply
        return reply["result"]["content"][0]["text"]

    def failed(self, token: str, tool: str, **arguments: Any) -> str:
        status, reply = self.call(token, tool, **arguments)
        assert status == 200 and reply["result"]["isError"] is True, reply
        return reply["result"]["content"][0]["text"]

    def observer(self) -> LocalBlackboard:
        return LocalBlackboard(self.root, Writer(Role.OBSERVER, "observer"), clock=self.clock)


@pytest.fixture
async def seeded(tmp_path: Path) -> tuple[Path, FakeClock]:
    clock = FakeClock()
    root = tmp_path / "blackboard"
    await scripted_session(root, clock)
    return root, clock


def _running(seeded: tuple[Path, FakeClock], options: SpecialistToolOptions) -> Iterator[Rig]:
    root, clock = seeded
    toolbox = FakeToolbox()
    server = McpServer(campaign="camp")

    def blackboards(branch: str) -> LocalBlackboard:
        return LocalBlackboard(root, Writer(Role.SPECIALIST_RUNTIME, branch, branch), clock=clock)

    register_specialist_tools(server, toolbox=toolbox, blackboards=blackboards, options=options)
    server.start()
    yield Rig(server, toolbox, root, clock)
    server.stop()


@pytest.fixture
def rig(seeded: tuple[Path, FakeClock]) -> Iterator[Rig]:
    yield from _running(seeded, SpecialistToolOptions(claim_ttl_seconds=60.0))


class BranchBrief:
    """A brief provider that says which branch it was made for."""

    def __init__(self, branch: str) -> None:
        self.branch = branch

    async def startup_brief(self, start_commit: str) -> StartupBrief:
        return StartupBrief(start_commit, (), lessons=(f"lesson for {self.branch}",))


@pytest.fixture
def briefed_rig(seeded: tuple[Path, FakeClock]) -> Iterator[Rig]:
    options = SpecialistToolOptions(claim_ttl_seconds=60.0, briefing_for=BranchBrief)
    yield from _running(seeded, options)


def test_the_brief_is_the_providers_for_the_branch_of_the_token(briefed_rig: Rig) -> None:
    for branch in ("s1", "s2"):
        text = briefed_rig.ok(briefed_rig.token(branch), "blackboard_brief", start_commit="c1")
        assert f"- lesson for {branch}" in text
        assert text.count("lesson for") == 1


def test_a_branch_named_in_the_arguments_is_refused_not_used(briefed_rig: Rig) -> None:
    status, reply = briefed_rig.call(briefed_rig.token("s1"), "blackboard_brief", start_commit="c1", branch="s2")
    assert status == 200 and "lesson for" not in json.dumps(reply)
    assert reply.get("error") is not None or reply["result"]["isError"] is True


def test_without_briefing_for_the_brief_is_the_blackboards_own(rig: Rig) -> None:
    text = rig.ok(rig.token("s1"), "blackboard_brief", start_commit="c1")
    assert text.startswith("Startup brief from c1") and "lesson for" not in text


def test_a_specialist_sees_exactly_the_specialist_tools(rig: Rig) -> None:
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    _, reply = rig.post(rig.token("s1"), message)
    names = sorted(tool["name"] for tool in reply["result"]["tools"])
    assert names == sorted(
        ["submit_test", "wait_test", "cancel_test", "queue_state", "start_analysis"]
        + ["put_kernel_artifact"]
        + [f"blackboard_{name}" for name in ("lookup", "claim", "release", "search", "record", "branch_log")]
        + [
            "blackboard_append_branch_log",
            "blackboard_learn",
            "blackboard_learnings",
            "blackboard_brief",
            "blackboard_replay",
        ]
    )


def test_submit_test_takes_the_branch_from_the_token(rig: Rig) -> None:
    text = rig.ok(rig.token("s1"), "submit_test", kind="test", purpose="explore", parent_commit="c1")
    assert json.loads(text) == {"request_id": "req-1"}
    (request,) = rig.toolbox.submitted
    assert (request.branch_id, request.parent_commit, request.request_id) == ("s1", "c1", None)


def test_submit_test_cannot_name_a_branch_or_an_id(rig: Rig) -> None:
    token = rig.token("s1")
    for extra in ({"branch_id": "s2"}, {"branch_id": "s1"}, {"request_id": "r9"}):
        _, reply = rig.call(token, "submit_test", kind="test", purpose="explore", parent_commit="c1", **extra)
        assert reply["error"]["code"] == -32602 and "additional properties" in reply["error"]["message"].lower()
    assert rig.toolbox.submitted == []


def test_submit_test_reports_a_contract_violation_as_invalid_params(rig: Rig) -> None:
    args = {"kind": "test", "purpose": "explore", "parent_commit": "c1", "concurrency": [4, 4]}
    _, reply = rig.call(rig.token("s1"), "submit_test", **args)
    assert reply["error"]["code"] == -32602 and "must not repeat" in reply["error"]["message"]
    assert rig.toolbox.submitted == []


@pytest.mark.parametrize("purpose", ["baseline", "health", "final", "integration", "confirm", "repro", "accuracy"])
def test_a_specialist_cannot_submit_a_purpose_the_session_owns(rig: Rig, purpose: str) -> None:
    """The queue exempts the session's purposes from the branch's K and backpressure, or ranks them above an explore."""
    _, reply = rig.call(rig.token("s1"), "submit_test", kind="test", purpose=purpose, parent_commit="c1")
    assert reply["error"]["code"] == -32602
    assert "purpose must be one of ['explore', 'profile']" in reply["error"]["message"]
    assert rig.toolbox.submitted == []


@pytest.mark.parametrize("kind", ["repro", "sweep", "accuracy"])
def test_a_specialist_cannot_submit_a_kind_the_session_owns(rig: Rig, kind: str) -> None:
    """A reproduction check takes no slot of the branch's K whatever its purpose; a sweep is the final selection's."""
    _, reply = rig.call(rig.token("s1"), "submit_test", kind=kind, purpose="explore", parent_commit="c1")
    assert reply["error"]["code"] == -32602 and "kind must be one of ['test', 'profile']" in reply["error"]["message"]
    assert rig.toolbox.submitted == []


@pytest.mark.parametrize(("kind", "purpose"), [("test", "profile"), ("profile", "explore")])
def test_a_specialist_submits_kind_and_purpose_only_as_a_pair_it_owns(rig: Rig, kind: str, purpose: str) -> None:
    """A measured test sent as a profile would be queued at the profile's priority, ahead of every branch's explores,
    skip the explore-only checks and escape the profile dedup, which is keyed on the kind."""
    _, reply = rig.call(rig.token("s1"), "submit_test", kind=kind, purpose=purpose, parent_commit="c1")
    assert reply["error"]["code"] == -32602
    assert f"kind {kind} does not go with purpose {purpose}" in reply["error"]["message"]
    assert "kind test with purpose explore and kind profile with purpose profile" in reply["error"]["message"]
    assert rig.toolbox.submitted == []


@pytest.mark.parametrize("named", [{"priority": 0}, {"priority": 4}, {"priority": None}, {"retest_of": "req-0"}])
def test_a_specialist_names_no_priority_and_no_retest(rig: Rig, named: dict[str, object]) -> None:
    _, reply = rig.call(rig.token("s1"), "submit_test", kind="test", purpose="explore", parent_commit="c1", **named)
    assert reply["error"]["code"] == -32602
    assert f"additional properties are not allowed ({next(iter(named))})" in reply["error"]["message"]
    assert rig.toolbox.submitted == []


def test_a_specialist_explores_and_profiles_at_the_priority_the_queue_gives(rig: Rig) -> None:
    token = rig.token("s1")
    rig.ok(token, "submit_test", kind="test", purpose="explore", parent_commit="c1")
    rig.ok(token, "submit_test", kind="profile", purpose="profile", parent_commit="c1")
    submitted = [(r.kind.value, r.purpose.value, r.priority, r.retest_of) for r in rig.toolbox.submitted]
    assert submitted == [("test", "explore", None, None), ("profile", "profile", None, None)]


def test_toolbox_refusals_come_back_as_error_results_with_their_code(rig: Rig) -> None:
    token = rig.token("s1")
    args = {"kind": "test", "purpose": "explore", "parent_commit": "c1"}
    rig.toolbox.refuse = RequestRejected("patch does not apply", "delta_not_applicable")
    assert rig.failed(token, "submit_test", **args) == "rejected (delta_not_applicable): patch does not apply"
    rig.toolbox.refuse = Backpressure("s1", 9, 8)
    assert rig.failed(token, "submit_test", **args).startswith("backpressure:")


def test_wait_test_returns_the_branchs_own_record(rig: Rig) -> None:
    body = json.loads(rig.ok(rig.token("s1"), "wait_test", request_id="r1"))
    assert body["state"] == "measured"
    assert body["result"]["request_id"] == "r1" and body["result"]["validity"] == "succeeded"


def test_wait_test_of_another_branch_is_forbidden(rig: Rig) -> None:
    _, reply = rig.call(rig.token("s1"), "wait_test", request_id="r2")
    assert reply["error"] == {"code": -32001, "message": "a specialist reads the tests of its own branch only"}


def test_wait_test_of_an_unknown_request_is_an_error_result(rig: Rig) -> None:
    assert "UnknownRequest" in rig.failed(rig.token("s1"), "wait_test", request_id="nope")


PAGED_KV = intent("s1", "c1", "attention", "paged kv")


@pytest.fixture
async def waiting(seeded: tuple[Path, FakeClock]) -> Writers:
    """The scripted session plus ``r9``, a test of ``s1`` that is accepted and not over."""
    w = Writers(*seeded)
    change = delta("--block-size 16")
    claim = await w.as_role(Role.SPECIALIST_RUNTIME, "s1").acquire(PAGED_KV, change.fingerprint(), ttl_seconds=TTL)
    toolbox = w.as_role(Role.TOOLBOX)
    await toolbox.write_request(request("r9", PAGED_KV, change))
    await toolbox.attach_request(claim.key, "r9")
    return w


@pytest.fixture
def wait_rig(seeded: tuple[Path, FakeClock], waiting: Writers) -> Iterator[Rig]:
    yield from _running(seeded, SpecialistToolOptions(claim_ttl_seconds=60.0, wait_poll_seconds=0.05))


@pytest.fixture
def agentx_wait_rig(seeded: tuple[Path, FakeClock], waiting: Writers) -> Iterator[Rig]:
    options = SpecialistToolOptions(claim_ttl_seconds=60.0, wait_poll_seconds=0.05, workload=WorkloadKind.AGENTX)
    yield from _running(seeded, options)


def _wait(rig: Rig, branch: str = "s1", **arguments: Any) -> dict[str, Any]:
    return json.loads(rig.ok(rig.token(branch), "wait_test", **arguments))


def test_wait_test_answers_a_measured_test_at_once(rig: Rig) -> None:
    started = time.monotonic()
    body = _wait(rig, request_id="r1")
    assert time.monotonic() - started < 5
    assert body["state"] == "measured" and body["result"]["request_id"] == "r1"


async def test_wait_test_returns_as_soon_as_the_result_lands(wait_rig: Rig, waiting: Writers) -> None:
    call = asyncio.create_task(asyncio.to_thread(_wait, wait_rig, request_id="r9", wait_seconds=60))
    await asyncio.sleep(0.3)
    await waiting.as_role(Role.TOOLBOX).write_result(result("r9"))
    body = await asyncio.wait_for(call, 10)
    assert body["state"] == "measured" and body["result"]["request_id"] == "r9"


BASELINE_TIMING = "round_1/server.log: eval time = 12621.18 ms / 512 tokens ( 24.70 ms per token)"


@pytest.fixture
async def baselined(seeded: tuple[Path, FakeClock]) -> Writers:
    """The scripted session plus ``b1``, a measured baseline test of its root that carries its server's timing lines."""
    w = Writers(*seeded)
    toolbox = w.as_role(Role.TOOLBOX)
    root = intent(INTEGRATION_BRANCH, "c0")
    await toolbox.write_request(request("b1", root, RecipeDelta(), purpose=Purpose.BASELINE))
    await toolbox.write_result(replace(result("b1"), timing_lines=(BASELINE_TIMING,)))
    return w


@pytest.fixture
def baselined_rig(seeded: tuple[Path, FakeClock], baselined: Writers) -> Iterator[Rig]:
    """A session whose server is built from its checkout."""
    options = SpecialistToolOptions(claim_ttl_seconds=60.0, wait_poll_seconds=0.05, native_server=True)
    yield from _running(seeded, options)


@pytest.fixture
def installed_baselined_rig(seeded: tuple[Path, FakeClock], baselined: Writers) -> Iterator[Rig]:
    yield from _running(seeded, SpecialistToolOptions(claim_ttl_seconds=60.0, wait_poll_seconds=0.05))


def _descriptions(rig: Rig) -> dict[str, str]:
    _status, reply = rig.post(rig.token("s1"), {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    return {tool["name"]: tool["description"] for tool in reply["result"]["tools"]}


def test_a_session_of_an_installed_framework_shares_no_baseline_and_describes_its_tests_as_before(
    installed_baselined_rig: Rig,
) -> None:
    forbidden = {"code": -32001, "message": "a specialist reads the tests of its own branch only"}
    described = _descriptions(installed_baselined_rig)

    assert (
        installed_baselined_rig.call(installed_baselined_rig.token("s1"), "wait_test", request_id="b1")[1]["error"]
        == forbidden
    )
    assert "baseline test of the session" not in described["wait_test"]
    assert "timing_lines" not in described["wait_test"]


def test_only_a_checkout_built_session_s_tools_say_a_baseline_is_shared_and_what_timing_lines_are(
    baselined_rig: Rig,
) -> None:
    described = _descriptions(baselined_rig)

    assert (
        "or of a baseline test of the session (blackboard_search for baseline names them): returns"
        in (described["wait_test"])
    )
    assert (
        " timing_lines are the last lines each server log of the test timed its requests with"
        in (described["wait_test"])
    )


def test_any_branch_finds_the_session_s_baseline_tests_and_reads_their_results(baselined_rig: Rig) -> None:
    for branch in ("s1", "s2"):
        token = baselined_rig.token(branch)
        assert "test b1 on integration at c0" in baselined_rig.ok(token, "blackboard_search", query="baseline")
        body = json.loads(baselined_rig.ok(token, "wait_test", request_id="b1"))
        assert body["state"] == "measured" and body["result"]["timing_lines"] == [BASELINE_TIMING]


def test_a_baseline_is_no_branch_s_to_take_back_and_the_integration_branch_s_other_tests_stay_its_own(
    baselined_rig: Rig,
) -> None:
    token = baselined_rig.token("s1")
    forbidden = {"code": -32001, "message": "a specialist reads the tests of its own branch only"}

    assert baselined_rig.call(token, "cancel_test", request_id="b1")[1]["error"] == forbidden
    assert baselined_rig.toolbox.cancelled == []
    assert baselined_rig.call(token, "wait_test", request_id="m1")[1]["error"] == forbidden


PACED_POLL_SECONDS = 0.037


@pytest.fixture
def paced_rig(seeded: tuple[Path, FakeClock], waiting: Writers) -> Iterator[Rig]:
    yield from _running(seeded, SpecialistToolOptions(claim_ttl_seconds=60.0, wait_poll_seconds=PACED_POLL_SECONDS))


def test_wait_test_reads_the_record_again_after_the_poll_interval_the_options_name(
    paced_rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept: list[float] = []
    real_sleep = asyncio.sleep

    async def spy(delay: float, *args: Any, **kwargs: Any) -> Any:
        slept.append(delay)
        return await real_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", spy)
    _wait(paced_rig, request_id="r9", wait_seconds=1)
    assert PACED_POLL_SECONDS in slept


def test_wait_test_reports_how_many_tests_are_queued_ahead_of_a_waiting_one(wait_rig: Rig) -> None:
    wait_rig.toolbox.progress_of["r9"] = TestProgress("queued", queued_ahead=2)
    started = time.monotonic()
    body = _wait(wait_rig, request_id="r9", wait_seconds=1)
    assert time.monotonic() - started >= 1
    assert body == {"request_id": "r9", "state": "queued", "waited_seconds": 1, "progress": {"queued_ahead": 2}}


def _slots(rig: Rig, free: int, free_test_slots: int = 1) -> None:
    rig.toolbox.state = QueueState(
        k_by_branch={"s1": 2, "s2": 4}, free_slots_by_branch={"s1": free, "s2": 4}, free_test_slots=free_test_slots
    )


def test_the_first_wait_on_a_test_returns_at_once_and_says_to_submit_while_a_test_would_start_now(
    agentx_wait_rig: Rig,
) -> None:
    _slots(agentx_wait_rig, free=1)
    agentx_wait_rig.toolbox.progress_of["r9"] = TestProgress("running", running_seconds=12.0)
    started = time.monotonic()
    body = _wait(agentx_wait_rig, request_id="r9", wait_seconds=5)
    assert time.monotonic() - started < 1
    assert (body["state"], body["branch_k"], body["branch_free_slots"], body["free_test_slots"]) == ("running", 2, 1, 1)
    assert body["hint"] == "1 free slot(s): prepare and submit your next candidate"


def test_a_later_wait_on_the_same_test_blocks_though_a_slot_is_free(agentx_wait_rig: Rig) -> None:
    _slots(agentx_wait_rig, free=1)
    _wait(agentx_wait_rig, request_id="r9", wait_seconds=5)
    started = time.monotonic()
    body = _wait(agentx_wait_rig, request_id="r9", wait_seconds=1)
    assert time.monotonic() - started >= 1
    assert (body["waited_seconds"], body["branch_free_slots"]) == (1, 1)


@pytest.mark.parametrize(("free", "free_test_slots"), [(0, 1), (1, 0)])
def test_a_wait_where_a_test_submitted_now_would_only_queue_blocks_and_says_it_would_wait_in_the_queue(
    agentx_wait_rig: Rig, free: int, free_test_slots: int
) -> None:
    _slots(agentx_wait_rig, free, free_test_slots)
    started = time.monotonic()
    body = _wait(agentx_wait_rig, request_id="r9", wait_seconds=1)
    assert time.monotonic() - started >= 1
    assert (body["branch_free_slots"], body["free_test_slots"]) == (free, free_test_slots)
    assert body["hint"] == "no slot free: a test submitted now waits in the queue"


def test_an_inferencex_wait_blocks_and_tells_nothing_of_the_slots(wait_rig: Rig) -> None:
    _slots(wait_rig, free=1)
    started = time.monotonic()
    body = _wait(wait_rig, request_id="r9", wait_seconds=1)
    assert time.monotonic() - started >= 1
    assert body == {"request_id": "r9", "state": "in_flight", "waited_seconds": 1}


def test_wait_test_reports_how_long_a_running_test_ran_and_what_it_wrote_last(wait_rig: Rig) -> None:
    progress = TestProgress("running", running_seconds=125.4, last_output_seconds_ago=3.2, last_line="decode batch 8")
    wait_rig.toolbox.progress_of["r9"] = progress
    body = _wait(wait_rig, request_id="r9", wait_seconds=1)
    assert (body["state"], body["waited_seconds"]) == ("running", 1)
    assert body["progress"] == {"running_seconds": 125, "last_output_seconds_ago": 3, "last_line": "decode batch 8"}


def test_wait_test_of_a_test_waiting_for_its_builds_is_pending_build_with_each_build_and_its_eta(wait_rig: Rig) -> None:
    builds = (
        BuildStatus("k1", "sgl_kernel", BuildState.BUILDING, 34.4, 0.0),
        BuildStatus("k2", "vllm", BuildState.READY, 0.0, 812.0),
    )
    wait_rig.toolbox.progress_of["r9"] = TestProgress("pending_build", builds=builds)
    body = _wait(wait_rig, request_id="r9", wait_seconds=1)
    assert (body["state"], body["waited_seconds"]) == ("pending_build", 1)
    assert body["progress"] == {
        "builds": [
            {"key": "k1", "component": "sgl_kernel", "state": "building", "eta_seconds": 34},
            {"key": "k2", "component": "vllm", "state": "ready", "eta_seconds": 0},
        ]
    }


def test_wait_test_of_a_test_the_toolbox_no_longer_holds_is_in_flight_with_no_progress(wait_rig: Rig) -> None:
    assert _wait(wait_rig, request_id="r9", wait_seconds=1) == {
        "request_id": "r9",
        "state": "in_flight",
        "waited_seconds": 1,
    }


def test_wait_test_of_another_test_s_branch_is_forbidden(wait_rig: Rig) -> None:
    for branch, request_id in (("s2", "r9"), ("s1", "r2")):
        _, reply = wait_rig.call(wait_rig.token(branch), "wait_test", request_id=request_id)
        assert reply["error"] == {"code": -32001, "message": "a specialist reads the tests of its own branch only"}


@pytest.mark.parametrize(
    ("requested", "expected"), [(None, 45), (-5, 1), (0, 1), (1, 1), (30, 30), (45, 45), (240, 45)]
)
def test_wait_seconds_is_held_under_the_cli_request_timeout(requested: int | None, expected: int) -> None:
    assert WAIT_TEST_MAX_SECONDS == 45 and wait_budget(requested) == expected


def test_a_wait_of_zero_seconds_waits_one(wait_rig: Rig) -> None:
    assert _wait(wait_rig, request_id="r9", wait_seconds=0)["waited_seconds"] == 1


def test_cancel_test_only_for_the_own_branch(rig: Rig) -> None:
    token = rig.token("s1")
    _, reply = rig.call(token, "cancel_test", request_id="r2")
    assert reply["error"]["code"] == -32001 and rig.toolbox.cancelled == []
    assert json.loads(rig.ok(token, "cancel_test", request_id="r1")) == {"outcome": "withdrawn"}
    assert rig.toolbox.cancelled == ["r1"]


def test_queue_state(rig: Rig) -> None:
    body = json.loads(rig.ok(rig.token("s1"), "queue_state"))
    assert body["queued"] == 3 and body["running"] == 1
    assert body["queued_by_priority"]["1"] == 2 and body["running_by_branch"] == {"s1": 1}


def test_claims_are_made_for_the_branch_of_the_token(rig: Rig) -> None:
    rig.ok(rig.token("s1"), "blackboard_claim", **CLAIM)
    key = {"parent_commit": "c1", "target": "attention", "mechanism": "flash decode", "layer": "source"}
    other = rig.failed(rig.token("s2"), "blackboard_claim", **key)
    assert other.startswith("refused") and "claimed by s1" in other
    seen = rig.ok(rig.token("s2"), "blackboard_lookup", **CLAIM)
    assert "claimed by s1" in seen


def test_a_claim_cannot_name_a_holder(rig: Rig) -> None:
    _, reply = rig.call(rig.token("s1"), "blackboard_claim", branch="s2", **CLAIM)
    assert reply["error"]["code"] == -32602


def test_branch_log_is_appended_to_and_read_from_the_callers_branch(rig: Rig) -> None:
    token = rig.token("s1")
    rig.ok(token, "blackboard_append_branch_log", kind="plan", content="try flash decode next")
    assert "try flash decode next" in rig.ok(token, "blackboard_branch_log")
    assert "try flash decode next" not in rig.ok(rig.token("s2"), "blackboard_branch_log")
    _, reply = rig.call(token, "blackboard_branch_log", branch="s2")
    assert reply["error"]["code"] == -32602
    _, reply = rig.call(token, "blackboard_append_branch_log", kind="plan", content="x", branch="s2")
    assert reply["error"]["code"] == -32602


def test_blackboard_search_and_record_work_through_http(rig: Rig) -> None:
    token = rig.token("s1")
    assert "r1" in rig.ok(token, "blackboard_record", request_id="r1")
    assert rig.ok(token, "blackboard_search", query="gemm").strip()


def test_blackboard_errors_are_error_results(rig: Rig) -> None:
    assert "UnknownRequest" in rig.failed(rig.token("s1"), "blackboard_record", request_id="nope")


def test_missing_wrong_and_revoked_tokens(rig: Rig) -> None:
    grant = McpSpecialistTokens(rig.server).issue("s1")
    assert rig.call(grant.token, "queue_state")[0] == 200
    assert rig.call(None, "queue_state")[0] == 401
    assert rig.call("wrong-token-0123456789", "queue_state")[0] == 401


def test_unknown_tool_over_http(rig: Rig) -> None:
    _, reply = rig.call(rig.token("s1"), "drop_database")
    assert reply["error"] == {"code": -32602, "message": "unknown tool"}


def test_tokens_are_per_branch_stable_across_issue_and_gone_after_revoke(rig: Rig) -> None:
    tokens = McpSpecialistTokens(rig.server)
    grant = tokens.issue("s1")
    assert (grant.url, grant.token_env) == (rig.server.url, SPECIALIST_TOKEN_ENV)
    assert grant.token not in repr(grant)
    assert tokens.issue("s1") == grant  # a restarted specialist keeps its token
    other = tokens.issue("s2")
    assert other.token != grant.token
    tokens.revoke("s1")
    assert rig.call(grant.token, "queue_state")[0] == 401
    assert rig.call(other.token, "queue_state")[0] == 200
    fresh = tokens.issue("s1")
    assert fresh.token != grant.token and rig.call(fresh.token, "queue_state")[0] == 200
    tokens.revoke("s1")
    tokens.revoke("s1")  # revoking twice is harmless


def test_the_token_acts_for_the_branch_it_was_issued_for(rig: Rig) -> None:
    grant = McpSpecialistTokens(rig.server).issue("s1")
    rig.ok(grant.token, "submit_test", kind="test", purpose="explore", parent_commit="c1")
    assert rig.toolbox.submitted[-1].branch_id == "s1"


def test_jsonable_turns_contract_objects_into_json_data() -> None:
    build = BuildStatus("k1", "sgl_kernel", BuildState.BUILDING, 34.0)
    state = QueueState(
        queued_by_priority={0: 1}, running_by_branch={"s1": 2}, pending_build_by_branch={"s2": 1}, builds=(build,)
    )
    assert json.loads(json.dumps(jsonable(state))) == {
        "queued_by_priority": {"0": 1},
        "running_by_branch": {"s1": 2},
        "queued_by_branch": {},
        "cold_start_seconds": None,
        "pending_build_by_branch": {"s2": 1},
        "builds": [
            {"key": "k1", "component": "sgl_kernel", "state": "building", "eta_seconds": 34.0, "build_seconds": 0.0}
        ],
        "k_by_branch": {},
        "free_slots_by_branch": {},
        "free_test_slots": 0,
        "idle_test_slots": 0,
        "queued_behind_alone": 0,
    }


def test_the_grants_heartbeat_sink_beats_during_a_blocking_call_over_http(rig: Rig) -> None:
    server = McpServer(campaign="camp", heartbeat_seconds=0.1)
    server.register(
        "block", schema={"type": "object"}, handler=lambda arguments, ctx: time.sleep(0.65) or {"done": True}
    )
    server.start()
    try:
        grant = McpSpecialistTokens(server).issue("s1")
        beats: list[int] = []
        grant.heartbeat_sink(lambda: beats.append(1))
        request = urllib.request.Request(
            server.url,
            json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "block", "arguments": {}}}
            ).encode(),
            {"X-Hyperloom-Token": grant.token},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.status == 200
        during = len(beats)
        assert during >= 2
        time.sleep(0.4)
        assert len(beats) == during
    finally:
        server.stop()


def _post_json(request: urllib.request.Request) -> Any:
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


async def test_toolbox_calls_run_on_the_loop_the_toolbox_was_registered_from() -> None:
    """The service answers on a loop of its own per request; a test the toolbox starts there would die with it."""
    home = asyncio.get_running_loop()
    seen: list[asyncio.AbstractEventLoop] = []

    class LoopRecordingToolbox(FakeToolbox):
        async def submit_test(self, request: TestRequest) -> str:
            seen.append(asyncio.get_running_loop())
            return await super().submit_test(request)

        async def cancel(self, request_id: str) -> CancelOutcome:
            seen.append(asyncio.get_running_loop())
            return await super().cancel(request_id)

        async def queue_state(self) -> QueueState:
            seen.append(asyncio.get_running_loop())
            return await super().queue_state()

    server = McpServer(campaign="camp")
    toolbox = LoopRecordingToolbox()

    class Blackboards:
        async def record(self, request_id: str) -> object:
            return SimpleNamespace(request=SimpleNamespace(branch="s1"))

    register_specialist_tools(server, toolbox=toolbox, blackboards=lambda branch: Blackboards())  # type: ignore[arg-type,return-value]
    server.start()
    try:
        token = server.issue_token("specialist-s1", "s1")
        for tool, arguments in [
            ("submit_test", {"kind": "test", "purpose": "explore", "parent_commit": "c1"}),
            ("cancel_test", {"request_id": "r1"}),
            ("queue_state", {}),
        ]:
            message = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
            request = urllib.request.Request(server.url, json.dumps(message).encode(), {"X-Hyperloom-Token": token})
            reply = await asyncio.to_thread(_post_json, request)
            assert reply["result"]["isError"] is False, reply
    finally:
        server.stop()
    assert seen == [home, home, home]


async def _land(w: Writers, count: int, first: int = 1) -> None:
    """``count`` tests of ``s1`` measured one after another: one result in its inbox each, ``x<first>`` onwards."""
    for number in range(first, first + count):
        of = intent("s1", "c1", "attention", f"mechanism {number}")
        await w.measure("s1", f"x{number}", of, delta(f"--max-num-seqs {1000 + number}"))


def _texts(reply: Any) -> list[str]:
    return [block["text"] for block in reply["result"]["content"]]


def _news(rig: Rig, token: str, tool: str = "queue_state", **arguments: Any) -> list[str]:
    """The lines of the block a reply carries after the tool's own content; none when it has no block."""
    status, reply = rig.call(token, tool, **arguments)
    assert status == 200 and "result" in reply, reply
    texts = _texts(reply)
    assert len(texts) <= 2, texts
    return texts[1].splitlines() if len(texts) == 2 else []


async def test_a_reply_carries_what_arrived_in_the_branch_inbox_since_the_last_reply(
    wait_rig: Rig, waiting: Writers
) -> None:
    token = wait_rig.token("s1")
    assert _news(wait_rig, token) == []
    await waiting.as_role(Role.TOOLBOX).write_result(result("r9"))
    status, reply = wait_rig.call(token, "queue_state")
    own, block = _texts(reply)
    assert status == 200 and json.loads(own)["queued"] == 3
    assert block.splitlines()[0] == REPLY_INBOX_HEADER and len(block.splitlines()) == 2
    assert block.splitlines()[1].startswith("result r9: ")
    assert _news(wait_rig, token) == []


async def test_a_branch_sees_its_own_inbox_only(wait_rig: Rig, waiting: Writers) -> None:
    other = wait_rig.token("s2")
    assert _news(wait_rig, other) == []
    await _land(waiting, 1)
    assert _news(wait_rig, other) == []


async def test_the_first_call_of_a_token_starts_at_the_end_of_the_feed(wait_rig: Rig, waiting: Writers) -> None:
    await _land(waiting, 1)
    assert (await wait_rig.observer().poll("s1")).items
    early = wait_rig.token("s1")
    assert _news(wait_rig, early) == []
    await _land(waiting, 1, first=2)
    assert _news(wait_rig, early)[1].startswith("result x2: ")
    await _land(waiting, 1, first=3)
    assert _news(wait_rig, wait_rig.token("s1")) == []
    assert _news(wait_rig, early)[1].startswith("result x3: ")


async def test_what_arrives_while_the_first_call_of_a_token_runs_is_news_for_its_reply(
    wait_rig: Rig, waiting: Writers
) -> None:
    call = asyncio.create_task(
        asyncio.to_thread(wait_rig.call, wait_rig.token("s1"), "wait_test", request_id="r9", wait_seconds=60)
    )
    await asyncio.sleep(0.3)
    await _land(waiting, 1)
    await waiting.as_role(Role.TOOLBOX).write_result(result("r9"))
    status, reply = await asyncio.wait_for(call, 10)
    own, block = _texts(reply)
    assert status == 200 and json.loads(own)["state"] == "measured"
    assert [line.split(":")[0] for line in block.splitlines()] == [REPLY_INBOX_HEADER[:-1], "result x1"]


async def test_a_block_lists_at_most_twenty_items_and_the_next_reply_lists_the_rest(
    wait_rig: Rig, waiting: Writers
) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, REPLY_INBOX_LINES + 5)
    lines = _news(wait_rig, token)
    assert len(lines) == 1 + REPLY_INBOX_LINES + 1
    assert lines[-1] == "... 5 more, listed in your next tool reply"
    assert [line.split(":")[0] for line in lines[1:-1]][-1] == f"result x{REPLY_INBOX_LINES}"
    rest = _news(wait_rig, token)
    assert [line.split(":")[0] for line in rest[1:]] == [
        f"result x{n}" for n in range(REPLY_INBOX_LINES + 1, REPLY_INBOX_LINES + 6)
    ]
    assert _news(wait_rig, token) == []


async def test_a_block_of_exactly_twenty_items_has_no_more_line(wait_rig: Rig, waiting: Writers) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, REPLY_INBOX_LINES)
    lines = _news(wait_rig, token)
    assert len(lines) == 1 + REPLY_INBOX_LINES and not lines[-1].startswith("...")


async def test_an_error_reply_still_gets_the_block_and_moves_the_cursor(wait_rig: Rig, waiting: Writers) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, 1)
    status, reply = wait_rig.call(token, "wait_test", request_id="nope")
    assert status == 200 and reply["result"]["isError"] is True
    assert "UnknownRequest" in _texts(reply)[0] and _texts(reply)[1].splitlines()[1].startswith("result x1: ")
    assert _news(wait_rig, token) == []


async def test_a_result_reply_leaves_out_the_item_that_names_the_request_it_carries(
    wait_rig: Rig, waiting: Writers
) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await waiting.as_role(Role.TOOLBOX).write_result(result("r9"))
    await _land(waiting, 1)
    carried = _news(wait_rig, token, "wait_test", request_id="r9")
    assert [line.split(":")[0] for line in carried] == [REPLY_INBOX_HEADER[:-1], "result x1"]
    await _land(waiting, 1, first=2)
    assert [line.split(":")[0] for line in _news(wait_rig, token, "wait_test", request_id="r9")][1:] == ["result x2"]


async def test_other_replies_list_the_item_of_a_request_a_result_reply_would_leave_out(
    wait_rig: Rig, waiting: Writers
) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await waiting.as_role(Role.TOOLBOX).write_result(result("r9"))
    assert _news(wait_rig, token, "cancel_test", request_id="r9")[1].startswith("result r9: ")


# --- what start_analysis tells a specialist about each tool ---------------------------------------------------------


def test_the_analysis_guides_name_no_knob_no_kernel_constant_and_no_pull_request() -> None:
    described = mcp_tools._start_analysis_description(ANALYSIS_TOOLS)
    assert not knob_words_named(described) and not pull_requests_named(described)
    assert not server_options_named(described) and "test-backend-ops" not in described
