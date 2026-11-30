# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The specialist tools on a running MCP service: real HTTP requests, the local blackboard behind them."""

from __future__ import annotations

import asyncio
import json
import random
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
from hyperloom.hosted.mcp_server import (
    HOST_KIND,
    SPECIALIST_KIND,
    CallContext,
    InvalidParamsError,
    McpPrincipal,
    McpServer,
    McpServerConfig,
    ReplyCall,
)
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom_multibranch.contracts.blackboard.vocab import InboxKind
from hyperloom_multibranch.contracts.blackboard.records import InboxItem, InboxPage, StartupBrief
from hyperloom_multibranch.contracts.toolbox import (
    SCOPE_SPECIALIST,
    Backpressure,
    BuildState,
    BuildStatus,
    CancelOutcome,
    QueueState,
    RequestRejected,
    TestProgress,
    WorkloadKind,
)
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.tests.factories import TTL, FakeClock, delta, intent, request, result
from hyperloom_multibranch.blackboard.tests.sessions import Writers, scripted_session
from hyperloom.common.tests.handed_names import knob_words_named, pull_requests_named, server_options_named
from hyperloom_multibranch.toolbox import mcp_tools
from hyperloom_multibranch.toolbox.analysis import ANALYSIS_TOOLS
from hyperloom_multibranch.toolbox.mcp_tools import (
    REPLY_INBOX_HEADER,
    REPLY_INBOX_LINES,
    POLL_INBOX_MAX_BYTES,
    POLL_INBOX_MAX_ITEMS,
    SPECIALIST_TOKEN_ENV,
    WAIT_TEST_MAX_SECONDS,
    McpSpecialistTokens,
    jsonable,
    SpecialistToolOptions,
    register_specialist_tools,
    wait_budget,
)

HOST_TOKEN = "host-token-0123456789abcdef"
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
    server = McpServer(McpServerConfig(host_token=HOST_TOKEN), campaign="camp")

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
        ["submit_test", "test_result", "wait_test", "cancel_test", "queue_state", "poll_inbox", "start_analysis"]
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


def test_the_host_token_cannot_call_any_specialist_tool(rig: Rig) -> None:
    for tool in ("queue_state", "blackboard_search", "test_result"):
        status, reply = rig.call(HOST_TOKEN, tool)
        assert (status, reply["error"]["code"]) == (200, -32001)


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


def test_test_result_returns_the_branchs_own_record(rig: Rig) -> None:
    body = json.loads(rig.ok(rig.token("s1"), "test_result", request_id="r1"))
    assert body["state"] == "measured"
    assert body["result"]["request_id"] == "r1" and body["result"]["validity"] == "succeeded"


def test_test_result_of_another_branch_is_forbidden(rig: Rig) -> None:
    _, reply = rig.call(rig.token("s1"), "test_result", request_id="r2")
    assert reply["error"] == {"code": -32001, "message": "a specialist reads the tests of its own branch only"}


def test_test_result_of_an_unknown_request_is_an_error_result(rig: Rig) -> None:
    assert "UnknownRequest" in rig.failed(rig.token("s1"), "test_result", request_id="nope")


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


def test_wait_test_answers_a_measured_test_at_once_as_test_result_does(rig: Rig) -> None:
    started = time.monotonic()
    body = _wait(rig, request_id="r1")
    assert time.monotonic() - started < 5
    assert body["state"] == "measured" and body == json.loads(rig.ok(rig.token("s1"), "test_result", request_id="r1"))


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

    for tool in ("test_result", "wait_test"):
        assert (
            installed_baselined_rig.call(installed_baselined_rig.token("s1"), tool, request_id="b1")[1]["error"]
            == forbidden
        )
        assert "baseline test of the session" not in described[tool] and "timing_lines" not in described[tool]


def test_only_a_checkout_built_session_s_tools_say_a_baseline_is_shared_and_what_timing_lines_are(
    baselined_rig: Rig,
) -> None:
    described = _descriptions(baselined_rig)

    assert (
        "or of a baseline test of the session (blackboard_search for baseline names them). timing_lines are"
        in (described["test_result"])
    )
    assert "for any branch's profile test or for a baseline test of the session: returns" in described["wait_test"]


def test_any_branch_finds_the_session_s_baseline_tests_and_reads_their_results(baselined_rig: Rig) -> None:
    for branch in ("s1", "s2"):
        token = baselined_rig.token(branch)
        assert "test b1 on integration at c0" in baselined_rig.ok(token, "blackboard_search", query="baseline")
        for tool in ("test_result", "wait_test"):
            body = json.loads(baselined_rig.ok(token, tool, request_id="b1"))
            assert body["state"] == "measured" and body["result"]["timing_lines"] == [BASELINE_TIMING]


def test_a_baseline_is_no_branch_s_to_take_back_and_the_integration_branch_s_other_tests_stay_its_own(
    baselined_rig: Rig,
) -> None:
    token = baselined_rig.token("s1")
    forbidden = {"code": -32001, "message": "a specialist reads the tests of its own branch only"}

    assert baselined_rig.call(token, "cancel_test", request_id="b1")[1]["error"] == forbidden
    assert baselined_rig.toolbox.cancelled == []
    for tool in ("test_result", "wait_test"):
        assert baselined_rig.call(token, tool, request_id="m1")[1]["error"] == forbidden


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
def test_a_wait_where_a_test_submitted_now_would_only_queue_blocks_and_says_to_prepare_the_next_candidate(
    agentx_wait_rig: Rig, free: int, free_test_slots: int
) -> None:
    _slots(agentx_wait_rig, free, free_test_slots)
    started = time.monotonic()
    body = _wait(agentx_wait_rig, request_id="r9", wait_seconds=1)
    assert time.monotonic() - started >= 1
    assert (body["branch_free_slots"], body["free_test_slots"]) == (free, free_test_slots)
    assert body["hint"] == "prepare your next candidate, a test submitted now only queues"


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


def test_wait_test_of_another_branch_is_forbidden_as_test_result_is(wait_rig: Rig) -> None:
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


def test_poll_inbox_reads_the_callers_branch(rig: Rig) -> None:
    body = json.loads(rig.ok(rig.token("s1"), "poll_inbox"))
    assert set(body) == {"items", "cursor", "remaining"} and body["remaining"] == 0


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
    grant = McpSpecialistTokens(rig.server).issue("s1", frozenset({SCOPE_SPECIALIST}))
    assert rig.call(grant.token, "queue_state")[0] == 200
    assert rig.call(None, "queue_state")[0] == 401
    assert rig.call("wrong-token-0123456789", "queue_state")[0] == 401


def test_unknown_tool_over_http(rig: Rig) -> None:
    _, reply = rig.call(rig.token("s1"), "drop_database")
    assert reply["error"] == {"code": -32602, "message": "unknown tool"}


def test_tokens_are_per_branch_stable_across_issue_and_gone_after_revoke(rig: Rig) -> None:
    tokens = McpSpecialistTokens(rig.server)
    scopes = frozenset({SCOPE_SPECIALIST})
    grant = tokens.issue("s1", scopes)
    assert (grant.url, grant.token_env) == (rig.server.url, SPECIALIST_TOKEN_ENV)
    assert grant.token not in repr(grant)
    assert tokens.issue("s1", scopes) == grant  # a restarted specialist keeps its token
    other = tokens.issue("s2", scopes)
    assert other.token != grant.token
    tokens.revoke("s1")
    assert rig.call(grant.token, "queue_state")[0] == 401
    assert rig.call(other.token, "queue_state")[0] == 200
    fresh = tokens.issue("s1", scopes)
    assert fresh.token != grant.token and rig.call(fresh.token, "queue_state")[0] == 200
    tokens.revoke("s1")
    tokens.revoke("s1")  # revoking twice is harmless


def test_the_token_acts_for_the_branch_it_was_issued_for(rig: Rig) -> None:
    grant = McpSpecialistTokens(rig.server).issue("s1", frozenset({SCOPE_SPECIALIST}))
    rig.ok(grant.token, "submit_test", kind="test", purpose="explore", parent_commit="c1")
    assert rig.toolbox.submitted[-1].branch_id == "s1"


def test_a_token_cannot_be_issued_with_host_scope_or_no_scope(rig: Rig) -> None:
    for scopes in (frozenset({"host"}), frozenset(), frozenset({"specialist", "host"}), frozenset({"admin"})):
        with pytest.raises(ValueError, match="issued scopes"):
            McpSpecialistTokens(rig.server).issue("s1", scopes)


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
        "housekeeping_failure": "",
    }


def test_the_grants_heartbeat_sink_beats_during_a_blocking_call_over_http(rig: Rig) -> None:
    server = McpServer(McpServerConfig(host_token=HOST_TOKEN), campaign="camp", heartbeat_seconds=0.1)
    server.register(
        "block",
        schema={"type": "object"},
        handler=lambda arguments, ctx: time.sleep(0.65) or {"done": True},
        scopes={SCOPE_SPECIALIST},
    )
    server.start()
    try:
        grant = McpSpecialistTokens(server).issue("s1", frozenset({SCOPE_SPECIALIST}))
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

    server = McpServer(McpServerConfig(host_token=HOST_TOKEN), campaign="camp")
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


def _item_lines(rig: Rig, token: str) -> list[str]:
    """What ``poll_inbox`` lists, as the lines a block carries them."""
    items = json.loads(rig.ok(token, "poll_inbox"))["items"]
    return [f"{item['kind']} {item['pointer']}: {item['summary']}" for item in items]


async def test_a_reply_carries_what_arrived_in_the_branch_inbox_since_the_last_reply(
    wait_rig: Rig, waiting: Writers
) -> None:
    token = wait_rig.token("s1")
    assert _news(wait_rig, token) == []
    await waiting.as_role(Role.TOOLBOX).write_result(result("r9"))
    status, reply = wait_rig.call(token, "queue_state")
    own, block = _texts(reply)
    assert status == 200 and json.loads(own)["queued"] == 3
    assert block.splitlines() == [REPLY_INBOX_HEADER, *_item_lines(wait_rig, token)[-1:]]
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


async def test_a_block_lists_at_most_twenty_items_and_counts_the_rest(wait_rig: Rig, waiting: Writers) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, REPLY_INBOX_LINES + 5)
    lines = _news(wait_rig, token)
    assert len(lines) == 1 + REPLY_INBOX_LINES + 1
    assert lines[-1] == "... 5 more, poll_inbox lists them"
    assert [line.split(":")[0] for line in lines[1:-1]][-1] == f"result x{REPLY_INBOX_LINES}"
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
    status, reply = wait_rig.call(token, "test_result", request_id="nope")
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
    assert [line.split(":")[0] for line in _news(wait_rig, token, "test_result", request_id="r9")][1:] == ["result x2"]


async def test_other_replies_list_the_item_of_a_request_a_result_reply_would_leave_out(
    wait_rig: Rig, waiting: Writers
) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await waiting.as_role(Role.TOOLBOX).write_result(result("r9"))
    assert _news(wait_rig, token, "cancel_test", request_id="r9")[1].startswith("result r9: ")


async def test_poll_inbox_keeps_its_own_cursor_apart_from_the_reply_block(wait_rig: Rig, waiting: Writers) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, 1)
    assert [line.split(":")[0] for line in _news(wait_rig, token)][1:] == ["result x1"]
    first = json.loads(wait_rig.ok(token, "poll_inbox"))
    assert any(item["pointer"] == "x1" for item in first["items"])
    await _land(waiting, 1, first=2)
    again = json.loads(wait_rig.ok(token, "poll_inbox", cursor=first["cursor"]))
    assert [item["pointer"] for item in again["items"]] == ["x2"]


async def test_a_poll_inbox_reply_carries_no_block_and_its_items_count_as_seen(wait_rig: Rig, waiting: Writers) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, 1)
    status, reply = wait_rig.call(token, "poll_inbox")
    assert status == 200 and len(_texts(reply)) == 1
    assert _news(wait_rig, token) == []


async def test_the_host_token_gets_no_block_and_leaves_the_specialists_unread(wait_rig: Rig, waiting: Writers) -> None:
    wait_rig.server.register(
        "host_ping", schema={"type": "object"}, handler=lambda arguments, ctx: {"ok": True}, scopes={HOST_KIND}
    )
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, 1)
    _, reply = wait_rig.call(HOST_TOKEN, "host_ping")
    assert len(_texts(reply)) == 1
    assert _news(wait_rig, token)[1].startswith("result x1: ")


def _pages(rig: Rig, token: str, cursor: str = "") -> list[dict[str, Any]]:
    """Every page ``poll_inbox`` gives from ``cursor`` until it says nothing remains, each page as the reply read."""
    pages: list[dict[str, Any]] = []
    while True:
        page = json.loads(rig.ok(token, "poll_inbox", cursor=cursor))
        pages.append(page)
        if not page["remaining"]:
            return pages
        assert page["more"] == f"{page['remaining']} more; call poll_inbox with this cursor"
        cursor = page["cursor"]


def _pointers(pages: list[dict[str, Any]]) -> list[str]:
    return [item["pointer"] for page in pages for item in page["items"]]


def test_a_poll_inbox_cursor_that_is_not_one_says_how_to_get_one(rig: Rig) -> None:
    """A cursor that is not one the inbox gave (for example ``"latest"``) is refused with a message that says what a
    cursor is, not with a JSON decode error."""
    status, reply = rig.call(rig.token("s1"), "poll_inbox", cursor="latest")
    assert status == 200 and reply["error"] == {
        "code": -32602,
        "message": "not an inbox cursor: 'latest'; pass the cursor of an earlier reply, or none to read the whole inbox",
    }


@pytest.mark.parametrize("count", ["\u00b2", "1\u00b9", "\u0661"])
def test_a_page_cursor_whose_count_is_not_ascii_digits_is_refused_as_invalid_params(rig: Rig, count: str) -> None:
    cursor = f"page:{count}:abcdef01:"
    status, reply = rig.call(rig.token("s1"), "poll_inbox", cursor=cursor)
    assert status == 200 and reply["error"]["code"] == -32602
    assert reply["error"]["message"].startswith(f"not an inbox cursor: {cursor!r}")


async def test_a_large_inbox_is_paged_with_no_item_lost_or_repeated(wait_rig: Rig, waiting: Writers) -> None:
    await _land(waiting, 3 * POLL_INBOX_MAX_ITEMS + 7)
    observer = await wait_rig.observer().poll("s1")
    assert len(observer.items) > 3 * POLL_INBOX_MAX_ITEMS
    pages = _pages(wait_rig, wait_rig.token("s1"))
    assert all(len(page["items"]) <= POLL_INBOX_MAX_ITEMS for page in pages)
    assert [len(page["items"]) for page in pages[:-1]] == [POLL_INBOX_MAX_ITEMS] * (len(pages) - 1)
    assert _pointers(pages) == [item.pointer for item in observer.items]
    assert pages[0]["remaining"] == len(observer.items) - POLL_INBOX_MAX_ITEMS
    assert pages[-1]["cursor"] == observer.cursor and "more" not in pages[-1]
    assert json.loads(wait_rig.ok(wait_rig.token("s1"), "poll_inbox", cursor=observer.cursor))["items"] == []


async def test_a_page_holds_at_most_the_byte_budget_cursor_included(
    wait_rig: Rig, waiting: Writers, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _land(waiting, 12)
    token = wait_rig.token("s1")
    whole = _pages(wait_rig, token)
    largest = max(len(json.dumps(item)) for page in whole for item in page["items"])
    budget = len(json.dumps(whole[-1]["cursor"])) + 2 * largest + 300
    monkeypatch.setattr(mcp_tools, "POLL_INBOX_MAX_BYTES", budget)
    texts: list[str] = []
    cursor = ""
    while True:
        texts.append(wait_rig.ok(token, "poll_inbox", cursor=cursor))
        page = json.loads(texts[-1])
        if not page["remaining"]:
            break
        cursor = page["cursor"]
    assert len(texts) >= 3 and all(len(text) <= budget for text in texts)
    assert _pointers([json.loads(text) for text in texts]) == _pointers(whole)


async def test_a_full_page_stays_under_the_byte_budget_that_keeps_it_clear_of_the_cli_limit(
    wait_rig: Rig, waiting: Writers
) -> None:
    await _land(waiting, 2 * POLL_INBOX_MAX_ITEMS)
    first = wait_rig.ok(wait_rig.token("s1"), "poll_inbox")
    assert len(json.loads(first)["items"]) == POLL_INBOX_MAX_ITEMS and len(first) < POLL_INBOX_MAX_BYTES


async def test_items_that_arrive_between_pages_come_after_the_rest_and_nothing_is_repeated(
    wait_rig: Rig, waiting: Writers
) -> None:
    await _land(waiting, 2 * POLL_INBOX_MAX_ITEMS)
    token = wait_rig.token("s1")
    first = json.loads(wait_rig.ok(token, "poll_inbox"))
    await _land(waiting, 5, first=2 * POLL_INBOX_MAX_ITEMS + 1)
    rest = _pages(wait_rig, token, first["cursor"])
    every = [item.pointer for item in (await wait_rig.observer().poll("s1")).items]
    assert [item["pointer"] for item in first["items"]] + _pointers(rest) == every


async def test_a_poll_inbox_page_marks_as_seen_only_the_items_it_returned(wait_rig: Rig, waiting: Writers) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, 25)
    every = (await wait_rig.observer().poll("s1")).items
    page = json.loads(wait_rig.ok(token, "poll_inbox"))
    returned = {item["pointer"] for item in page["items"]}
    unseen = [item for item in every[-25:] if item.pointer not in returned]
    assert 0 < len(unseen) <= REPLY_INBOX_LINES
    block = _news(wait_rig, token)
    assert block == [REPLY_INBOX_HEADER, *(f"{item.kind.value} {item.pointer}: {item.summary}" for item in unseen)]
    assert _news(wait_rig, token) == []


async def test_a_poll_inbox_that_returns_every_item_still_marks_all_as_seen(wait_rig: Rig, waiting: Writers) -> None:
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, 3)
    assert json.loads(wait_rig.ok(token, "poll_inbox"))["remaining"] == 0
    assert _news(wait_rig, token) == []


async def test_a_cursor_in_the_middle_of_a_page_is_refused_when_it_is_not_one(wait_rig: Rig) -> None:
    _, reply = wait_rig.call(wait_rig.token("s1"), "poll_inbox", cursor="page:x:")
    assert reply["error"]["code"] == -32602


class ScriptedInbox:
    """A blackboard whose inbox is a list the test edits between calls; every poll answers the whole list."""

    def __init__(self, count: int) -> None:
        self.items = [
            InboxItem(InboxKind.RESULT, "s1", f"x{number}", f"result x{number}", 1.0) for number in range(count)
        ]

    async def poll(self, branch: str, cursor: str = "") -> InboxPage:
        return InboxPage(tuple(self.items), f"end-{len(self.items)}")


def _scripted_rig(inbox: ScriptedInbox) -> Rig:
    server = McpServer(McpServerConfig(host_token=HOST_TOKEN), campaign="camp")
    register_specialist_tools(server, toolbox=FakeToolbox(), blackboards=lambda branch: inbox)  # type: ignore[arg-type,return-value]
    server.start()
    return Rig(server, FakeToolbox(), Path(), FakeClock())


@pytest.mark.parametrize("edit", ["vanishes", "appears"])
def test_a_page_cursor_resumes_after_the_last_item_it_returned_when_the_feed_moved_under_it(edit: str) -> None:
    """The blackboard derives some items from the claims a branch holds now, so an item before the cursor can vanish."""
    inbox = ScriptedInbox(2 * POLL_INBOX_MAX_ITEMS + 5)
    rig = _scripted_rig(inbox)
    try:
        token = rig.token("s1")
        first = json.loads(rig.ok(token, "poll_inbox"))
        assert [item["pointer"] for item in first["items"]] == [f"x{n}" for n in range(POLL_INBOX_MAX_ITEMS)]
        if edit == "vanishes":
            del inbox.items[3]
        else:
            inbox.items.insert(3, InboxItem(InboxKind.BRIEF, "s1", "head", "pitfall", 1.0))
        rest = _pages(rig, token, first["cursor"])
        assert _pointers(rest) == [f"x{n}" for n in range(POLL_INBOX_MAX_ITEMS, 2 * POLL_INBOX_MAX_ITEMS + 5)]
    finally:
        rig.server.stop()


async def test_a_poll_inbox_page_with_none_of_the_unread_items_keeps_the_reply_block_coming(
    wait_rig: Rig, waiting: Writers, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``poll_inbox`` with no cursor on a feed longer than one page returns none of the token's unread items, so the
    reply cursor moves past none of them: it must stay one the next reply can read, and that reply lists them."""
    await _land(waiting, POLL_INBOX_MAX_ITEMS + 5)
    token = wait_rig.token("s1")
    _news(wait_rig, token)
    await _land(waiting, 3, first=POLL_INBOX_MAX_ITEMS + 6)
    page = json.loads(wait_rig.ok(token, "poll_inbox"))
    assert page["remaining"] and not {item["pointer"] for item in page["items"]} & {"x26", "x27", "x28"}
    with caplog.at_level("WARNING"):
        news = _news(wait_rig, token)
    assert [line.split(":")[0] for line in news] == [REPLY_INBOX_HEADER[:-1], "result x26", "result x27", "result x28"]
    assert _news(wait_rig, token) == []
    assert not [record for record in caplog.records if record.levelname == "WARNING"]


class CursorInbox:
    """A blackboard whose cursor is how many items come before it (``at-<n>``); like the blackboard's, a cursor it
    never gave is a ``ValueError``."""

    def __init__(self) -> None:
        self.items: list[InboxItem] = []

    def land(self, count: int) -> None:
        first = len(self.items)
        self.items += [
            InboxItem(InboxKind.RESULT, "s1", f"x{n}", f"result x{n}", float(n)) for n in range(first, first + count)
        ]

    async def poll(self, branch: str, cursor: str = "") -> InboxPage:
        start = 0
        if cursor:
            number = cursor.removeprefix("at-")
            if not (cursor.startswith("at-") and number.isdigit() and int(number) <= len(self.items)):
                raise ValueError(f"not an inbox cursor: {cursor!r}")
            start = int(number)
        return InboxPage(tuple(self.items[start:]), f"at-{len(self.items)}")


_S1 = McpPrincipal(SPECIALIST_KIND, "specialist-s1", "s1", "camp", frozenset({SCOPE_SPECIALIST}))


async def _unread(inbox: CursorInbox, cursor: str) -> tuple[InboxItem, ...]:
    """The items the feed reads from ``cursor``; raises when the feed cannot read it."""
    return (await mcp_tools._read_feed(inbox, "s1", cursor)).items  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", range(120))
async def test_every_cursor_the_service_hands_out_reads_back_and_drops_no_unread_item(seed: int) -> None:
    """Random runs of landings, ``poll_inbox`` pages from every cursor it gave, failed polls and other replies, over
    feeds from empty to several pages: every cursor a page or a reply note carries is one the feed reads, and the reply
    cursor drops none of its unread items that the poll did not return."""
    rng = random.Random(seed)
    inbox = CursorInbox()
    annotate = mcp_tools.reply_inbox(lambda branch: inbox)  # type: ignore[arg-type,return-value]
    poll = mcp_tools._poll_inbox(lambda branch: inbox)  # type: ignore[arg-type,return-value]
    handed, reply_cursor = [""], None
    for _ in range(25):
        step = rng.choice(["land", "land", "poll", "poll", "poll", "failed poll", "reply"])
        if step == "land":
            inbox.land(
                rng.choice([1, 2, 5, POLL_INBOX_MAX_ITEMS - 1, POLL_INBOX_MAX_ITEMS, 2 * POLL_INBOX_MAX_ITEMS + 3])
            )
            continue
        if reply_cursor is None:
            reply_cursor = (await annotate(ReplyCall(_S1, "queue_state", {}, False), None)).cursor
        before = await _unread(inbox, reply_cursor)
        if step == "reply":
            note = await annotate(ReplyCall(_S1, "queue_state", {}, False), reply_cursor)
            returned: set[InboxItem] = set(before)
        else:
            cursor = rng.choice(handed)
            page = await poll({"cursor": cursor}, CallContext(_S1, "poll_inbox"))
            await _unread(inbox, page["cursor"])
            handed.append(page["cursor"])
            failed = step == "failed poll"
            note = await annotate(ReplyCall(_S1, "poll_inbox", {"cursor": cursor}, failed), reply_cursor)
            returned = set() if failed else {item for item in inbox.items if jsonable(item) in page["items"]}
        after = await _unread(inbox, note.cursor)
        assert set(before) - returned <= set(after), (seed, reply_cursor, note.cursor)
        reply_cursor = note.cursor


def _bad_cursor(feed: Any, count: int) -> str:
    """What ``_Feed.after`` made before the fix: a page cursor with an empty fingerprint where no item was returned."""
    if count >= len(feed.items):
        return str(feed.end)
    anchor = mcp_tools._fingerprint(feed.items[count - 1]) if count else feed.anchor
    return f"page:{feed.skipped + count}:{anchor}:{feed.base}"


async def test_the_old_cursor_with_no_returned_item_was_one_the_feed_refuses() -> None:
    inbox = CursorInbox()
    inbox.land(3)
    feed = await mcp_tools._read_feed(inbox, "s1", "at-1")  # type: ignore[arg-type]
    assert _bad_cursor(feed, 0) == "page:0::at-1"
    with pytest.raises(InvalidParamsError, match="not an inbox cursor"):
        await _unread(inbox, _bad_cursor(feed, 0))
    assert feed.after(0) == "at-1" and await _unread(inbox, feed.after(0)) == tuple(inbox.items[1:])


# --- what start_analysis tells a specialist about each tool ---------------------------------------------------------


def test_the_analysis_guides_name_no_knob_no_kernel_constant_and_no_pull_request() -> None:
    described = mcp_tools._start_analysis_description(ANALYSIS_TOOLS)
    assert not knob_words_named(described) and not pull_requests_named(described)
    assert not server_options_named(described) and "test-backend-ops" not in described
