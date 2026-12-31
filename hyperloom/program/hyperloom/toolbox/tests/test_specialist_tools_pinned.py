# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The specialist tools as a client is given them, word for word.

``data/specialist_tools.json`` holds what ``tools/list`` answers for each kind of session: every tool's name,
description and input schema, in order. A model reads these texts and a client checks its arguments against these
schemas, so a change to one is a change of the interface. The blackboard's own tools follow them and are the
blackboard's to define; they are compared with its definitions. The rest pins the replies the other tests only sample:
the exact text of a refusal and the exact document of an answer.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.tests.factories import FakeClock
from hyperloom.blackboard.tests.sessions import Writers
from hyperloom.blackboard.tools import blackboard_tools
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.blackboard.interfaces import Blackboard
from hyperloom.contracts.blackboard.records import Withdrawal
from hyperloom.contracts.recipe import KernelArtifact, KernelKind
from hyperloom.contracts.toolbox import (
    Backpressure,
    BuildState,
    RejectionCode,
    RequestRejected,
    Toolbox,
    UnknownTestRequest,
    WorkloadKind,
)
from hyperloom.mcp.server import McpPrincipal, McpServer, ReplyCall
from hyperloom.toolbox import mcp_tools
from hyperloom.toolbox.mcp_tools import (
    REPLY_INBOX_HEADER,
    REPLY_INBOX_LINES,
    SpecialistToolOptions,
    jsonable,
    register_specialist_tools,
    reply_inbox,
)
from hyperloom.toolbox.option_reviews import OptionReviews
from hyperloom.toolbox.tests.test_mcp_tools import Rig, _land, _running, seeded, waiting  # noqa: F401
from hyperloom.toolbox.tests.test_option_reviews import reviewed_toolbox

GOLDEN = Path(__file__).parent / "data" / "specialist_tools.json"
SUBMIT = {"kind": "test", "purpose": "explore", "parent_commit": "c1"}
FORBIDDEN = -32001
INVALID_PARAMS = -32602


class Serving:
    """Stands in for the toolbox as the analysis starter: it serves ``analysis_tools`` and answers as it is told."""

    def __init__(self, *analysis_tools: str) -> None:
        self.analysis_tools = analysis_tools
        self.asked: list[tuple[Any, ...]] = []
        self.answer: Any = "job-1"

    async def submit_analysis(self, branch: str, tool: str, params: Any, profile_request_id: str = "") -> str:
        self.asked.append((branch, tool, params, profile_request_id))
        if isinstance(self.answer, Exception):
            raise self.answer
        return str(self.answer)

    async def analysis_result(self, branch: str, job_id: str) -> Any:
        self.asked.append((branch, job_id))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


#: The kinds of session whose tools are pinned, by the name the golden file keeps them under.
SESSIONS = {
    "installed_inferencex": SpecialistToolOptions(),
    "checkout_built_agentx_with_option_reviews_serving_trace_and_knob_tune": SpecialistToolOptions(
        native_server=True,
        workload=WorkloadKind.AGENTX,
        option_reviews=cast(OptionReviews, object()),
        analysis=Serving("trace", "knob_tune"),
    ),
    "serving_trace": SpecialistToolOptions(analysis=Serving("trace")),
    "serving_knob_tune": SpecialistToolOptions(analysis=Serving("knob_tune")),
    "serving_no_analysis_tool": SpecialistToolOptions(analysis=Serving()),
}


def listed(options: SpecialistToolOptions) -> list[dict[str, Any]]:
    """What ``tools/list`` answers a specialist of a session registered with ``options``."""
    server = McpServer(campaign="camp")
    register_specialist_tools(
        server, toolbox=cast(Toolbox, object()), blackboards=cast(Any, lambda branch: None), options=options
    )
    message = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
    reply = server.handle_post(McpPrincipal("specialist-s1", "s1", "camp"), "", message)
    return list(reply.body["result"]["tools"])


def own_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [tool for tool in tools if not tool["name"].startswith("blackboard_")]


@pytest.mark.parametrize("session", sorted(SESSIONS))
def test_every_tool_is_listed_with_the_name_description_and_schema_it_had(session: str) -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))

    tools = listed(SESSIONS[session])

    assert sorted(golden) == sorted(SESSIONS)
    assert json.dumps(own_tools(tools), indent=1) == json.dumps(golden[session], indent=1)


@pytest.mark.parametrize("session", sorted(SESSIONS))
def test_the_blackboard_s_tools_follow_with_the_blackboard_s_own_definitions(session: str) -> None:
    tools = listed(SESSIONS[session])
    defined = blackboard_tools(cast(Blackboard, None), branch="", ttl_seconds=600.0)

    assert tools[len(own_tools(tools)) :] == [
        {"name": tool.name, "description": tool.description, "inputSchema": dict(tool.input_schema)} for tool in defined
    ]


@pytest.fixture
def rig(seeded: tuple[Path, FakeClock]) -> Iterator[Rig]:
    yield from _running(seeded, SpecialistToolOptions(claim_ttl_seconds=60.0))


@pytest.fixture
def serving() -> Serving:
    return Serving("trace")


@pytest.fixture
def analysis_rig(seeded: tuple[Path, FakeClock], serving: Serving) -> Iterator[Rig]:
    yield from _running(seeded, SpecialistToolOptions(claim_ttl_seconds=60.0, analysis=serving))


@pytest.fixture
def waiting_rig(seeded: tuple[Path, FakeClock], waiting: Writers) -> Iterator[Rig]:
    yield from _running(seeded, SpecialistToolOptions(claim_ttl_seconds=60.0, wait_poll_seconds=0.05))


def test_a_measured_test_is_answered_with_its_result_judgement_and_conclusion(rig: Rig) -> None:
    body = json.loads(rig.ok(rig.token("s1"), "wait_test", request_id="r1"))

    assert list(body) == ["request_id", "state", "withdrawal_reason", "result", "judgement", "conclusion"]
    assert (body["request_id"], body["state"], body["withdrawal_reason"]) == ("r1", "measured", "")
    assert body["conclusion"] == "committed" and body["judgement"]["verdict"] == "improved"


async def test_a_withdrawn_test_is_answered_at_once_as_withdrawn_with_its_reason(
    waiting_rig: Rig, waiting: Writers
) -> None:
    await waiting.as_role(Role.TOOLBOX).write_withdrawal(Withdrawal("r9", "branch stopped"))

    body = json.loads(waiting_rig.ok(waiting_rig.token("s1"), "wait_test", request_id="r9", wait_seconds=45))

    assert body == {
        "request_id": "r9",
        "state": "withdrawn",
        "withdrawal_reason": "branch stopped",
        "result": None,
        "judgement": None,
        "conclusion": None,
    }


def test_a_test_the_toolbox_cannot_take_back_is_an_error_result_naming_the_error(rig: Rig) -> None:
    async def unknown(request_id: str) -> Any:
        raise UnknownTestRequest(request_id)

    rig.toolbox.cancel = unknown  # type: ignore[method-assign]

    assert rig.failed(rig.token("s1"), "cancel_test", request_id="r1") == "UnknownTestRequest: r1"


def test_queue_state_is_the_whole_state_then_its_two_totals(rig: Rig) -> None:
    body = json.loads(rig.ok(rig.token("s1"), "queue_state"))

    assert body == {
        "queued_by_priority": {"0": 1, "1": 2, "2": 0, "3": 0, "4": 0},
        "running_by_branch": {"s1": 1},
        "queued_by_branch": {},
        "cold_start_seconds": None,
        "pending_build_by_branch": {},
        "builds": [],
        "k_by_branch": {},
        "free_slots_by_branch": {},
        "free_test_slots": 0,
        "idle_test_slots": 0,
        "queued": 3,
        "running": 1,
    }
    assert list(body)[-2:] == ["queued", "running"]


def test_a_full_queue_is_an_error_result_that_says_to_submit_again(rig: Rig) -> None:
    rig.toolbox.refuse = Backpressure("s1", 9, 8)

    assert rig.failed(rig.token("s1"), "submit_test", **SUBMIT) == (
        "backpressure: branch 's1' has 9 tests queued, the limit is 8; submit again later"
    )


ARTIFACT = KernelArtifact(
    KernelKind.GEMM,
    "gemm_a8w8",
    "kernel/gemm/gemm_a8w8/" + "a" * 64 + ".csv",
    "a" * 64,
    {"load": {"via": "env_file", "env": "AITER_CONFIG_GEMM_A8W8"}},
)


def test_a_table_is_put_as_utf8_bytes_and_answered_with_its_artifact(rig: Rig) -> None:
    put: list[tuple[Any, ...]] = []

    async def put_kernel_artifact(*arguments: Any) -> KernelArtifact:
        put.append(arguments)
        return ARTIFACT

    rig.toolbox.put_kernel_artifact = put_kernel_artifact  # type: ignore[attr-defined]
    token = rig.token("s1")
    table = {"kind": "gemm", "env": "AITER_CONFIG_GEMM_A8W8", "content": "M,N\n1,\u20ac\n"}

    bare = json.loads(rig.ok(token, "put_kernel_artifact", **table))
    named = json.loads(rig.ok(token, "put_kernel_artifact", **table, target="gemm_a8w8", rows_only=True))

    assert bare == named == ARTIFACT.to_document()
    assert put == [
        (KernelKind.GEMM, None, "AITER_CONFIG_GEMM_A8W8", "M,N\n1,\u20ac\n".encode(), False),
        (KernelKind.GEMM, "gemm_a8w8", "AITER_CONFIG_GEMM_A8W8", "M,N\n1,\u20ac\n".encode(), True),
    ]


def test_a_table_the_toolbox_refuses_or_that_is_not_utf8_text_is_refused_by_name(rig: Rig) -> None:
    async def refuse(*arguments: Any) -> KernelArtifact:
        raise RequestRejected("the variable loads gemm_a8w8", RejectionCode.KERNEL_VARIABLE_TAKEN)

    rig.toolbox.put_kernel_artifact = refuse  # type: ignore[attr-defined]
    token = rig.token("s1")
    table = {"kind": "gemm", "env": "AITER_CONFIG_GEMM_A8W8"}

    refused = rig.failed(token, "put_kernel_artifact", **table, content="M,N\n")
    _, lone_surrogate = rig.call(token, "put_kernel_artifact", **table, content="\ud800")

    assert refused == "rejected (kernel_variable_taken): the variable loads gemm_a8w8"
    assert lone_surrogate["error"] == {"code": INVALID_PARAMS, "message": "content is not UTF-8 text"}


def _start_analysis(rig: Rig, **arguments: Any) -> tuple[bool, str]:
    """Whether ``start_analysis`` with ``arguments``, asked by ``s1``, was an error result, and its text."""
    call = {"name": "start_analysis", "arguments": arguments}
    status, reply = rig.post(rig.token("s1"), {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call})
    assert status == 200 and "result" in reply, reply
    return reply["result"]["isError"], reply["result"]["content"][0]["text"]


def test_a_session_without_an_analysis_starter_refuses_start_analysis_with_these_words(rig: Rig) -> None:
    assert _start_analysis(rig, tool="trace") == (
        True,
        "rejected (no_tool_executor): this campaign runs no asynchronous tool executor",
    )


def test_start_analysis_asks_for_the_branch_of_the_token_and_answers_the_job_id(
    analysis_rig: Rig, serving: Serving
) -> None:
    bare = _start_analysis(analysis_rig, tool="trace")
    full = _start_analysis(analysis_rig, tool="trace", params={"note": 1}, profile_request_id="p1")
    serving.answer = RequestRejected("name the profile test", RejectionCode.PROFILE_REQUIRED)
    refused = _start_analysis(analysis_rig, tool="trace")

    assert bare == full == (False, '{"job_id": "job-1"}')
    assert serving.asked[:2] == [("s1", "trace", {}, ""), ("s1", "trace", {"note": 1}, "p1")]
    assert refused == (True, "rejected (profile_required): name the profile test")


def test_analysis_result_answers_a_short_record_whole_and_names_a_job_that_is_not_the_branch_s(
    analysis_rig: Rig, serving: Serving
) -> None:
    token = analysis_rig.token("s1")
    serving.answer = {"job_id": "j1", "status": "succeeded", "result": {"n": 1}}

    whole = json.loads(analysis_rig.ok(token, "analysis_result", job_id="j1"))
    serving.answer = LookupError("no job 'j2'")
    unknown = analysis_rig.failed(token, "analysis_result", job_id="j2")
    serving.answer = PermissionError("job 'j3' is not one of branch 's1'")
    _, foreign = analysis_rig.call(token, "analysis_result", job_id="j3")

    assert whole == {"job_id": "j1", "status": "succeeded", "result": {"n": 1}}
    assert serving.asked == [("s1", "j1"), ("s1", "j2"), ("s1", "j3")]
    assert unknown == "this toolbox ran no job 'j2'"
    assert foreign["error"] == {"code": FORBIDDEN, "message": "a specialist reads the jobs of its own branch only"}


def test_a_long_record_is_cut_into_these_pages(
    analysis_rig: Rig, serving: Serving, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quote or a backslash of a page is two characters of its reply. A bound that leaves a page no room still sends
    one character a page, so every page moves on."""
    token = analysis_rig.token("s1")

    def read(rows: int, bound: int) -> tuple[str, list[dict[str, Any]]]:
        serving.answer = {"job_id": "j1", "rows": ['a"b\\c'] * rows}
        monkeypatch.setattr(mcp_tools, "ANALYSIS_RESULT_MAX_CHARS", bound)
        pages: list[dict[str, Any]] = []
        offset: int | None = 0
        while offset is not None:
            pages.append(json.loads(analysis_rig.ok(token, "analysis_result", job_id="j1", offset=offset)))
            offset = pages[-1]["next_offset"]
        return json.dumps(serving.answer), pages

    text, pages = read(30, 200)
    past = analysis_rig.failed(token, "analysis_result", job_id="j1", offset=len(text))
    short, crowded = read(12, 138)

    assert "".join(page["page"] for page in pages) == text and len(text) == 356
    assert pages[0] == {
        "job_id": "j1",
        "chars": 356,
        "offset": 0,
        "page": '{"job_id": "j1", "rows": ["a\\"b\\\\c", "a\\"b\\',
        "next_offset": 43,
        "more": "call analysis_result with offset 43 for the next page",
    }
    assert list(pages[0]) == ["job_id", "chars", "offset", "page", "next_offset", "more"]
    assert [page["offset"] for page in pages] == [0, 43, 81, 118, 155, 192, 229, 265, 302, 339]
    assert all(len(json.dumps(page)) <= 200 for page in pages)
    assert pages[-1] == {"job_id": "j1", "chars": 356, "offset": 339, "page": text[339:], "next_offset": None}
    assert past == "offset 356 is past the end of the 356 characters of the result record of j1"
    assert "".join(page["page"] for page in crowded) == short
    assert [page["offset"] for page in crowded] == list(range(len(short)))


def test_an_entry_the_review_cannot_take_is_refused_with_these_words(
    seeded: tuple[Path, FakeClock],
    tmp_path: Path,
) -> None:
    directory = tmp_path / "MB-toolbox"
    directory.mkdir()
    options = SpecialistToolOptions(claim_ttl_seconds=60.0, option_reviews=reviewed_toolbox(directory))
    entries = [{"option": "--nope", "verdict": "candidate", "note": "read in the source"}]

    for reviewed in _running(seeded, options):
        refused = reviewed.failed(reviewed.token("s1"), "option_review", entries=entries)

    assert refused == "nothing recorded: --nope: the server lists no such option"


def test_a_blackboard_tool_s_error_is_an_error_result_without_the_error_prefix(rig: Rig) -> None:
    refused = rig.failed(rig.token("s1"), "blackboard_record", request_id="nope")

    assert refused.startswith("UnknownRequest") and "error:" not in refused


async def test_the_reply_cursor_is_compact_json_of_the_feed_cursor_and_the_items_held_back(
    seeded: tuple[Path, FakeClock],
    waiting: Writers,
) -> None:
    root, clock = seeded

    def blackboards(branch: str) -> LocalBlackboard:
        return LocalBlackboard(root, Writer(Role.SPECIALIST_RUNTIME, branch, branch), clock=clock)

    annotate = reply_inbox(blackboards)
    call = ReplyCall(McpPrincipal("specialist-s1", "s1", "camp"), "queue_state", {}, is_error=False)

    first = await annotate(call, None)
    await _land(waiting, REPLY_INBOX_LINES + 2)
    unread = await blackboards("s1").poll("s1", json.loads(first.cursor)["feed"])
    second = await annotate(call, first.cursor)
    third = await annotate(call, second.cursor)

    lines = [f"{item.kind.value} {item.pointer}: {item.summary}" for item in unread.items]
    assert first.text == "" and json.loads(first.cursor)["held"] == []
    assert first.cursor == json.dumps(json.loads(first.cursor), separators=(",", ":"))
    assert second.text.splitlines() == [
        REPLY_INBOX_HEADER,
        *lines[:REPLY_INBOX_LINES],
        "... 2 more, listed in your next tool reply",
    ]
    assert json.loads(second.cursor) == {
        "feed": unread.cursor,
        "held": [[f"x{number}", lines[number - 1]] for number in (REPLY_INBOX_LINES + 1, REPLY_INBOX_LINES + 2)],
    }
    assert second.cursor == json.dumps(json.loads(second.cursor), separators=(",", ":"))
    assert third.text.splitlines() == [REPLY_INBOX_HEADER, *lines[REPLY_INBOX_LINES:]]
    assert json.loads(third.cursor)["held"] == []


def test_jsonable_spells_sets_tuples_and_enums_as_json_lists_and_values() -> None:
    assert jsonable({1: (BuildState.READY, frozenset({"a"}), {"b"}), "n": None}) == {
        "1": ["ready", ["a"], ["b"]],
        "n": None,
    }
