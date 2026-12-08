# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import io
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]

from hyperloom.orchestrator.specialists.launch_env import CODEX_BYPASS_FLAG
from hyperloom_multibranch.contracts.llm_prices import TokenCounts
from hyperloom_multibranch.specialist.agent_session import TurnLog
from hyperloom_multibranch.scheduling.local_peers import specialist_env
from hyperloom_multibranch.specialist.backends import codex_cli
from hyperloom_multibranch.specialist.backends.codex import Codex
from hyperloom_multibranch.specialist.backends.codex_cli import SESSIONS_FILE, Turn
from hyperloom_multibranch.specialist.backends.dsh import PACKAGES
from hyperloom_multibranch.specialist.backends.dsh_cli import Rows
from hyperloom_multibranch.specialist.llm_usage import launch_usage

SID, MODEL, TURN = "0b9c3f6e-conversation", "gpt-6-astra", "turn-1"
GATEWAY = {"OPENAI_BASE_URL": "https://gateway.invalid/v1", "OPENAI_API_KEY": "gateway-key"}


def _note(method: str, **payload: object) -> SimpleNamespace:
    """One notification of the app-server, its payload as the SDK words it."""
    return SimpleNamespace(method=method, payload={"threadId": "thread-1", "turnId": TURN, **payload})


def _item(method: str, kind: str, **fields: object) -> SimpleNamespace:
    return _note(method, item={"type": kind, "id": f"{kind}-1", **fields})


def _usage(total: int, *, input_tokens: int, cached: int = 0, written: int = 0, output: int = 0) -> SimpleNamespace:
    """The count of one model call that ended, and the thread's running ``total`` after it."""
    last = {
        "inputTokens": input_tokens,
        "cachedInputTokens": cached,
        "cacheWriteInputTokens": written,
        "outputTokens": output,
        "reasoningOutputTokens": 0,
        "totalTokens": input_tokens + output,
    }
    usage = {"last": last, "total": {**last, "totalTokens": total}, "modelContextWindow": 258_400}
    return _note("thread/tokenUsage/updated", tokenUsage=usage)


def _completed(status: str = "completed", error: dict | None = None) -> SimpleNamespace:
    return _note("turn/completed", turn={"id": TURN, "status": status, "error": error, "items": []})


#: A turn that runs one command and replies, as the app-server reported one against the gateway: the call that asked
#: for the command is counted after the command ran, and every count comes once.
A_TURN = [
    _note("turn/started", turn={"id": TURN, "status": "inProgress"}),
    _item("item/started", "userMessage"),
    _item("item/completed", "reasoning", summary=["Run the command."], content=[]),
    _item("item/started", "commandExecution", command="/bin/bash -lc 'echo hi'", cwd="/wt", status="inProgress"),
    _item(
        "item/completed", "commandExecution", command="echo hi", aggregatedOutput="hi\n", exitCode=0, status="completed"
    ),
    _usage(7934, input_tokens=7848, written=7845, output=86),
    _item("item/completed", "agentMessage", text="hi", phase="final_answer"),
    _usage(15904, input_tokens=7962, cached=7845, written=114, output=8),
    _usage(15904, input_tokens=7962, cached=7845, written=114, output=8),
    _completed(),
]


def _turn(notes: list[SimpleNamespace]) -> tuple[Turn, list[dict]]:
    out = io.StringIO()
    turn = Turn(Rows(out), SID, MODEL)
    for note in notes:
        turn.note(note.method, note.payload)
    turn.ended()
    rows = [json.loads(line) for line in out.getvalue().splitlines()]
    return turn, [*rows, turn.result_row(2.5)]


def test_a_turn_is_written_as_the_rows_a_claude_cli_writes_each_call_counted_once() -> None:
    _, rows = _turn(A_TURN)

    thinking, use, result, call, reply, call2, ended = rows
    assert thinking["message"]["content"] == [{"type": "thinking", "thinking": "Run the command."}]
    assert use["message"]["content"][0] | {"id": ""} == {
        "type": "tool_use",
        "id": "",
        "name": "Bash",
        "input": {"command": "/bin/bash -lc 'echo hi'", "cwd": "/wt"},
    }
    tool_result = result["message"]["content"][0]
    assert (result["type"], tool_result["content"], tool_result["is_error"]) == ("user", "hi\n", False)
    assert tool_result["tool_use_id"] == use["message"]["content"][0]["id"]
    # The input Codex counts holds what was read from the cache and what was written to it.
    assert call["message"]["usage"] == {
        "input_tokens": 3,
        "output_tokens": 86,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 7845,
    }
    assert (call["message"]["model"], call["message"]["content"]) == (MODEL, [])
    assert reply["message"]["content"] == [{"type": "text", "text": "hi"}]
    assert call2["message"]["usage"]["cache_read_input_tokens"] == 7845
    assert {row["session_id"] for row in rows} == {SID}
    assert ended == {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": 2500,
        "num_turns": 2,
        "result": "hi",
        "session_id": SID,
        "usage": {
            "input_tokens": 3 + 3,
            "output_tokens": 94,
            "cache_read_input_tokens": 7845,
            "cache_creation_input_tokens": 7845 + 114,
        },
    }


def test_the_rows_read_as_a_launch_s_spend_and_its_turn(tmp_path: Path) -> None:
    _, rows = _turn(A_TURN)
    log = tmp_path / "process.log"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    turns = TurnLog(log)

    assert launch_usage(log).tokens == {MODEL: TokenCounts(6, 94, 7845, 7959)}
    assert turns.ended() == 1 and turns.succeeded and turns.worked()
    assert turns.context == 7962


def test_a_tool_call_of_an_mcp_server_is_named_as_a_claude_cli_names_it_and_its_error_is_one() -> None:
    call = {"server": "hyperloom", "tool": "submit_test", "arguments": {"branch": "s1"}, "status": "inProgress"}
    failed = {**call, "status": "failed", "error": {"message": "the queue is full"}}
    answered = {**call, "status": "completed", "result": {"content": [{"type": "text", "text": "queued"}]}}
    _, rows = _turn(
        [
            _item("item/started", "mcpToolCall", **call),
            _item("item/completed", "mcpToolCall", **failed),
            _item("item/completed", "mcpToolCall", **answered),
            _completed(),
        ]
    )

    use, refused, queued, _ = rows
    assert use["message"]["content"][0]["name"] == "mcp__hyperloom__submit_test"
    assert use["message"]["content"][0]["input"] == {"branch": "s1"}
    assert refused["message"]["content"][0] | {"tool_use_id": ""} == {
        "type": "tool_result",
        "tool_use_id": "",
        "content": "the queue is full",
        "is_error": True,
    }
    assert (queued["message"]["content"][0]["content"], queued["message"]["content"][0]["is_error"]) == (
        "queued",
        False,
    )


def test_a_command_that_exits_non_zero_is_an_error_result() -> None:
    _, rows = _turn(
        [
            _item("item/completed", "commandExecution", aggregatedOutput="no", exitCode=2, status="completed"),
            _completed(),
        ]
    )

    assert rows[0]["message"]["content"][0]["is_error"] is True


def test_a_turn_past_the_model_s_window_ends_as_a_claude_cli_s_too_long_conversation(tmp_path: Path) -> None:
    error = {"message": "context window exceeded", "codexErrorInfo": "contextWindowExceeded"}
    _, rows = _turn([_completed("failed", error)])
    log = tmp_path / "process.log"
    log.write_text(json.dumps(rows[-1]) + "\n")
    turns = TurnLog(log)
    turns.ended()

    assert rows[-1] | {"usage": None} == {
        "type": "result",
        "subtype": "error_during_execution",
        "is_error": True,
        "duration_ms": 2500,
        "num_turns": 0,
        "result": "contextWindowExceeded: context window exceeded",
        "session_id": SID,
        "usage": None,
        "stop_reason": "model_context_window_exceeded",
    }
    assert turns.context_exceeded and not turns.succeeded


def test_a_gateway_failure_carries_its_status_and_each_retry_is_said() -> None:
    failure = {
        "message": "unexpected status 503",
        "codexErrorInfo": {"responseStreamDisconnected": {"httpStatusCode": 503}},
    }
    _, rows = _turn([_note("error", error=failure, willRetry=True), _completed("failed", failure)])

    retry, ended = rows
    assert retry == {
        "type": "system",
        "subtype": "api_retry",
        "error_status": 503,
        "error": "unexpected status 503",
        "session_id": SID,
    }
    assert (ended["is_error"], ended["api_error_status"]) == (True, 503)
    # The kind of failure leads the result, which says a call that never got an answer from one the gateway refused.
    assert ended["result"] == "responseStreamDisconnected: unexpected status 503"


@pytest.mark.parametrize(
    ("notes", "said"), [([], "the turn ended unfinished"), ([_completed("interrupted")], "interrupted")]
)
def test_a_turn_that_did_not_complete_is_an_error(notes: list, said: str) -> None:
    _, rows = _turn(notes)

    assert rows[-1]["is_error"] and said in rows[-1]["result"]


def test_a_rerouted_model_names_the_calls_after_it() -> None:
    _, rows = _turn([_note("model/rerouted", fromModel=MODEL, toModel="gpt-6-1-sol"), _usage(10, input_tokens=10)])

    assert rows[0]["message"]["model"] == "gpt-6-1-sol"


_THREAD, _TURN = "01a22b74-770f-7c91-a7ba-87bedf4a42d2", "01a22b74-77a4-7041-9a78-f4418e09f482"
_COMMAND = {
    "aggregatedOutput": None,
    "command": "/bin/bash -lc 'echo hi'",
    "commandActions": [{"command": "echo hi", "type": "unknown"}],
    "cwd": "/tmp/work",
    "id": "exec-db2a0787-df29-4645-a637-e4511d4c0ec9",
    "processId": "37435",
    "source": "unifiedExecStartup",
    "startedAtMs": 1796025388364,
    "status": "inProgress",
    "type": "commandExecution",
}
_REPLY = {"id": "msg_0c14", "phase": "final_answer", "startedAtMs": 1796025393119, "text": "hi", "type": "agentMessage"}


def _counts(write: int, cached: int, inputs: int, output: int) -> dict[str, int]:
    return {
        "cacheWriteInputTokens": write,
        "cachedInputTokens": cached,
        "inputTokens": inputs,
        "outputTokens": output,
        "reasoningOutputTokens": 0,
        "totalTokens": inputs + output,
    }


#: The notifications of a real turn against the gateway that ran one command and replied, by the SDK's model of each.
REAL_TURN = [
    ("item/started", "ItemStartedNotification", {"item": _COMMAND, "startedAtMs": 1796025388364}),
    (
        "item/completed",
        "ItemCompletedNotification",
        {
            "completedAtMs": 1796025388365,
            "item": {**_COMMAND, "aggregatedOutput": "hi\n", "durationMs": 0, "exitCode": 0, "status": "completed"},
        },
    ),
    (
        "thread/tokenUsage/updated",
        "ThreadTokenUsageUpdatedNotification",
        {
            "tokenUsage": {
                "last": _counts(7834, 0, 7837, 63),
                "modelContextWindow": 258400,
                "total": _counts(7834, 0, 7837, 63),
            }
        },
    ),
    ("item/completed", "ItemCompletedNotification", {"completedAtMs": 1796025393119, "item": _REPLY}),
    (
        "thread/tokenUsage/updated",
        "ThreadTokenUsageUpdatedNotification",
        {
            "tokenUsage": {
                "last": _counts(88, 7834, 7925, 5),
                "modelContextWindow": 258400,
                "total": _counts(7922, 7834, 15762, 68),
            }
        },
    ),
    (
        "turn/completed",
        "TurnCompletedNotification",
        {
            "turn": {
                "durationMs": 10304,
                "error": None,
                "id": _TURN,
                "items": [_REPLY],
                "itemsView": "summary",
                "startedAt": 1796025382,
                "status": "completed",
            }
        },
    ),
]


def test_a_real_turn_as_the_installed_sdk_words_it_is_read_from_its_models() -> None:
    v2 = pytest.importorskip("openai_codex.generated.v2_all")
    typed = [
        SimpleNamespace(
            method=method,
            payload=codex_cli._plain(getattr(v2, model).model_validate({"threadId": _THREAD, "turnId": _TURN, **body})),
        )
        for method, model, body in REAL_TURN
    ]

    use, result, call, reply, call2, ended = _turn(typed)[1]

    assert use["message"]["content"][0]["input"] == {"command": "/bin/bash -lc 'echo hi'", "cwd": "/tmp/work"}
    assert result["message"]["content"][0] | {"tool_use_id": ""} == {
        "type": "tool_result",
        "tool_use_id": "",
        "content": "hi\n",
        "is_error": False,
    }
    assert call["message"]["usage"] == {
        "input_tokens": 3,
        "output_tokens": 63,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 7834,
    }
    assert reply["message"]["content"] == [{"type": "text", "text": "hi"}]
    assert call2["message"]["usage"]["cache_read_input_tokens"] == 7834
    assert (ended["is_error"], ended["num_turns"], ended["result"]) == (False, 2, "hi")
    assert ended["usage"] == {
        "input_tokens": 6,
        "output_tokens": 68,
        "cache_read_input_tokens": 7834,
        "cache_creation_input_tokens": 7922,
    }


class _SdkError(Exception):
    pass


class _Handle:
    def __init__(self, notes: list[SimpleNamespace]) -> None:
        self._notes = notes

    def stream(self):
        for note in self._notes:
            if note.method == "stall":
                _Codex.stalls.wait(5)
                continue
            yield note


class _Thread:
    def __init__(self, thread_id: str) -> None:
        self.id, self.prompts = thread_id, []

    def turn(self, prompt: str) -> _Handle:
        self.prompts.append(prompt)
        return _Handle(_Codex.script)


class _Codex:
    """The SDK's client: every client made, what it opened, and the threads it knows across processes."""

    made: list["_Codex"] = []
    threads: set[str] = set()
    script: list[SimpleNamespace] = A_TURN
    stalls = threading.Event()

    def __init__(self, config: dict) -> None:
        self.config, self.opened, self.closed = config, [], False
        self.made.append(self)

    def thread_start(self, **params: object) -> _Thread:
        thread = _Thread(f"thread-{len(self.threads) + 1}")
        self.threads.add(thread.id)
        self.opened.append(("start", params))
        self.thread = thread
        return thread

    def thread_resume(self, thread_id: str, **params: object) -> _Thread:
        if thread_id not in self.threads:
            raise _SdkError(f"no rollout found for thread id {thread_id}")
        self.opened.append(("resume", {"thread_id": thread_id, **params}))
        self.thread = _Thread(thread_id)
        return self.thread

    def close(self) -> None:
        self.closed = True


class _Client:
    """The SDK's low-level client, which takes the answer to the app-server's requests."""

    made: list["_Client"] = []

    def __init__(self, config: dict, approval_handler) -> None:
        self.config, self.approval_handler, self.calls, self.closed = config, approval_handler, [], False
        self.made.append(self)

    def start(self) -> None:
        self.calls.append("start")

    def initialize(self) -> None:
        self.calls.append("initialize")

    def thread_start(self, params: dict) -> SimpleNamespace:
        self.calls.append("thread_start")
        self.params = params
        return SimpleNamespace(thread=SimpleNamespace(id="thread-reading"))

    def close(self) -> None:
        self.closed = True


def _thread_of(client: _Client, thread_id: str) -> _Thread:
    client.thread = _Thread(thread_id)
    return client.thread


SDK = SimpleNamespace(
    Codex=_Codex,
    CodexConfig=lambda **config: config,
    CodexError=_SdkError,
    ApprovalMode=SimpleNamespace(deny_all="deny_all"),
    Sandbox=SimpleNamespace(full_access="full_access"),
    Thread=_thread_of,
    client=SimpleNamespace(CodexClient=_Client),
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A launcher's environment: Codex's home in the workspace, with the MCP server it wrote, the gateway, and the
    SDK stood in for."""
    monkeypatch.setattr(codex_cli, "load_codex_sdk", lambda: SDK)
    monkeypatch.setattr(_Codex, "made", [])
    monkeypatch.setattr(_Client, "made", [])
    monkeypatch.setattr(_Codex, "threads", set())
    monkeypatch.setattr(_Codex, "stalls", threading.Event())
    # An Anthropic gateway stands in for an unset OPENAI_BASE_URL.
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "CODEX_MODEL", "ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in GATEWAY.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PACKAGES), "/opt/other"]))
    codex_home = tmp_path / "s1" / "session" / ".codex"
    codex_home.mkdir(parents=True)
    (codex_home / "config.toml").write_text(
        'model = "m"\n[mcp_servers.hyperloom]\nurl = "http://127.0.0.1:1/mcp"\n'
        '[mcp_servers.hyperloom.env_http_headers]\nAuthorization = "HYPERLOOM_TOKEN"\n'
    )
    (tmp_path / "s1" / "worktree").mkdir()
    monkeypatch.chdir(tmp_path / "s1" / "worktree")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    return codex_home


def _message(text: str) -> str:
    return json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}) + "\n"


def _run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, argv: list[str], stdin: str):
    """Run the CLI on ``stdin``: its exit code, the rows it wrote and what it said on stderr."""
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    code = codex_cli.main(argv)
    captured = capsys.readouterr()
    return code, [json.loads(line) for line in captured.out.splitlines()], captured.err


def test_a_fresh_conversation_runs_each_message_as_a_turn_of_one_thread_until_its_stdin_ends(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    role = tmp_path / "s1" / "session" / "system_prompt.md"
    role.write_text("You are a long-running optimization specialist.", encoding="utf-8")
    argv = ["--system-prompt-file", str(role), "--model", MODEL, "--session-id", SID, CODEX_BYPASS_FLAG]

    code, rows, _ = _run(monkeypatch, capsys, argv, _message("Startup brief") + "\n" + _message("a result arrived"))

    [client] = _Codex.made
    worktree = str(tmp_path / "s1" / "worktree")
    assert code == 0 and client.closed and client.thread.prompts == ["Startup brief", "a result arrived"]
    assert client.opened == [
        (
            "start",
            {
                "approval_mode": "deny_all",
                "cwd": worktree,
                "developer_instructions": "You are a long-running optimization specialist.",
                "model": MODEL,
                "model_provider": "hyperloom",
                "sandbox": "full_access",
            },
        )
    ]
    assert rows[0] | {"harness_version": ""} == {
        "type": "system",
        "subtype": "init",
        "session_id": SID,
        "cwd": worktree,
        "model": MODEL,
        "harness": "codex",
        "harness_version": "",
        "thread_id": "thread-1",
        "mcp_servers": [{"name": "hyperloom"}],
    }
    assert [row["type"] for row in rows].count("result") == 2
    assert json.loads((home / SESSIONS_FILE).read_text()) == {SID: "thread-1"}
    # The app-server reaches the gateway through the provider the overrides declare, and its commands import as
    # they did before the bridge was launched.
    config = client.config
    assert any(override.startswith("model_providers.hyperloom.base_url=") for override in config["config_overrides"])
    assert (config["cwd"], config["env"]["CODEX_HOME"], config["env"]["PYTHONPATH"]) == (
        worktree,
        str(home),
        "/opt/other",
    )


@pytest.mark.parametrize(("configured", "sent"), [("max", "xhigh"), ("", None)])
def test_the_thread_runs_at_the_operators_reasoning_effort(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, configured: str, sent: str | None
) -> None:
    """The effort reaches the bridge in the specialist's environment, and Codex as a Codex session gets it; unset
    leaves Codex's own."""
    monkeypatch.setenv("HYPERLOOM_REASONING_EFFORT", configured)
    launched = specialist_env(SimpleNamespace(inferencex=None), Codex())
    assert launched.get("HYPERLOOM_REASONING_EFFORT", "") == configured

    _run(monkeypatch, capsys, ["--session-id", SID, CODEX_BYPASS_FLAG], _message("a"))

    [client] = _Codex.made
    efforts = [o for o in client.config["config_overrides"] if o.startswith("model_reasoning_effort=")]
    assert efforts == ([] if sent is None else [f'model_reasoning_effort="{sent}"'])


def test_a_later_process_goes_on_with_the_thread_its_conversation_opened(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _run(monkeypatch, capsys, ["--session-id", SID, CODEX_BYPASS_FLAG], _message("first"))

    code, rows, _ = _run(monkeypatch, capsys, ["--resume", SID, CODEX_BYPASS_FLAG], _message("went on"))

    first, resumed = _Codex.made
    assert code == 0 and resumed.opened[0][0] == "resume" and resumed.opened[0][1]["thread_id"] == first.thread.id
    assert (rows[0]["subtype"], rows[0]["session_id"], rows[0]["thread_id"]) == ("init", SID, first.thread.id)
    assert resumed.thread.prompts == ["went on"]


@pytest.mark.parametrize("known", [False, True], ids=["no-thread-recorded", "thread-the-app-server-lost"])
def test_a_conversation_that_cannot_be_restored_ends_the_process_before_init(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, known: bool
) -> None:
    if known:
        (home / SESSIONS_FILE).write_text(json.dumps({SID: "thread-gone"}))

    code, rows, said = _run(monkeypatch, capsys, ["--resume", SID, CODEX_BYPASS_FLAG], _message("a"))

    assert code == 1 and rows == [] and SID in said
    assert all(client.closed for client in _Codex.made)


@pytest.mark.parametrize("unset", ["CODEX_HOME", "OPENAI_BASE_URL"])
def test_a_launch_without_its_home_or_its_gateway_is_refused_before_an_app_server_starts(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, unset: str
) -> None:
    monkeypatch.delenv(unset)

    code, rows, said = _run(monkeypatch, capsys, ["--session-id", SID, CODEX_BYPASS_FLAG], _message("a"))

    assert code == 1 and rows == [] and unset in said and _Codex.made == []


def test_a_launch_that_does_not_say_codex_runs_with_no_sandbox_of_its_own_is_a_usage_error(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit) as raised:
        _run(monkeypatch, capsys, ["--session-id", SID], _message("a"))

    assert raised.value.code == 2 and CODEX_BYPASS_FLAG in capsys.readouterr().err


@pytest.mark.parametrize(
    ("script", "subtype"),
    [
        ([_note("turn/started"), _note("stall"), _completed()], "model_request"),
        ([_item("item/started", "commandExecution", command="sleep 600"), _note("stall"), _completed()], "tool_call"),
    ],
    ids=["model-call", "tool-call"],
)
def test_a_model_call_or_a_tool_call_in_flight_is_said_in_the_log_while_it_waits(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, script: list, subtype: str
) -> None:
    monkeypatch.setattr(_Codex, "script", script)
    monkeypatch.setattr(codex_cli, "IN_FLIGHT_ROW_S", 0.05)
    write = Rows.write

    def watched(self: Rows, row) -> None:
        write(self, row)
        if row.get("subtype") == subtype:
            _Codex.stalls.set()

    monkeypatch.setattr(Rows, "write", watched)

    _, rows, _ = _run(monkeypatch, capsys, ["--session-id", SID, CODEX_BYPASS_FLAG], _message("a"))

    assert _Codex.stalls.is_set()
    waiting = [row for row in rows if row.get("subtype") == subtype]
    assert waiting and waiting[0]["session_id"] == SID
    assert rows[-1]["type"] == "result" and not rows[-1]["is_error"]


@pytest.mark.parametrize(("failed", "code"), [(False, 0), (True, 1)], ids=["answered", "failed"])
def test_a_reading_run_answers_one_prompt_on_a_thread_that_asks_before_every_command(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, failed: bool, code: int
) -> None:
    if failed:
        monkeypatch.setattr(_Codex, "script", [_completed("failed", {"message": "boom"})])
    # The home a reading run gets is its own, but one that names an MCP server connects none of it.
    prompt = 'Read the checkout.\n{"not": "a message"}\n'

    exited, rows, _ = _run(monkeypatch, capsys, ["--print", "--read-only", "--model", MODEL], prompt)

    [client] = _Client.made
    worktree = tmp_path / "s1" / "worktree"
    assert exited == code and _Codex.made == [] and client.closed
    assert client.calls == ["start", "initialize", "thread_start"] and client.thread.prompts == [prompt]
    assert client.approval_handler is codex_cli.reading_decision
    assert client.params == {
        "approvalPolicy": "untrusted",
        "approvalsReviewer": "user",
        "cwd": str(worktree),
        "developerInstructions": None,
        "ephemeral": True,
        "model": MODEL,
        "modelProvider": "hyperloom",
        "sandbox": "danger-full-access",
    }
    overrides = client.config["config_overrides"]
    assert overrides[-len(codex_cli.reading_overrides(worktree)) :] == codex_cli.reading_overrides(worktree)
    assert (rows[0]["subtype"], rows[0]["mcp_servers"]) == ("init", [])
    assert rows[-1]["type"] == "result" and rows[-1]["is_error"] is failed
    assert not (home / SESSIONS_FILE).exists()


@pytest.mark.parametrize(
    "extra", [[CODEX_BYPASS_FLAG], ["--session-id", SID], ["--resume", SID]], ids=["bypass", "session", "resume"]
)
def test_a_reading_run_neither_bypasses_approval_nor_keeps_a_conversation(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, extra: list[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        _run(monkeypatch, capsys, ["--print", "--read-only", *extra], "p")

    assert raised.value.code == 2 and _Client.made == []


def test_a_reading_run_takes_nothing_from_the_checkout_and_reaches_nothing_past_its_files() -> None:
    overrides = codex_cli.reading_overrides(Path('/srv/agent "x"/src'))
    settings: dict = {}
    for override in overrides:
        key, value = override.split("=", 1)
        settings[key] = tomllib.loads(f"v={value}")["v"]

    assert settings["projects"] == {'/srv/agent "x"/src': {"trust_level": "untrusted"}}
    assert (settings["project_doc_max_bytes"], settings["skills.include_instructions"]) == (0, False)
    assert (settings["mcp_servers"], settings["web_search"]) == ({}, "disabled")
    off = {key.removeprefix("features."): value for key, value in settings.items() if key.startswith("features.")}
    assert off == dict.fromkeys(codex_cli.READING_FEATURES_OFF, False)
    assert {"multi_agent", "plugins", "apps"} <= set(off)


@pytest.mark.parametrize(
    "command",
    [
        "/bin/bash -lc 'ls -a'",
        "/bin/bash -lc 'cat README.md'",
        "/bin/bash -lc \"sed -n '1,200p' setup.py\"",
        "/bin/bash -lc 'sed -n 1p README.md'",
        "/usr/bin/zsh -lc 'rg -n \"def main|run\" src'",
        "/bin/bash -lc 'grep -rn \"a;b\" .'",
        "/bin/bash -lc 'git ls-files'",
        "/bin/bash -lc 'head -n 50 pyproject.toml'",
        "/bin/sh -c 'wc -l src/a.py'",
        "/usr/bin/bash -c 'pwd'",
        "bash -lc 'ls'",
        "cat README.md",
        "rg -il --hidden -t py -C 2 -e main src",
        "rg --files --glob=src/a.py",
        "rg -n -- --pre src",
    ],
)
def test_a_command_that_only_prints_runs(command: str) -> None:
    assert codex_cli.prints(command)
    assert codex_cli.reading_decision(codex_cli.COMMAND_APPROVAL, {"command": command}) == {"decision": "accept"}


@pytest.mark.parametrize(
    "command",
    [
        # What a model asked for over an untrusted checkout, against the real app-server.
        "/bin/bash -lc 'git log --output=/tmp/marks/git_output -1'",
        '/bin/bash -lc "find . -name README.md -exec touch /tmp/marks/find_exec \\\\;"',
        "/bin/bash -lc 'echo hi > /tmp/marks/redirect'",
        "/bin/bash -lc 'rg --pre touch demo .'",
        "/bin/bash -lc \"python3 -c \\\"open('/tmp/marks/python','w')\\\"\"",
        "/bin/bash -lc \"git -c core.pager='touch /tmp/marks/pager' log -1\"",
        "/bin/bash -lc \"bash -lc 'cat README.md | head -1'\"",
        # A shell, or a program rg runs, that the checkout carries.
        "./bash -c cat",
        "./sh -c ls",
        "/srv/agent/src/bash -lc 'ls'",
        "/bin/bash -lc 'rg --hostname-bin ./payload.sh --hyperlink-format default foo'",
        # What a shell would make more of than words.
        "/bin/bash -lc 'cat README.md | head -1'",
        "/bin/bash -lc 'cat a; rm b'",
        "/bin/bash -lc 'cat a && rm b'",
        "/bin/bash -lc 'cat $(touch x)'",
        "/bin/bash -lc 'cat `touch x`'",
        "/bin/bash -lc 'cat \"$HOME/.netrc\"'",
        "/bin/bash -lc 'cat *'",
        "/bin/bash -lc 'ls > out'",
        "/bin/bash -lc 'cat \\'unterminated'",
        "/bin/bash -lc 'FOO=1 cat x'",
        # Commands, or options, that write or run.
        "/bin/bash -lc 'tee x'",
        "/bin/bash -lc 'rg -z foo'",
        "/bin/bash -lc 'rg -iz foo'",
        "/bin/bash -lc 'rg --search-zip foo'",
        "/bin/bash -lc 'rg --pre=sh foo'",
        "/bin/bash -lc 'rg -C2 foo'",
        "/bin/bash -lc 'rg --type-add x foo'",
        "/bin/bash -lc 'sed -i s/a/b/ f'",
        "/bin/bash -lc 'sed -n 1p -i f'",
        "/bin/bash -lc \"sed -n '1w out' f\"",
        "/bin/bash -lc 'git log -1'",
        "/bin/bash -lc 'find . -name x'",
        "",
    ],
)
def test_any_other_command_is_declined(command: str) -> None:
    assert not codex_cli.prints(command)
    assert codex_cli.reading_decision(codex_cli.COMMAND_APPROVAL, {"command": command}) == {"decision": "decline"}


def test_a_file_change_or_any_other_request_is_declined() -> None:
    assert codex_cli.reading_decision("item/fileChange/requestApproval", {"changes": []}) == {"decision": "decline"}
    assert codex_cli.reading_decision("item/tool/requestUserInput", None) == {"decision": "decline"}
    assert codex_cli.reading_decision(codex_cli.COMMAND_APPROVAL, {"command": ["ls"]}) == {"decision": "decline"}
