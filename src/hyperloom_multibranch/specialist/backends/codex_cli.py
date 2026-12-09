# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Codex as an agent CLI of a specialist's session: the stream-json protocol a Claude CLI speaks, over one Codex
thread.

A session drives its CLI through a pipe (:mod:`~hyperloom_multibranch.specialist.agent_session`): the launch prompt and
every later message are written to the CLI's stdin as stream-json user messages, and its stdout is the log the
session reads turn ends, tool calls and token counts from. ``codex exec`` reads one prompt and ends; Codex holds a
thread across turns only behind its app-server, which the Codex SDK drives. This module is the process in between,
started as ``python -m hyperloom_multibranch.specialist.backends.codex_cli`` on
:func:`~hyperloom_multibranch.specialist.backends.dsh.bridge_env`: it holds one app-server through the SDK, runs each
message it reads as one turn of one thread, and writes what the app-server reports as the rows a Claude CLI writes:

- ``system``/``init`` once the app-server is up and the thread is open (a resumed one: once it was restored);
- ``assistant`` for every model call, with its model and its token counts, and for every reply, reasoning summary and
  tool call the turn makes; ``user`` for every tool result;
- ``system``/``api_retry`` for every model call the app-server retries;
- ``system``/``compact_boundary`` for every compaction of a long thread;
- ``result`` when the turn ends: its last reply, or the failure the app-server ended it with (``is_error``, with the
  gateway's status as ``api_error_status`` when it gave one), the model calls it made and their summed token counts.

``--session-id`` names the conversation a fresh launch opens and ``--resume`` the one a launch goes on with: the
thread each conversation opened is recorded in ``CODEX_HOME`` (:data:`SESSIONS_FILE`), where the app-server keeps the
thread's rollout too, so a later process restores it; a conversation that cannot be restored ends the process before
``init``, as a Claude CLI ends that cannot resume. The role (``--system-prompt-file``) is the thread's developer
instructions. The MCP servers are the ``config.toml`` of ``CODEX_HOME``, which the launcher writes. The thread runs
unattended, with no approval asked and no sandbox of Codex's own: a launch must say so with
:data:`~hyperloom.orchestrator.specialists.launch_env.CODEX_BYPASS_FLAG`, as a launch of ``codex exec`` did.

``--print`` runs one turn on the prompt stdin holds as plain text and exits, non-zero when the turn failed.
``--read-only`` runs it over a checkout that is not trusted, on a thread no conversation goes on with: the app-server
asks before every command and every file change, and the bridge lets a command run only when it prints
(:func:`prints`) and declines everything else. The checkout's ``AGENTS.md``, skills and project configuration are not
read, no MCP server is connected, and web search, sub-agents, apps, plugins, the browser and image generation are off
(:func:`reading_overrides`).

The app-server reports a model call's token counts once the call ends. While a turn runs the bridge writes a
``system``/``tool_call`` row every :data:`~hyperloom_multibranch.specialist.backends.dsh_cli.IN_FLIGHT_ROW_S` while a
tool call runs, and a ``system``/``model_request`` row while none does and the turn has said nothing since: Codex fails
a model call whose stream stays idle for minutes, so a call still in flight is one that receives. Past
:data:`~hyperloom_multibranch.specialist.backends.dsh_cli.IN_FLIGHT_MAX_S` a call is vouched for no longer.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from hyperloom.common.codex_session import (
    CODEX_BASE_OVERRIDES,
    CODEX_PROVIDER_NAME,
    CodexSessionUnavailableError,
    codex_sdk_version,
    load_codex_sdk,
    reasoning_effort_overrides,
    resolve_codex_provider_config,
)
from hyperloom.orchestrator.specialists.launch_env import CODEX_BYPASS_FLAG
from hyperloom_common.fs_utils import read_text_nofollow, write_text_nofollow
from hyperloom_common.llm.llm_config import AGENT_BACKEND_CODEX, resolve_forge_llm_model
from hyperloom_multibranch.specialist.backends.codex import HOME_ENV, MODULE
from hyperloom_multibranch.specialist.backends.dsh import IMPORT_PATH_ENV, other_imports
from hyperloom_multibranch.specialist.backends.dsh_cli import (
    CONTEXT_EXCEEDED_STOP,
    IN_FLIGHT_MAX_S,
    IN_FLIGHT_ROW_S,
    MODEL_REQUEST,
    TOOL_CALL,
    Inbox,
    Rows,
    prompt_of,
)

#: The token counts of a row, by the names an Anthropic ``usage`` block gives them.
USAGE_NAMES = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
#: The type of the rows that are no message of the conversation, and of a content block that is text.
SYSTEM, TEXT = "system", "text"
#: The role of a tool result's row, and who reviews what the app-server asks to run.
USER = "user"
ENCODING = "utf-8"
STORE_TRUE = "store_true"
#: The table that opens an MCP server's settings in the home's ``config.toml``, as the launcher writes and checks it.
_MCP_SERVER_TABLE = re.compile(r"^\[mcp_servers\.([A-Za-z][A-Za-z0-9_-]*)[.\]]", re.MULTILINE)
#: The file in the home that maps each conversation a launch opened to the thread holding it.
SESSIONS_FILE = "hyperloom_sessions.json"
#: How this app introduces itself to the app-server.
CLIENT_NAME, CLIENT_TITLE = "hyperloom", "Hyperloom"
#: The type and role of the rows of the model's messages.
ASSISTANT = "assistant"
#: The error code of a turn past its model's window.
CONTEXT_EXCEEDED_CODE = "contextWindowExceeded"
COMPLETED = "completed"
#: The kinds of thread items that are tool calls, and the names a Claude CLI gives those it has.
TOOL_NAMES = {
    "commandExecution": "Bash",
    "fileChange": "Edit",
    "webSearch": "WebSearch",
    "imageView": "Read",
    "mcpToolCall": "",
    "dynamicToolCall": "",
    "collabAgentToolCall": "",
}
#: The request the app-server makes before it runs a command.
COMMAND_APPROVAL = "item/commandExecution/requestApproval"
#: The features a reading run turns off: each reaches past the checkout's files.
READING_FEATURES_OFF = (
    "apps",
    "browser_use",
    "computer_use",
    "image_generation",
    "in_app_browser",
    "multi_agent",
    "plugins",
)
#: The shells Codex wraps a command in, by the exact program it names, and how it hands them the command.
SHELLS = frozenset(
    {"bash", "sh", "zsh", "/bin/bash", "/usr/bin/bash", "/bin/sh", "/usr/bin/sh", "/bin/zsh", "/usr/bin/zsh"}
)
SHELL_SWITCHES = frozenset({"-c", "-lc"})
#: What a shell does more with than pass on as a word, outside quotes and inside double quotes: redirections, chains,
#: substitutions, expansions, escapes and comments; and, outside quotes only, globs, which a file named like an option
#: would turn into one.
UNQUOTED_SPECIAL = frozenset("$`\\!;&|<>(){}#*?[\n\r")
DOUBLE_QUOTED_SPECIAL = frozenset("$`\\!")
#: The commands a reading run may run whatever their arguments; ``sed``, ``rg`` and ``git`` only as :func:`prints` says.
PRINTING = frozenset({"cat", "grep", "head", "ls", "pwd", "tail", "wc"})
#: The options ``rg`` may take in a reading run, each one that only selects, matches or formats what it prints.
RG_SHORT_OPTIONS = frozenset("ABCFHLNSTceghilmnostuvwx")
RG_LONG_OPTIONS = frozenset(
    {
        "--after-context",
        "--before-context",
        "--case-sensitive",
        "--context",
        "--count",
        "--files",
        "--files-with-matches",
        "--files-without-match",
        "--fixed-strings",
        "--follow",
        "--glob",
        "--hidden",
        "--ignore-case",
        "--invert-match",
        "--line-number",
        "--line-regexp",
        "--max-count",
        "--max-depth",
        "--no-filename",
        "--no-heading",
        "--no-ignore",
        "--only-matching",
        "--regexp",
        "--smart-case",
        "--type",
        "--type-not",
        "--with-filename",
        "--word-regexp",
    }
)
_SED_PRINT = re.compile(r"\d+(,\d+)?p")


def text_of(blocks: object) -> str:
    """The text of a list of content blocks."""
    return "".join(
        str(block.get("text") or "")
        for block in (blocks if isinstance(blocks, list) else [])
        if isinstance(block, dict) and block.get("type") == TEXT
    )


def messages(stream: TextIO) -> Iterator[str]:
    """The prompt of each message ``stream`` brings, a line each."""
    for line in stream:
        if line.strip():
            yield prompt_of(line)


def whole(stream: TextIO) -> Iterator[str]:
    """All ``stream`` brings, as one prompt."""
    yield stream.read()


def runtime_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` for the app-server and the commands its tools run, which import as they did before the bridge's launch
    put this app first: the SDK lays it over this process's environment, so the variable is set anew."""
    return {**env, IMPORT_PATH_ENV: os.pathsep.join(other_imports(env))}


class Refused(RuntimeError):
    """The app-server cannot serve the conversation the command line asks for."""


@dataclass(frozen=True)
class Options:
    """One launch: the model, the role, the conversation it opens or goes on with, and whether it answers one prompt
    and whether it only reads."""

    model: str
    role: str = ""
    session_id: str = ""
    resume: bool = False
    one_shot: bool = False
    reading: bool = False


@dataclass
class Turn:
    """What one turn's notifications add up to: its rows, the model calls it made, their token counts, its last reply,
    how it ended, and what is in flight: the tool calls by item, and the model call while none runs."""

    rows: Rows
    session_id: str
    model: str
    clock: Callable[[], float] = time.monotonic
    calls: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    reply: str = ""
    status: str = ""
    error: Mapping[str, object] = field(default_factory=dict)
    _counted: int = -1
    _tools: dict[str, float] = field(default_factory=dict)
    _heard: float = 0.0
    _open: bool = True
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._heard = self.clock()

    def note(self, method: str, payload: Mapping[str, Any]) -> None:
        """Write the rows of one notification of the turn, its payload as the app-server words it."""
        item = payload.get("item")
        item = item if isinstance(item, dict) else {}
        kind = str(item.get("type") or "")
        self._flight(method, item, kind)
        row: dict[str, object] | None = None
        if method == "item/started" and kind in TOOL_NAMES:
            row = _tool_use(item, kind)
        elif method == "item/completed":
            row = self._completed(item, kind)
        elif method == "thread/tokenUsage/updated":
            row = self._call(payload)
        elif method == "error" and payload.get("willRetry") is True:
            row = _retry(payload)
        elif method == "model/rerouted":
            self.model = str(payload.get("toModel") or self.model)
        elif method == "turn/completed":
            turn = payload.get("turn")
            turn = turn if isinstance(turn, dict) else {}
            self.status = str(turn.get("status") or "")
            error = turn.get("error")
            self.error = error if isinstance(error, dict) else {}
        if row is not None:
            self.rows.write({**row, "session_id": self.session_id})

    def in_flight(self) -> dict[str, float]:
        """How long the oldest tool call still running has run (:data:`TOOL_CALL`), or, while none does, how long the
        open turn has said nothing (:data:`MODEL_REQUEST`); neither once it ended."""
        with self._lock:
            now = self.clock()
            if self._tools:
                return {TOOL_CALL: now - min(self._tools.values())}
            return {MODEL_REQUEST: now - self._heard} if self._open else {}

    def ended(self) -> None:
        with self._lock:
            self._open = False
            self._tools.clear()

    def result_row(self, seconds: float) -> dict[str, object]:
        """The row the turn ends with, ``seconds`` after it started."""
        failed = self.status != COMPLETED
        info = self.error.get("codexErrorInfo")
        failure = str(self.error.get("message") or "") or f"the turn ended {self.status or 'unfinished'}"
        kind = _error_kind(info)
        failure = f"{kind}: {failure}" if kind else failure
        row: dict[str, object] = {
            "type": "result",
            "subtype": "error_during_execution" if failed else "success",
            "is_error": failed,
            "duration_ms": int(seconds * 1000),
            "num_turns": self.calls,
            "result": failure if failed else self.reply,
            "session_id": self.session_id,
            "usage": {name: self.usage.get(name, 0) for name in USAGE_NAMES},
        }
        if info == CONTEXT_EXCEEDED_CODE:
            row["stop_reason"] = CONTEXT_EXCEEDED_STOP
        status = _http_status(info)
        if failed and status is not None:
            row["api_error_status"] = status
        return row

    def _flight(self, method: str, item: Mapping[str, object], kind: str) -> None:
        with self._lock:
            self._heard = self.clock()
            if kind in TOOL_NAMES and method == "item/started":
                self._tools[str(item.get("id") or "")] = self._heard
            elif kind in TOOL_NAMES and method == "item/completed":
                self._tools.pop(str(item.get("id") or ""), None)
            elif method == "turn/completed":
                self._open = False
                self._tools.clear()

    def _completed(self, item: Mapping[str, object], kind: str) -> dict[str, object] | None:
        if kind in TOOL_NAMES:
            return _tool_result(item, kind)
        if kind == "agentMessage":
            self.reply = str(item.get("text") or "")
            return self._assistant([{"type": TEXT, "text": self.reply}], str(item.get("id") or ""))
        if kind == "reasoning":
            parts = [*_strings(item.get("summary")), *_strings(item.get("content"))]
            thinking = "\n\n".join(part for part in parts if part)
            return self._assistant([{"type": "thinking", "thinking": thinking}], str(item.get("id") or ""))
        if kind == "contextCompaction":
            return {"type": SYSTEM, "subtype": "compact_boundary", "compact_metadata": {"trigger": "auto"}}
        return None

    def _call(self, payload: Mapping[str, Any]) -> dict[str, object] | None:
        """The row of one model call the app-server counted, with what it used: the thread's running total says
        whether this count is a new call's."""
        counts = payload.get("tokenUsage")
        counts = counts if isinstance(counts, dict) else {}
        last, total = counts.get("last"), counts.get("total")
        if not isinstance(last, dict) or not isinstance(total, dict):
            return None
        running = _count(total, "totalTokens")
        if running == self._counted:
            return None
        self._counted = running
        self.calls += 1
        usage = _usage(last)
        for name, count in usage.items():
            self.usage[name] = self.usage.get(name, 0) + count
        return self._assistant([], f"{payload.get('turnId') or ''}-call-{self.calls}", usage)

    def _assistant(
        self, content: list[dict[str, object]], message_id: str, usage: Mapping[str, int] | None = None
    ) -> dict[str, object]:
        message: dict[str, object] = {
            "id": message_id,
            "type": "message",
            "role": ASSISTANT,
            "model": self.model,
            "content": content,
        }
        if usage is not None:
            message["usage"] = dict(usage)
        return {"type": ASSISTANT, "message": message}


def _count(counts: Mapping[str, object], name: str) -> int:
    value = counts.get(name)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _usage(last: Mapping[str, object]) -> dict[str, int]:
    """One model call's counts by the names an Anthropic ``usage`` block gives them: the input Codex counts holds the
    part read from the prompt cache and the part written to it."""
    cached, written = _count(last, "cachedInputTokens"), _count(last, "cacheWriteInputTokens")
    return {
        "input_tokens": max(0, _count(last, "inputTokens") - cached - written),
        "output_tokens": _count(last, "outputTokens"),
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": written,
    }


def _strings(value: object) -> list[str]:
    return [str(part) for part in value] if isinstance(value, list) else []


def _tool_use(item: Mapping[str, object], kind: str) -> dict[str, object]:
    """The row of a tool call, named and given its input as a Claude CLI's would be where it has the tool."""
    if kind == "commandExecution":
        name, tool_input = TOOL_NAMES[kind], {"command": item.get("command"), "cwd": item.get("cwd")}
    elif kind == "fileChange":
        changes = item.get("changes")
        paths = (
            [change.get("path") for change in changes if isinstance(change, dict)] if isinstance(changes, list) else []
        )
        name, tool_input = TOOL_NAMES[kind], {"paths": paths}
    elif kind == "mcpToolCall":
        name, tool_input = f"mcp__{item.get('server')}__{item.get('tool')}", _arguments(item.get("arguments"))
    elif kind == "webSearch":
        name, tool_input = TOOL_NAMES[kind], {"query": item.get("query")}
    elif kind == "imageView":
        name, tool_input = TOOL_NAMES[kind], {"file_path": item.get("path")}
    else:
        name, tool_input = str(item.get("tool") or kind), _arguments(item.get("arguments"))
    block = {"type": "tool_use", "id": str(item.get("id") or ""), "name": name, "input": tool_input}
    message = {"id": str(item.get("id") or ""), "type": "message", "role": ASSISTANT, "content": [block]}
    return {"type": ASSISTANT, "message": message}


def _arguments(raw: object) -> object:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
    return {"arguments": raw}


def _tool_result(item: Mapping[str, object], kind: str) -> dict[str, object]:
    status = str(item.get("status") or "")
    failed = status != COMPLETED
    if kind == "commandExecution":
        content = str(item.get("aggregatedOutput") or "")
        exit_code = item.get("exitCode")
        failed = failed or (isinstance(exit_code, int) and exit_code != 0)
    elif kind == "mcpToolCall":
        result, error = item.get("result"), item.get("error")
        if isinstance(error, dict) and error:
            content, failed = str(error.get("message") or ""), True
        else:
            blocks = result.get("content") if isinstance(result, dict) else None
            content = text_of(blocks) if isinstance(blocks, list) else json.dumps(result, ensure_ascii=False)
    else:
        content = status
    block = {"type": "tool_result", "tool_use_id": str(item.get("id") or ""), "content": content, "is_error": failed}
    return {"type": USER, "message": {"role": USER, "content": [block]}}


def _error_kind(info: object) -> str:
    """The kind of failure a ``codexErrorInfo`` names: the code itself, or the one key of a code with details."""
    if isinstance(info, str):
        return info
    return next(iter(info), "") if isinstance(info, dict) and len(info) == 1 else ""


def _http_status(info: object) -> int | None:
    """The gateway's status a failure's ``codexErrorInfo`` forwards, when it does."""
    for detail in info.values() if isinstance(info, dict) else ():
        status = detail.get("httpStatusCode") if isinstance(detail, dict) else None
        if isinstance(status, int) and not isinstance(status, bool):
            return status
    return None


def _retry(payload: Mapping[str, Any]) -> dict[str, object]:
    error = payload.get("error")
    error = error if isinstance(error, dict) else {}
    return {
        "type": SYSTEM,
        "subtype": "api_retry",
        "error_status": _http_status(error.get("codexErrorInfo")),
        "error": str(error.get("message") or ""),
    }


def _plain(payload: object) -> Mapping[str, Any]:
    """A notification's payload as the app-server words it."""
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json", by_alias=True)
    return payload if isinstance(payload, dict) else {}


def _home() -> Path:
    value = os.environ.get(HOME_ENV, "").strip()
    if not os.path.isabs(value):
        raise Refused(f"{HOME_ENV} must name Codex's home, an absolute path the launcher sets")
    return Path(value)


def _sessions(home: Path) -> dict[str, str]:
    """The thread of each conversation a launch in ``home`` opened."""
    with contextlib.suppress(OSError, json.JSONDecodeError):
        recorded = json.loads(read_text_nofollow(home / SESSIONS_FILE))
        if isinstance(recorded, dict):
            return {str(session): str(thread) for session, thread in recorded.items()}
    return {}


def _mcp_servers(home: Path) -> list[dict[str, str]]:
    try:
        config = (home / "config.toml").read_text(encoding=ENCODING)
    except OSError:
        return []
    return [{"name": name} for name in dict.fromkeys(_MCP_SERVER_TABLE.findall(config))]


def reading_overrides(cwd: Path) -> tuple[str, ...]:
    """The configuration a reading run in ``cwd`` adds: the project untrusted, so its configuration, hooks and exec
    policies stay off, and the instructions, skills, MCP servers and tools a checkout or the home could bring off."""
    untrusted = f'projects={{{json.dumps(str(cwd))}={{trust_level="untrusted"}}}}'
    features = tuple(f"features.{name}=false" for name in READING_FEATURES_OFF)
    return (
        untrusted,
        "project_doc_max_bytes=0",
        "skills.include_instructions=false",
        "mcp_servers={}",
        'web_search="disabled"',
        *features,
    )


def reading_decision(method: str, params: Mapping[str, object] | None) -> dict[str, object]:
    """What a reading run answers the app-server's request ``method``: a command that only prints runs, and nothing
    else does."""
    command = params.get("command") if params else None
    if method == COMMAND_APPROVAL and isinstance(command, str) and prints(command):
        return {"decision": "accept"}
    return {"decision": "decline"}


def prints(command: str) -> bool:
    """Whether ``command``, as Codex asks to run it (one wrapped in a shell, or a bare one), only prints: one command,
    with nothing a shell would expand, redirect or chain, of :data:`PRINTING`, ``sed -n`` of a line range, ``rg``
    with only the options :data:`RG_SHORT_OPTIONS` and :data:`RG_LONG_OPTIONS` name, or ``git ls-files``."""
    words = _words(command)
    if words is not None and len(words) == 3 and words[0] in SHELLS and words[1] in SHELL_SWITCHES:
        command = words[2]
    words = _words(command) if _plain_words(command) else None
    if not words:
        return False
    program, arguments = words[0], words[1:]
    if program == "git":
        return arguments[:1] == ["ls-files"]
    if program == "sed":
        files = arguments[2:]
        printed = len(arguments) > 2 and arguments[0] == "-n" and _SED_PRINT.fullmatch(arguments[1]) is not None
        return printed and not any(name.startswith("-") for name in files)
    if program == "rg":
        return _rg_reads(arguments)
    return program in PRINTING


def _words(command: str) -> list[str] | None:
    try:
        return shlex.split(command)
    except ValueError:
        return None


def _plain_words(command: str) -> bool:
    """Whether a shell reads ``command`` as words and nothing more, as :func:`shlex.split` splits them."""
    quote = ""
    for character in command:
        if quote == "'":
            quote = "" if character == "'" else quote
        elif quote == '"':
            if character in DOUBLE_QUOTED_SPECIAL:
                return False
            quote = "" if character == '"' else quote
        elif character in "'\"":
            quote = character
        elif character in UNQUOTED_SPECIAL:
            return False
    return not quote


def _rg_reads(arguments: Sequence[str]) -> bool:
    """Whether every option of ``rg arguments`` is one a reading run may take; past ``--`` every word is a pattern
    or a path."""
    for argument in arguments:
        if argument == "--":
            return True
        if argument.startswith("--"):
            if argument.partition("=")[0] not in RG_LONG_OPTIONS:
                return False
        elif argument.startswith("-") and not set(argument[1:]) <= RG_SHORT_OPTIONS:
            return False
    return True


class Bridge:
    """One app-server and the thread held on it, as a CLI's turns."""

    def __init__(self, options: Options, rows: Rows, clock: Callable[[], float] = time.monotonic) -> None:
        self._options, self._rows, self._clock = options, rows, clock
        self._session_id = options.session_id or str(uuid.uuid4())
        self._sdk: Any = None
        self._client: Any = None
        self._thread: Any = None
        self._turn: Turn | None = None
        self._closed = threading.Event()

    def start(self, cwd: Path) -> None:
        """Start the app-server and open the thread, a resumed one restored; write ``init``.

        Raises:
            Refused: The app-server did not start, or it cannot restore the conversation to resume.
        """
        options, home = self._options, _home()
        thread_id = _sessions(home).get(self._session_id, "") if options.resume else ""
        if options.resume and not thread_id:
            raise Refused(f"no thread in {home} holds conversation {self._session_id}")
        try:
            sdk = self._sdk = load_codex_sdk()
            provider = resolve_codex_provider_config(env=dict(os.environ))
        except CodexSessionUnavailableError as error:
            raise Refused(str(error)) from error
        reading = reading_overrides(cwd) if options.reading else ()
        overrides = (*CODEX_BASE_OVERRIDES, *provider.overrides, *reasoning_effort_overrides(os.environ), *reading)
        config = sdk.CodexConfig(
            config_overrides=overrides,
            cwd=str(cwd),
            env=runtime_env({**os.environ, **dict(provider.env_additions)}),
            client_name=CLIENT_NAME,
            client_title=CLIENT_TITLE,
        )
        params = {
            "approval_mode": sdk.ApprovalMode.deny_all,
            "cwd": str(cwd),
            "developer_instructions": options.role or None,
            "model": options.model,
            "model_provider": CODEX_PROVIDER_NAME,
            "sandbox": sdk.Sandbox.full_access,
        }
        try:
            if options.reading:
                self._thread = self._reading_thread(sdk, config, cwd)
            elif options.resume:
                self._client = sdk.Codex(config)
                self._thread = self._client.thread_resume(thread_id, **params)
            else:
                self._client = sdk.Codex(config)
                self._thread = self._client.thread_start(**params)
                recorded = {**_sessions(home), self._session_id: self._thread.id}
                write_text_nofollow(home, (SESSIONS_FILE,), json.dumps(recorded), mode=0o600)
        except (sdk.CodexError, OSError, RuntimeError) as error:
            self.close()
            what = (
                f"cannot resume conversation {self._session_id}" if options.resume else "the app-server did not start"
            )
            raise Refused(f"{what}: {error}") from error
        threading.Thread(target=self._say_calls_in_flight, name="codex-calls-in-flight", daemon=True).start()
        self._rows.write(
            {
                "type": SYSTEM,
                "subtype": "init",
                "session_id": self._session_id,
                "cwd": str(cwd),
                "model": options.model,
                "harness": "codex",
                "harness_version": codex_sdk_version(),
                "thread_id": self._thread.id,
                "mcp_servers": [] if options.reading else _mcp_servers(home),
            }
        )

    def _reading_thread(self, sdk: Any, config: Any, cwd: Path) -> Any:
        """Open the thread of a reading run: one the app-server asks about before every command and file change,
        answered by :func:`reading_decision`, and keeps for no later turn."""
        client = self._client = sdk.client.CodexClient(config=config, approval_handler=reading_decision)
        client.start()
        client.initialize()
        started = client.thread_start(
            {
                "approvalPolicy": "untrusted",
                "approvalsReviewer": USER,
                "cwd": str(cwd),
                "developerInstructions": self._options.role or None,
                "ephemeral": True,
                "model": self._options.model,
                "modelProvider": CODEX_PROVIDER_NAME,
                "sandbox": "danger-full-access",
            }
        )
        return sdk.Thread(client, started.thread.id)

    def turn(self, prompt: str) -> bool:
        """Run ``prompt`` as the thread's next turn and write its rows; whether it ended without an error.

        Raises:
            Refused: The app-server failed or is gone; the conversation is no longer held here.
        """
        turn = self._turn = Turn(self._rows, self._session_id, self._options.model, self._clock)
        started = self._clock()
        try:
            for notification in self._thread.turn(prompt).stream():
                turn.note(notification.method, _plain(notification.payload))
        except (self._sdk.CodexError, OSError) as error:
            raise Refused(f"the app-server failed in a turn: {error}") from error
        finally:
            turn.ended()
        row = turn.result_row(self._clock() - started)
        self._rows.write(row)
        return not row["is_error"]

    def close(self) -> None:
        self._closed.set()
        client, self._client = self._client, None
        if client is not None:
            with contextlib.suppress(OSError):
                client.close()

    def _say_calls_in_flight(self) -> None:
        """Write a row for a model call or a tool call that has been in flight since the log's last row, every
        :data:`IN_FLIGHT_ROW_S`, for as long as it is vouched for."""
        while not self._closed.wait(IN_FLIGHT_ROW_S / 4):
            turn = self._turn
            if turn is None or self._clock() - self._rows.written_at < IN_FLIGHT_ROW_S:
                continue
            vouched = [(what, waited) for what, waited in turn.in_flight().items() if waited <= IN_FLIGHT_MAX_S]
            if vouched:
                what, waited = vouched[0]
                row = {"type": SYSTEM, "subtype": what, "session_id": self._session_id, "waited_s": int(waited)}
                self._rows.write(row)


def parse(argv: Sequence[str] | None) -> Options:
    parser = argparse.ArgumentParser(prog=f"python -m {MODULE}", description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--model", default="", help="the Codex model; CODEX_MODEL's, or the default, when not given")
    parser.add_argument("--system-prompt-file", type=Path, help="the role, sent as the developer instructions")
    conversation = parser.add_mutually_exclusive_group()
    conversation.add_argument("--session-id", default="", help="the id a fresh conversation is opened under")
    conversation.add_argument("--resume", default="", help="the id of the conversation to go on with")
    parser.add_argument(CODEX_BYPASS_FLAG, dest="bypass", action=STORE_TRUE, help="run with no approval or sandbox")
    parser.add_argument("--print", dest="one_shot", action=STORE_TRUE, help="run stdin as one prompt and exit")
    parser.add_argument("--read-only", dest="reading", action=STORE_TRUE, help="run only commands that print")
    args = parser.parse_args(argv)
    if args.reading and (args.bypass or args.session_id or args.resume):
        parser.error(
            f"a reading run asks before every command and keeps no conversation: no {CODEX_BYPASS_FLAG}, "
            "--session-id or --resume"
        )
    if not args.reading and not args.bypass:
        parser.error(f"a specialist's thread runs with no approval or sandbox of Codex's own; pass {CODEX_BYPASS_FLAG}")
    role = args.system_prompt_file.read_text(encoding=ENCODING) if args.system_prompt_file else ""
    return Options(
        model=resolve_forge_llm_model(AGENT_BACKEND_CODEX, explicit=args.model),
        role=role,
        session_id=args.resume or args.session_id,
        resume=bool(args.resume),
        one_shot=args.one_shot,
        reading=args.reading,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the messages stdin brings as turns of one thread until it ends, or, for ``--print``, the one prompt it
    holds; the exit code."""
    options = parse(argv)
    inbox = Inbox(sys.stdin, whole if options.one_shot else messages)
    bridge = Bridge(options, Rows(sys.stdout))
    try:
        bridge.start(Path.cwd())
        for prompt in inbox:
            succeeded = bridge.turn(prompt)
            if options.one_shot:
                return 0 if succeeded else 1
        return 0
    except Refused as refused:
        print(f"codex: {refused}", file=sys.stderr, flush=True)
        return 1
    finally:
        bridge.close()


__all__ = [
    "CLIENT_NAME",
    "COMMAND_APPROVAL",
    "HOME_ENV",
    "MODULE",
    "PRINTING",
    "READING_FEATURES_OFF",
    "SESSIONS_FILE",
    "TOOL_NAMES",
    "Bridge",
    "Options",
    "Refused",
    "Turn",
    "main",
    "parse",
    "prints",
    "reading_decision",
    "reading_overrides",
]


if __name__ == "__main__":
    sys.exit(main())
