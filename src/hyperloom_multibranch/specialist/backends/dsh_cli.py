# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Adapt one persistent DeepSeek Harness SDK conversation to the specialist stream-json protocol.

The bridge emits Claude-compatible init, message, usage, retry, compaction, liveness and result rows. It supports
durable resume and a one-shot read-only mode for onboarding. One result row ends each prompt; what the model does
when the runtime wakes it between two prompts is logged as it happens and counted by the next prompt's row.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TextIO

from hyperloom.orchestrator.specialists.agent_cli_config import SpecialistAgentUnavailableError
from hyperloom.orchestrator.specialists.dsh_launch import DshSessionHome, dsh_sdk_version, prepare_session_home
from hyperloom_common.fs_utils import write_text_nofollow
from hyperloom_common.llm.deepseek_session import (
    COMPACTION_PATCH,
    GATEWAY_BASE_URL_ENV,
    DeepSeekSessionError,
    HarnessLaunch,
    child_environment,
    compaction_usage,
    gateway_route_patch,
    load_harness_sdk,
    max_tokens_from_env,
    normalize_run_result,
    sdk_failures,
    start_harness,
    step_usage,
)
from hyperloom_common.llm.llm_config import AGENT_BACKEND_DEEPSEEK, resolve_forge_llm_model
from hyperloom_common.llm.reasoning_effort import DEFAULT_REASONING_EFFORT, harness_reasoning_effort
from hyperloom_multibranch.specialist.backends.dsh import (
    CACHE_TTL_ENV,
    HOME_ENV,
    IMPORT_PATH_ENV,
    MODULE,
    other_imports,
)

SESSION_PROFILE, READING_PROFILE = "sdk", "sdk-minimal"
UNATTENDED_OFF = ("tool-ask-user", "tool-plugin-manager", "tool-schedule")
# Results outside the harness reach the CLI only between turns.
WAITING_NOTE = """\
Your harness has a tool named wait_agent. It waits for a subagent you started and for nothing else: results, \
judgements, briefs and every other message of your session reach you only after your turn has ended. Never call \
wait_agent to wait for a test or for a message of your session; end your turn instead, and what arrives wakes you."""
_ENCODING = "utf-8"
_PATCH_DIR = Path(__file__).parent
READING_PATCH = (_PATCH_DIR / "dsh_reading_patch.yml").read_text(encoding=_ENCODING)
SESSION_COMPACTION_PATCH = (_PATCH_DIR / "dsh_session_compaction_patch.yml").read_text(encoding=_ENCODING)
READING_PATCH_NAME = "reading_patch.yml"
SYSTEM_PROMPT_ENV = "DSH_SYSTEM_PROMPT"
FULL_ACCESS, READ_ONLY = "danger-full-access", "read-only"
REQUEST_TIMEOUT_S = 300.0
IN_FLIGHT_ROW_S = 60.0
IN_FLIGHT_MAX_S = 3600.0
MODEL_REQUEST, TOOL_CALL = "model_request", "tool_call"
CONTEXT_EXCEEDED_CODE = "CONTEXT_WINDOW_EXCEEDED"
CONTEXT_EXCEEDED_STOP = "model_context_window_exceeded"
MAX_TOKENS_FINISH, MAX_TOKENS_STOP = "max-tokens", "max_tokens"
HOUR_TTL, HOUR_RETENTION = "1h", "long"
_ASSISTANT_MESSAGE, _ASSISTANT_ATTEMPT = "assistant/message", "assistant/attempt"
_COMPACTION_SUMMARY = "compaction/summary"
_CALL_OPENS = frozenset({"step/start", "llm/retry-started", "compaction/start"})
_CALL_CLOSES = frozenset({_ASSISTANT_MESSAGE, _ASSISTANT_ATTEMPT, "step/end", "turn/end", "compaction/end"})
_TOOL_STARTS, _TOOL_RESULT, _TURN_END = "tool/call", "tool/result", "turn/end"
_SYSTEM, _TEXT = "system", "text"
_clock = time.monotonic


class Refused(RuntimeError):
    """The runtime cannot serve the conversation the command line asks for."""


@dataclass(frozen=True)
class Options:
    """One launch: the model, the role, the conversation it opens or goes on with, and how it runs."""

    model: str
    role: str = ""
    session_id: str = ""
    resume: bool = False
    mcp_config: str | None = None
    one_shot: bool = False
    reading: bool = False


class Rows:
    """The launch's stdout: one JSON row a line, each flushed as it is written, from any thread."""

    def __init__(self, out: TextIO) -> None:
        self._out, self._lock = out, threading.Lock()
        self.written_at = _clock()

    def write(self, row: Mapping[str, object]) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            self._out.write(line)
            self._out.flush()
            self.written_at = _clock()


@dataclass
class Turn:
    """Write what the conversation and its sub-agents do as stream-json rows, and count what a result row reports.

    A result row ends a prompt's answer, and a session counts one for each message it sent. The runtime also wakes
    the root on its own, when a background job of an earlier turn ends. What the root does then gets no result row:
    its rows are written as they come, and its calls are counted by the next prompt's result row.
    """

    rows: Rows
    session_id: str
    hour_cache: bool = False
    calls: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    failure: Mapping[str, object] = field(default_factory=dict)
    _in_flight: dict[str, float] = field(default_factory=dict)
    _tools: dict[tuple[str, str], float] = field(default_factory=dict)
    _events: list[dict[str, object]] = field(default_factory=list)
    _children: set[str] = field(default_factory=set)
    _final_response: str = ""
    _finish_reason: str = ""
    _notification_index: int = 0
    _last_child_finish: int = -1
    _done: threading.Event = field(default_factory=threading.Event)
    _error: BaseException | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def note(self, notification: Any) -> None:
        """Write the rows of one notification of the conversation or a sub-agent of it."""
        payload = notification.payload
        self._progress(notification.method, payload)
        event = payload.get("event") if notification.method == "session.event" else None
        if not isinstance(event, dict):
            return
        kind, data = str(event.get("type") or ""), event.get("data")
        data = data if isinstance(data, dict) else {}
        session = str(payload.get("sessionId") or self.session_id)
        if session == self.session_id:
            self._root(event, kind, data)
        self._flight(kind, session)
        self._tool_flight(kind, session, data)
        row = self._row(event, kind, data)
        if row is not None:
            if session != self.session_id:
                row["parent_tool_use_id"] = session
            self.rows.write({**row, "session_id": self.session_id})

    def prompted(self) -> None:
        """Start the answer to a prompt: the result row says how that ends, and counts every call since the last."""
        self._events.clear()
        self._final_response = self._finish_reason = ""
        self.failure = {}
        self._done.clear()

    def counted(self) -> None:
        """Forget the calls a result row has counted; the calls in flight and the sub-agents at work stay known."""
        self.calls, self.usage = 0, {}

    def wait(self) -> None:
        self._done.wait()
        if self._error is not None:
            raise self._error

    def fail(self, error: BaseException) -> None:
        self._error = error
        self._done.set()

    def outcome(self, result: Any) -> Any:
        complete = SimpleNamespace(
            events=self._events,
            final_response=self._final_response or getattr(result, "final_response", ""),
            finish_reason=self._finish_reason or getattr(result, "finish_reason", ""),
            session_id=self.session_id,
        )
        return normalize_run_result(complete, self.session_id)

    def in_flight(self) -> dict[str, float]:
        """Return the age of each oldest in-flight operation."""
        with self._lock:
            now = _clock()
            started = {MODEL_REQUEST: self._in_flight.values(), TOOL_CALL: self._tools.values()}
            return {what: now - min(since) for what, since in started.items() if since}

    def _root(self, event: dict[str, object], kind: str, data: Mapping[str, object]) -> None:
        self._events.append(event)
        if kind == _ASSISTANT_MESSAGE:
            message = data.get("message")
            if isinstance(message, dict):
                self._final_response = _text(message.get("content"))
        elif kind == _TURN_END:
            reason = data.get("reason")
            reason = reason if isinstance(reason, dict) else {}
            error = reason.get("error")
            self._finish_reason = str(reason.get("kind") or "")
            self.failure = error if isinstance(error, dict) else {}

    def _row(self, event: Mapping[str, object], kind: str, data: Mapping[str, object]) -> dict[str, object] | None:
        if kind == _ASSISTANT_MESSAGE:
            self.calls += 1
            return self._assistant(event, data)
        if kind == _ASSISTANT_ATTEMPT:
            self.calls += 1
        elif kind == _COMPACTION_SUMMARY:
            return self._compaction(event, data)
        elif kind == _TOOL_RESULT:
            return _tool_result(data)
        elif kind == "llm/retry":
            return _retry(data)
        return None

    def _progress(self, method: str, payload: Mapping[str, object]) -> None:
        self._notification_index += 1
        if method == "subagent.started":
            child = str(payload.get("childSessionId") or "")
            if child:
                self._children.add(child)
                self._done.clear()
        elif method == "subagent.finished":
            self._children.discard(str(payload.get("childSessionId") or ""))
            self._last_child_finish = self._notification_index
        elif (
            method == "session.status"
            and payload.get("sessionId") == self.session_id
            and payload.get("status") == "idle"
            and not self._children
            and self._notification_index > self._last_child_finish
        ):
            self._done.set()

    def _flight(self, kind: str, session: str) -> None:
        with self._lock:
            if kind in _CALL_OPENS:
                self._in_flight[session] = _clock()
            elif kind in _CALL_CLOSES:
                self._in_flight.pop(session, None)

    def _tool_flight(self, kind: str, session: str, data: Mapping[str, object]) -> None:
        message = data.get("message")
        with self._lock:
            if kind == _TOOL_STARTS:
                self._tools[session, str(data.get("callId") or "")] = _clock()
            elif kind == _TOOL_RESULT and isinstance(message, dict):
                self._tools.pop((session, str(message.get("toolCallId") or "")), None)
            elif kind == _TURN_END:
                for call in [call for call in self._tools if call[0] == session]:
                    del self._tools[call]

    def _assistant(self, event: Mapping[str, object], data: Mapping[str, object]) -> dict[str, object]:
        message = data.get("message")
        message = message if isinstance(message, dict) else {}
        source = message.get("source")
        usage = self._spent(step_usage(event))
        return {
            "type": "assistant",
            "message": {
                "id": str(message.get("id") or ""),
                "type": "message",
                "role": "assistant",
                "model": str(source.get("model") or "") if isinstance(source, dict) else "",
                "content": _content(message.get("content")),
                "usage": usage,
            },
        }

    def _compaction(self, event: Mapping[str, object], data: Mapping[str, object]) -> dict[str, object] | None:
        reported = compaction_usage(event)
        if reported is None:
            return None
        self.calls += 1
        return {
            "type": _SYSTEM,
            "subtype": "compact_boundary",
            "compact_metadata": {"trigger": "auto", "pre_tokens": data.get("shadowedTokenCount")},
            "model": str(data.get("model") or ""),
            "usage": self._spent(reported),
        }

    def _spent(self, reported: Mapping[str, int] | None) -> dict[str, object]:
        usage = {name: count for name, count in (reported or {}).items() if name in _USAGE_NAMES}
        for name, count in usage.items():
            self.usage[name] = self.usage.get(name, 0) + count
        return self.row_usage(usage)

    def row_usage(self, usage: Mapping[str, int]) -> dict[str, object]:
        return _hour_long_writes(usage) if self.hour_cache else dict(usage)


#: The token counts of a row, by the names an Anthropic ``usage`` block gives them.
_USAGE_NAMES = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def _hour_long_writes(usage: Mapping[str, int]) -> dict[str, object]:
    written = usage.get("cache_creation_input_tokens", 0)
    return {**usage, "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": written}}


def _content(blocks: object) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for block in blocks if isinstance(blocks, list) else []:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == _TEXT:
            out.append({"type": _TEXT, "text": str(block.get("text") or "")})
        elif kind == "reasoning":
            out.append({"type": "thinking", "thinking": str(block.get("text") or "")})
        elif kind == "tool-call":
            out.append(
                {
                    "type": "tool_use",
                    "id": str(block.get("id") or ""),
                    "name": str(block.get("name") or ""),
                    "input": _arguments(block.get("arguments")),
                }
            )
    return out


def _arguments(raw: object) -> object:
    if isinstance(raw, str):
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
    return {"arguments": raw}


def _text(blocks: object) -> str:
    return "".join(
        str(block.get("text") or "")
        for block in (blocks if isinstance(blocks, list) else [])
        if isinstance(block, dict) and block.get("type") == _TEXT
    )


def _tool_result(data: Mapping[str, object]) -> dict[str, object] | None:
    message = data.get("message")
    if not isinstance(message, dict):
        return None
    block = {
        "type": "tool_result",
        "tool_use_id": str(message.get("toolCallId") or ""),
        "content": _text(message.get("content")),
        "is_error": message.get("isError") is True,
    }
    return {"type": "user", "message": {"role": "user", "content": [block]}}


def _retry(data: Mapping[str, object]) -> dict[str, object]:
    failure = data.get("failure")
    failure = failure if isinstance(failure, dict) else {}
    return {
        "type": _SYSTEM,
        "subtype": "api_retry",
        "attempt": data.get("retry"),
        "max_retries": data.get("maxRetries"),
        "retry_delay_ms": data.get("delayMs"),
        "error_status": failure.get("status"),
        "error": str(failure.get("code") or ""),
    }


def result_row(turn: Turn, outcome: Any, seconds: float) -> dict[str, object]:
    failure = turn.failure
    row: dict[str, object] = {
        "type": "result",
        "subtype": "error_during_execution" if outcome.error else "success",
        "is_error": bool(outcome.error),
        "duration_ms": int(seconds * 1000),
        "num_turns": turn.calls,
        "result": outcome.error or outcome.text,
        "session_id": turn.session_id,
        "usage": turn.row_usage({name: turn.usage.get(name, 0) for name in _USAGE_NAMES}),
    }
    if outcome.finish_reason == MAX_TOKENS_FINISH:
        row["stop_reason"] = MAX_TOKENS_STOP
    elif outcome.error and failure.get("code") == CONTEXT_EXCEEDED_CODE:
        row["stop_reason"] = CONTEXT_EXCEEDED_STOP
    status = failure.get("status")
    if outcome.error and isinstance(status, int) and not isinstance(status, bool):
        row["api_error_status"] = status
    return row


def prompt_of(line: str) -> str:
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return line.strip()
    message = row.get("message") if isinstance(row, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    return _text(content) if isinstance(content, list) else line.strip()


def _runtime_env(env: Mapping[str, str]) -> dict[str, str]:
    return {**env, IMPORT_PATH_ENV: os.pathsep.join(other_imports(env))}


def _home() -> Path:
    value = os.environ.get(HOME_ENV, "").strip()
    if not os.path.isabs(value):
        raise Refused(f"{HOME_ENV} must name the runtime's home, an absolute path the launcher sets")
    return Path(value)


def _mcp_servers(config: str | None) -> list[dict[str, str]]:
    if not config:
        return []
    with contextlib.suppress(OSError, json.JSONDecodeError):
        servers = json.loads(Path(config).read_text(encoding=_ENCODING)).get("mcpServers")
        return [{"name": str(name)} for name in servers] if isinstance(servers, dict) else []
    return []


def _hour_cache(options: Options, env: Mapping[str, str]) -> bool:
    return not options.reading and env.get(CACHE_TTL_ENV, "").strip() == HOUR_TTL


def _launch(options: Options, home: Path, cwd: Path) -> HarnessLaunch:
    effort = harness_reasoning_effort(DEFAULT_REASONING_EFFORT)
    compaction = COMPACTION_PATCH
    try:
        if options.reading:
            overrides = {SYSTEM_PROMPT_ENV: options.role} if options.role else {}
            env = child_environment(overrides, READ_ONLY)
            route = gateway_route_patch(env[GATEWAY_BASE_URL_ENV], options.model, max_tokens=max_tokens_from_env(env))
            home.mkdir(parents=True, mode=0o700, exist_ok=True)
            patch = write_text_nofollow(home, (READING_PATCH_NAME,), READING_PATCH + route, mode=0o600)
            profile = READING_PROFILE
        else:
            env = child_environment(None, FULL_ACCESS)
            instructions = f"{options.role.rstrip()}\n\n{WAITING_NOTE}\n" if options.role else ""
            retention = HOUR_RETENTION if _hour_cache(options, env) else ""
            compaction = SESSION_COMPACTION_PATCH
            request = DshSessionHome(
                home, options.model, instructions, options.mcp_config, UNATTENDED_OFF, retention, compaction
            )
            boot = prepare_session_home(request, env)
            env.update(boot.env_additions)
            patch, profile = boot.patch, SESSION_PROFILE
    except (DeepSeekSessionError, SpecialistAgentUnavailableError, OSError) as error:
        raise Refused(str(error)) from error
    env = _runtime_env({**env, "DSH_TELEMETRY_MODE": "DISABLED"})
    return HarnessLaunch(
        home,
        cwd,
        options.model,
        effort,
        env,
        REQUEST_TIMEOUT_S,
        profile=profile,
        patches=(patch,),
        compaction=compaction,
    )


class Bridge:
    """One runtime and the conversation held on it, as a CLI's turns."""

    def __init__(self, options: Options, rows: Rows) -> None:
        self._options, self._rows = options, rows
        self._session_id = options.session_id or str(uuid.uuid4())
        self._harness: Any = None
        self._session: Any = None
        self._turn = Turn(rows, self._session_id)
        # Held while a notification is noted, and while a result row is written and its calls are forgotten, so
        # every call is counted by exactly one result row.
        self._noting = threading.Lock()
        self._subscription: Any = None
        self._listener: threading.Thread | None = None
        self._listener_error: BaseException | None = None
        self._closed = threading.Event()

    def start(self, cwd: Path) -> None:
        """Open a fresh or restored conversation and write its init row."""
        options = self._options
        launch = _launch(options, _home(), cwd)
        self._turn.hour_cache = _hour_cache(options, launch.env)
        try:
            sdk = load_harness_sdk()
            self._harness = start_harness(sdk, launch)
            if options.resume:
                if not hasattr(self._harness, "resume_session"):
                    raise Refused("the installed DeepSeek Harness SDK cannot resume a conversation")
                self._session = self._harness.resume_session(self._session_id)
            else:
                self._session = self._harness.start_session(self._session_id)
            self._subscription = self._harness.client.subscribe_session_notifications(self._session_id)
        except DeepSeekSessionError as error:
            raise Refused(str(error)) from error
        except sdk_failures() as error:
            self.close()
            what = f"cannot resume conversation {self._session_id}" if options.resume else "the runtime did not start"
            raise Refused(f"{what}: {error}") from error
        self._rows.write(
            {
                "type": _SYSTEM,
                "subtype": "init",
                "session_id": self._session_id,
                "cwd": str(cwd),
                "model": options.model,
                "harness": "dsh",
                "harness_version": dsh_sdk_version(),
                "mcp_servers": [] if options.reading else _mcp_servers(options.mcp_config),
            }
        )
        self._listener = threading.Thread(target=self._listen, name="dsh-session-notifications", daemon=True)
        self._listener.start()
        threading.Thread(target=self._say_calls_in_flight, name="dsh-calls-in-flight", daemon=True).start()

    def turn(self, prompt: str) -> bool:
        """Run one prompt and write its result row once the root and the sub-agents it started are idle."""
        if self._listener_error is not None:
            raise Refused(f"the runtime failed between turns: {self._listener_error}")
        turn = self._turn
        with self._noting:
            turn.prompted()
        started = _clock()
        try:
            done = self._session.run(prompt)
            turn.wait()
        except sdk_failures() as error:
            raise Refused(f"the runtime failed in a turn: {error}") from error
        with self._noting:
            outcome = turn.outcome(done)
            self._rows.write(result_row(turn, outcome, _clock() - started))
            turn.counted()
        return not outcome.error

    def close(self) -> None:
        self._closed.set()
        harness, self._harness = self._harness, None
        if harness is not None:
            with contextlib.suppress(*sdk_failures()):
                harness.close()
        if self._subscription is not None:
            self._subscription.close()
        if self._listener is not None and self._listener is not threading.current_thread():
            self._listener.join(timeout=0.5)

    def _listen(self) -> None:
        try:
            while not self._closed.is_set():
                notification = self._subscription.next()
                with self._noting:
                    self._turn.note(notification)
        except sdk_failures() as error:
            if not self._closed.is_set():
                self._listener_error = error
                self._turn.fail(error)

    def _say_calls_in_flight(self) -> None:
        while not self._closed.wait(IN_FLIGHT_ROW_S / 4):
            if _clock() - self._rows.written_at < IN_FLIGHT_ROW_S:
                continue
            vouched = [(what, waited) for what, waited in self._turn.in_flight().items() if waited <= IN_FLIGHT_MAX_S]
            if vouched:
                what, waited = vouched[0]
                row = {"type": _SYSTEM, "subtype": what, "session_id": self._session_id, "waited_s": int(waited)}
                self._rows.write(row)


def _whole(stream: TextIO) -> Iterator[str]:
    yield stream.read()


def _messages(stream: TextIO) -> Iterator[str]:
    for line in stream:
        if line.strip():
            yield prompt_of(line)


class Inbox:
    """Read stdin concurrently so launch cannot block on a full pipe."""

    def __init__(self, stream: TextIO, prompts: Callable[[TextIO], Iterator[str]]) -> None:
        self._brought: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._fill, args=(stream, prompts), name="dsh-stdin", daemon=True).start()

    def _fill(self, stream: TextIO, prompts: Callable[[TextIO], Iterator[str]]) -> None:
        # A stream closed under the reader as the process ends is the end of what it brings.
        with contextlib.suppress(OSError, ValueError):
            for prompt in prompts(stream):
                self._brought.put(prompt)
        self._brought.put(None)

    def __iter__(self) -> Iterator[str]:
        while (prompt := self._brought.get()) is not None:
            yield prompt


def parse(argv: Sequence[str] | None) -> Options:
    parser = argparse.ArgumentParser(prog=f"python -m {MODULE}", description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--model", default="", help="the harness model; DSH_MODEL's, or the default, when not given")
    parser.add_argument("--system-prompt-file", type=Path, help="the role, sent as the baseline instructions")
    conversation = parser.add_mutually_exclusive_group()
    conversation.add_argument("--session-id", default="", help="the id a fresh conversation is opened under")
    conversation.add_argument("--resume", default="", help="the id of the conversation to go on with")
    parser.add_argument("--mcp-config", help="a Claude-style MCP config whose servers the runtime connects")
    parser.add_argument("--print", dest="one_shot", action="store_true", help="run stdin as one prompt and exit")
    parser.add_argument("--read-only", dest="reading", action="store_true", help="boot the composition that only reads")
    args = parser.parse_args(argv)
    role = args.system_prompt_file.read_text(encoding=_ENCODING) if args.system_prompt_file else ""
    return Options(
        model=resolve_forge_llm_model(AGENT_BACKEND_DEEPSEEK, explicit=args.model),
        role=role,
        session_id=args.resume or args.session_id,
        resume=bool(args.resume),
        mcp_config=args.mcp_config,
        one_shot=args.one_shot,
        reading=args.reading,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run stdin as one conversation."""
    options = parse(argv)
    inbox = Inbox(sys.stdin, _whole if options.one_shot else _messages)
    bridge = Bridge(options, Rows(sys.stdout))
    try:
        bridge.start(Path.cwd())
        for prompt in inbox:
            succeeded = bridge.turn(prompt)
            if options.one_shot:
                return 0 if succeeded else 1
        return 0
    except Refused as refused:
        print(f"dsh: {refused}", file=sys.stderr, flush=True)
        return 1
    finally:
        bridge.close()


if __name__ == "__main__":
    sys.exit(main())
