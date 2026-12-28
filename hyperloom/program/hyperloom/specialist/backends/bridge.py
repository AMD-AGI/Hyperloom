# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What every bridge process shares: the process a session runs as the agent CLI of a backend whose runtime speaks
no stream-json of its own (:mod:`~hyperloom.specialist.backends.codex_cli`,
:mod:`~hyperloom.specialist.backends.dsh_cli`). It reads stream-json user messages from stdin, writes the rows a
Claude CLI writes to stdout, says what has been in flight while a turn is quiet, and runs the messages as turns of one
conversation until stdin ends. Each backend's module adapts what its runtime reports to these rows."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Protocol, TextIO

from hyperloom.specialist.backends.base import IMPORT_PATH_ENV, other_imports

#: The token counts of a row, by the names an Anthropic ``usage`` block gives them.
USAGE_NAMES = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
#: The type of the rows that are no message of the conversation, and of a content block that is text.
SYSTEM, TEXT = "system", "text"
#: The subtypes of the row that says a model call or a tool call is still in flight.
MODEL_REQUEST, TOOL_CALL = "model_request", "tool_call"
#: How long the log stays quiet before a row says what is in flight, and how long a call is vouched for at most.
IN_FLIGHT_ROW_S = 60.0
IN_FLIGHT_MAX_S = 3600.0
#: The stop reason of a turn past its model's window, as a Claude CLI words it.
CONTEXT_EXCEEDED_STOP = "model_context_window_exceeded"


class Refused(RuntimeError):
    """The runtime cannot serve the conversation the command line asks for."""


class Rows:
    """The launch's stdout: one JSON row a line, each flushed as it is written, from any thread."""

    def __init__(self, out: TextIO) -> None:
        self._out, self._lock = out, threading.Lock()
        self.written_at = time.monotonic()

    def write(self, row: Mapping[str, object]) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            self._out.write(line)
            self._out.flush()
            self.written_at = time.monotonic()


def runtime_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` for the runtime and the commands its tools run, which import as they did before the bridge's launch
    put this app first: the runtime is given its environment whole, so the variable is set anew."""
    return {**env, IMPORT_PATH_ENV: os.pathsep.join(other_imports(env))}


def runtime_home(name: str, whose: str) -> Path:
    """The runtime's home, which the variable ``name`` names; raises :class:`Refused` unless it is absolute."""
    value = os.environ.get(name, "").strip()
    if not os.path.isabs(value):
        raise Refused(f"{name} must name {whose} home, an absolute path the launcher sets")
    return Path(value)


def text_of(blocks: object) -> str:
    """The text of a list of content blocks."""
    return "".join(
        str(block.get("text") or "")
        for block in (blocks if isinstance(blocks, list) else [])
        if isinstance(block, dict) and block.get("type") == TEXT
    )


def arguments(raw: object) -> object:
    """A tool call's arguments as the ``input`` of a ``tool_use`` block: an object, the raw value wrapped when it is
    none."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
    return {"arguments": raw}


def prompt_of(line: str) -> str:
    """The prompt of one line of stdin: a stream-json user message's text, or the line itself."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return line.strip()
    message = row.get("message") if isinstance(row, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    return text_of(content) if isinstance(content, list) else line.strip()


def messages(stream: TextIO) -> Iterator[str]:
    """The prompt of each message ``stream`` brings, a line each."""
    for line in stream:
        if line.strip():
            yield prompt_of(line)


def whole(stream: TextIO) -> Iterator[str]:
    """All ``stream`` brings, as one prompt."""
    yield stream.read()


class Inbox:
    """Read stdin concurrently so launch cannot block on a full pipe."""

    def __init__(self, stream: TextIO, prompts: Callable[[TextIO], Iterator[str]]) -> None:
        self._brought: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._fill, args=(stream, prompts), name="bridge-stdin", daemon=True).start()

    def _fill(self, stream: TextIO, prompts: Callable[[TextIO], Iterator[str]]) -> None:
        # A stream closed under the reader as the process ends is the end of what it brings.
        with contextlib.suppress(OSError, ValueError):
            for prompt in prompts(stream):
                self._brought.put(prompt)
        self._brought.put(None)

    def __iter__(self) -> Iterator[str]:
        while (prompt := self._brought.get()) is not None:
            yield prompt


def say_calls_in_flight(
    closed: threading.Event, rows: Rows, session_id: str, in_flight: Callable[[], Mapping[str, float]]
) -> None:
    """Until ``closed``, write a row for a model call or a tool call that has been in flight since the log's last row,
    every :data:`IN_FLIGHT_ROW_S`, for as long as it is vouched for; ``in_flight`` is the age of each oldest one."""
    while not closed.wait(IN_FLIGHT_ROW_S / 4):
        if time.monotonic() - rows.written_at < IN_FLIGHT_ROW_S:
            continue
        vouched = [(what, waited) for what, waited in in_flight().items() if waited <= IN_FLIGHT_MAX_S]
        if vouched:
            what, waited = vouched[0]
            rows.write({"type": SYSTEM, "subtype": what, "session_id": session_id, "waited_s": int(waited)})


class Conversation(Protocol):
    """One runtime and the conversation held on it, as a CLI's turns."""

    def start(self, cwd: Path) -> None:
        """Open the conversation, a resumed one restored, and write ``init``; raises :class:`Refused`."""

    def turn(self, prompt: str) -> bool:
        """Run ``prompt`` as the next turn and write its rows; whether it ended without an error."""

    def close(self) -> None: ...


def serve(conversation: Conversation, *, one_shot: bool, program: str) -> int:
    """Run the messages stdin brings as turns of ``conversation`` until it ends, or, ``one_shot``, the one prompt it
    holds; the exit code. A refusal is said on stderr after ``program``'s name."""
    inbox = Inbox(sys.stdin, whole if one_shot else messages)
    try:
        conversation.start(Path.cwd())
        for prompt in inbox:
            succeeded = conversation.turn(prompt)
            if one_shot:
                return 0 if succeeded else 1
        return 0
    except Refused as refused:
        print(f"{program}: {refused}", file=sys.stderr, flush=True)
        return 1
    finally:
        conversation.close()
