# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a bridge shares that speaks the stream-json protocol of a Claude CLI over another agent runtime
(:mod:`~hyperloom_multibranch.specialist.dsh_cli`, :mod:`~hyperloom_multibranch.specialist.codex_cli`): the rows it
writes, the prompts it reads, and the environment it is launched with.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TextIO

#: The directory this app's packages are imported from, and the variable that names such directories to a Python.
PACKAGES = Path(__file__).resolve().parents[2]
IMPORT_PATH_ENV = "PYTHONPATH"
#: How often a model call or a tool call in flight is said in the log, well inside the silence a session takes its
#: CLI for lost after, and how long one call is vouched for: the longest the DeepSeek Harness's waiting tool blocks.
IN_FLIGHT_ROW_S = 60.0
IN_FLIGHT_MAX_S = 3600.0
#: The rows that say them.
MODEL_REQUEST, TOOL_CALL = "model_request", "tool_call"
#: How a Claude CLI words the stop of a conversation past its model's window, and of a reply cut at its output cap.
CONTEXT_EXCEEDED_STOP = "model_context_window_exceeded"
MAX_TOKENS_STOP = "max_tokens"
#: The token counts of a row, by the names an Anthropic ``usage`` block gives them.
USAGE_NAMES = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
#: The type of the rows that are no message of the conversation, and of a content block that is text.
SYSTEM, TEXT = "system", "text"
ENCODING = "utf-8"


class Rows:
    """The launch's stdout: one JSON row a line, each flushed as it is written, from any thread."""

    def __init__(self, out: TextIO, clock: Callable[[], float] = time.monotonic) -> None:
        self._out, self._clock, self._lock = out, clock, threading.Lock()
        self.written_at = clock()

    def write(self, row: Mapping[str, object]) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            self._out.write(line)
            self._out.flush()
            self.written_at = self._clock()


def text_of(blocks: object) -> str:
    """The text of a Claude message's content blocks."""
    return "".join(
        str(block.get("text") or "")
        for block in (blocks if isinstance(blocks, list) else [])
        if isinstance(block, dict) and block.get("type") == TEXT
    )


def prompt_of(line: str) -> str:
    """The text of one stream-json user message; a line that is none is the prompt as written."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return line.strip()
    message = row.get("message") if isinstance(row, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    return text_of(content) if isinstance(content, list) else line.strip()


def whole(stream: TextIO) -> Iterator[str]:
    """All that ``stream`` holds as one prompt, as a ``--print`` run takes it."""
    yield stream.read()


def messages(stream: TextIO) -> Iterator[str]:
    """The prompt of each message ``stream`` brings, a line each."""
    for line in stream:
        if line.strip():
            yield prompt_of(line)


class Inbox:
    """The prompts stdin brings, read by a thread of its own from the start: a session writes its launch prompt
    before the runtime is up, and must not wait on a full pipe until it is."""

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


def _other_imports(env: Mapping[str, str]) -> list[str]:
    """The directories ``env`` names for imports besides this app's packages."""
    return [entry for entry in env.get(IMPORT_PATH_ENV, "").split(os.pathsep) if entry and Path(entry) != PACKAGES]


def bridge_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` as a bridge is launched with it: this app's packages first among what its Python imports. A session's
    allowlisted environment does not say where they are, so a Python given ``env`` alone would run the copy it has
    installed, or none, where the app itself runs from a source tree."""
    return {**env, IMPORT_PATH_ENV: os.pathsep.join([str(PACKAGES), *_other_imports(env)])}


def runtime_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` for the runtime and the commands its tools run, which import as they did before :func:`bridge_env`. An
    SDK lays it over this process's environment, so the variable is set anew, to nothing when nothing else was named,
    and not left out."""
    return {**env, IMPORT_PATH_ENV: os.pathsep.join(_other_imports(env))}


__all__ = [
    "CONTEXT_EXCEEDED_STOP",
    "ENCODING",
    "IMPORT_PATH_ENV",
    "IN_FLIGHT_MAX_S",
    "IN_FLIGHT_ROW_S",
    "MAX_TOKENS_STOP",
    "MODEL_REQUEST",
    "PACKAGES",
    "SYSTEM",
    "TEXT",
    "TOOL_CALL",
    "USAGE_NAMES",
    "Inbox",
    "Rows",
    "bridge_env",
    "messages",
    "prompt_of",
    "runtime_env",
    "text_of",
    "whole",
]
