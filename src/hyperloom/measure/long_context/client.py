# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Greedy completions of a text prompt over the server's OpenAI-compatible HTTP API, for the long-context check.

The prompt is sent as it is (``/v1/completions``, no chat template) with temperature 0. Each request is bounded in all
(:func:`request_timeout`), and an answer that is not a completion is refused with a message safe to put in a result; the
check reads what a long prompt needs from the answer, the number of prompt tokens the server counted. Nothing here uses the
proxy environment: the server is on this machine.
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

__all__ = [
    "REQUEST_TIMEOUT_SEC",
    "Answer",
    "CompletionError",
    "complete_text",
    "discover_model",
    "post_json",
    "request_timeout",
]

log = logging.getLogger(__name__)

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_JSON = {"Content-Type": "application/json"}
_UTF8 = "utf-8"
_MAX_REPLY_BYTES = 1 << 20
#: The longest one request may take, however much of the deadline is left.
REQUEST_TIMEOUT_SEC = 180.0
_PHASE_CAP = "the phase cap ended this process's questions"
_T = TypeVar("_T")


class CompletionError(Exception):
    """A request the server did not answer with a completion; the message is safe to put in a result."""


def request_timeout(deadline: float) -> float:
    """How long the next request may take: what is left until ``deadline`` (a ``time.monotonic()`` instant), at most
    :data:`REQUEST_TIMEOUT_SEC`.

    Raises:
        CompletionError: The deadline has passed.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CompletionError(_PHASE_CAP)
    return min(REQUEST_TIMEOUT_SEC, remaining)


def _bounded(timeout_sec: float, call: Callable[[], _T]) -> _T:
    """``call()``, which must finish within ``timeout_sec`` in all: a socket timeout only limits how long a read waits for
    the next bytes, so a server that trickles its answer would otherwise hold the caller past any deadline. A call that
    outlives it is left to its own thread (a daemon, which ends when the server is stopped or its socket times out).

    Raises:
        CompletionError: The call did not finish in time. Whatever the call raises is raised as it was; a stop (an
            exception that is not an :class:`Exception`, such as ``KeyboardInterrupt``) also ends the call's own thread.
    """
    outcome: list[tuple[bool, object]] = []

    def work() -> None:
        try:
            outcome.append((True, call()))
        except Exception as exc:  # raised again, below, in the caller's thread
            log.debug("a check's request raised on its own thread; the caller raises it again", exc_info=True)
            outcome.append((False, exc))
        except BaseException as exc:  # a stop: raised again, below, in the caller's thread, and here too
            outcome.append((False, exc))
            raise

    thread = threading.Thread(target=work, name="hl-check-request", daemon=True)
    thread.start()
    thread.join(timeout_sec)
    if not outcome:
        raise CompletionError("the request did not finish within its time")
    succeeded, value = outcome[0]
    if succeeded:
        return value  # type: ignore[return-value]
    raise value  # type: ignore[misc]


def _read_json(source: urllib.request.Request | str, timeout_sec: float) -> object:
    with _OPENER.open(source, timeout=timeout_sec) as reply:
        return json.loads(reply.read(_MAX_REPLY_BYTES).decode(_UTF8))


def post_json(url: str, body: dict[str, object], timeout_sec: float) -> dict[str, object]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(_UTF8), headers=_JSON, method="POST")
    try:
        document = _bounded(timeout_sec, lambda: _read_json(request, timeout_sec))
    except urllib.error.HTTPError as exc:
        raise CompletionError(f"the server answered HTTP {exc.code}") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:  # incl. a reply cut short
        raise CompletionError(f"the request failed: {type(exc).__name__}") from None
    if not isinstance(document, dict):
        raise CompletionError("the server's answer is not a JSON object")
    return document


def discover_model(base_url: str, timeout_sec: float) -> str:
    """The id of the model the server serves, from ``/v1/models``: the name a request must carry on a server that checks it."""
    try:
        document = _bounded(timeout_sec, lambda: _read_json(f"{base_url}/v1/models", timeout_sec))
        return str(document["data"][0]["id"])  # type: ignore[index]
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as exc:
        raise CompletionError(f"the server does not list its model: {type(exc).__name__}") from None


@dataclass(frozen=True)
class Answer:
    """One answer: the text, why the generation ended and the prompt tokens the server counted (``None`` when it did not
    say)."""

    text: str
    finish_reason: str
    prompt_tokens: int | None


def _count(usage: object) -> int | None:
    value = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def complete_text(base_url: str, model: str, text: str, *, max_new_tokens: int, timeout_sec: float) -> Answer:
    """The greedy completion of one prompt.

    Raises:
        CompletionError: The request failed, timed out or the answer holds no completion.
    """
    body = {"model": model, "prompt": text, "max_tokens": max_new_tokens, "temperature": 0, "top_p": 1, "stream": False}
    document = post_json(f"{base_url}/v1/completions", body, timeout_sec)
    try:
        choice = document["choices"][0]  # type: ignore[index]
        answer, reason = choice["text"], str(choice.get("finish_reason") or "")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise CompletionError("the server's answer holds no completion") from None
    if not isinstance(answer, str):
        raise CompletionError("the completion's text is not a string")
    return Answer(answer, reason, _count(document.get("usage")))
