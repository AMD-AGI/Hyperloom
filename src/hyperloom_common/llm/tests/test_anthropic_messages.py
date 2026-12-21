# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Anthropic Messages transport reads every reply as server-sent events and returns what the whole body says."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from hyperloom_common.llm import claude_oneshot, llm_config
from hyperloom_common.llm.claude_oneshot import AnthropicCompletionRequest
from hyperloom_common.llm.llm_config import aanthropic_messages

#: A reply as the Messages API streams it: a thinking block, a ping, a text block in two deltas, then the stop.
REPLY: tuple[dict[str, Any], ...] = (
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "model": "claude-x",
            "content": [],
            "usage": {"input_tokens": 21, "cache_read_input_tokens": 3, "output_tokens": 1},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "ping"},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "hello "}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "world"}},
    {"type": "content_block_stop", "index": 1},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 7},
    },
    {"type": "message_stop"},
)
USAGE = {"input_tokens": 21, "cache_read_input_tokens": 3, "output_tokens": 7}
MESSAGES = [{"role": "user", "content": "hi"}]
OVERLOADED = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}


def _stream(*events: dict[str, Any]) -> bytes:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n" for event in events
    ).encode()


def _with_text(text: str) -> tuple[dict[str, Any], ...]:
    """REPLY with its two text deltas replaced by one carrying ``text``."""

    delta = {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}}
    return (*REPLY[:6], delta, *REPLY[8:])


def _transport(content: Any, seen: list[httpx.Request] | None = None, status: int = 200) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, content=content, headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handle)


def _async_client(content: Any, seen: list[httpx.Request] | None = None, status: int = 200) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="https://gateway.test", transport=_transport(content, seen, status))


def _read(content: Any, seen: list[httpx.Request] | None = None, status: int = 200, **params: Any) -> Any:
    """The reply :func:`aanthropic_messages` reads from a gateway that answers ``content``."""

    async def read() -> Any:
        async with _async_client(content, seen, status) as client:
            return await aanthropic_messages(client, **{"model": "claude", **params})

    return asyncio.run(read())


async def _bytes(body: bytes) -> AsyncIterator[bytes]:
    """``body`` a byte at a time."""

    for index in range(len(body)):
        yield body[index : index + 1]


async def _apings(seconds: float) -> AsyncIterator[bytes]:
    """A reply whose text never comes: pings for ``seconds``, then the stream ends."""

    yield _stream(REPLY[0], REPLY[4])
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        await asyncio.sleep(0.05)
        yield _stream({"type": "ping"})


def test_a_reply_reads_as_the_whole_body_would_and_asks_for_the_stream() -> None:
    seen: list[httpx.Request] = []

    result = _read(_stream(*REPLY), seen, messages=MESSAGES, max_tokens=8)

    assert (result.text, result.stop_reason, result.usage) == ("hello world", "end_turn", USAGE)
    [request] = seen
    assert request.url.path == "/v1/messages"
    assert json.loads(request.content) == {"model": "claude", "messages": MESSAGES, "max_tokens": 8, "stream": True}


@pytest.mark.asyncio
async def test_a_system_prompt_is_sent_beside_the_stream_flag() -> None:
    seen: list[httpx.Request] = []

    async with _async_client(_stream(*REPLY), seen) as client:
        result = await aanthropic_messages(client, model="claude", system="sys")

    assert (result.text, result.stop_reason, result.usage) == ("hello world", "end_turn", USAGE)
    assert json.loads(seen[0].content) == {"model": "claude", "system": "sys", "stream": True}


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ({"input_tokens": 21, "output_tokens": 1}, {"output_tokens": 7}),
        ({"input_tokens": 0, "output_tokens": 0}, {"input_tokens": 21, "output_tokens": 7}),
    ],
    ids=["counts-split-across-the-stream", "every-count-at-the-end"],
)
def test_the_usage_is_message_starts_with_message_deltas_counts_over_it(
    start: dict[str, int], end: dict[str, int]
) -> None:
    """The Messages API sends the input count up front; the SaFE llm-proxy sends zeros there and every count last."""

    opening = {**REPLY[0], "message": {**REPLY[0]["message"], "usage": start}}
    result = _read(_stream(opening, *REPLY[1:-2], {**REPLY[-2], "usage": end}, REPLY[-1]))

    assert result.usage == {"input_tokens": 21, "output_tokens": 7}


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"], ids=["u2028", "u2029", "u0085"])
def test_text_holding_a_unicode_line_separator_reads_as_the_whole_body_would(separator: str) -> None:
    text = f"line one{separator}line two"

    result = _read(_stream(*_with_text(text)))

    assert result.text == text


def test_a_reply_that_arrives_a_byte_at_a_time_with_crlf_line_ends_reads_the_same() -> None:
    body = _stream(*_with_text("line one\u2028line two")).replace(b"\n", b"\r\n")

    result = _read(_bytes(body))

    assert (result.text, result.stop_reason, result.usage) == ("line one\u2028line two", "end_turn", USAGE)


@pytest.mark.parametrize(
    ("body", "found"),
    [
        (_stream(*REPLY[:7], OVERLOADED), "stream error: overloaded_error: Overloaded"),
        (_stream(*REPLY[:-1]), "ended before message_stop"),
        (b"event: message_start\ndata: {not json\n\n", "non-JSON event"),
        (b"data: [1, 2]\n\n", "malformed event"),
        (_stream(REPLY[0], REPLY[6], *REPLY[-2:]), "malformed event"),
    ],
    ids=["error-event", "cut-before-stop", "not-json", "not-an-object", "delta-without-its-block"],
)
def test_an_error_event_a_cut_stream_or_an_unreadable_event_raises(body: bytes, found: str) -> None:
    with pytest.raises(RuntimeError, match=found):
        _read(body)


@pytest.mark.parametrize(
    ("status", "body"), [(401, b"unauthorized"), (504, b"upstream request timeout")], ids=["401", "504"]
)
def test_a_failed_status_raises_with_its_body(status: int, body: bytes) -> None:
    with pytest.raises(RuntimeError, match=f"status={status} body={body.decode()}"):
        _read(body, status=status)


@pytest.mark.asyncio
async def test_a_transport_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("gateway down", request=request)

    monkeypatch.setattr(llm_config, "_ANTHROPIC_CONNECT_BACKOFF_S", 0.0)
    async with httpx.AsyncClient(base_url="https://gateway.test", transport=httpx.MockTransport(refuse)) as client:
        with pytest.raises(httpx.ConnectError, match="gateway down"):
            await aanthropic_messages(client, model="claude")


@pytest.mark.asyncio
async def test_timeout_s_bounds_the_whole_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_oneshot, "get_async_anthropic_client", lambda **_: _async_client(_apings(3.0)))
    request = AnthropicCompletionRequest(model="claude", messages=MESSAGES, max_tokens=8, timeout_s=0.2)

    with pytest.raises(asyncio.TimeoutError):
        await claude_oneshot.aanthropic_completion(request=request, env={"ANTHROPIC_API_KEY": "k"})
