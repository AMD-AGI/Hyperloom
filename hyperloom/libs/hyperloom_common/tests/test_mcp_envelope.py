# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ``hyperloom_common.mcp_envelope``."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from hyperloom_common.mcp_envelope import InvalidParamsError, dispatch_envelope

_TOOLS = [{"name": "echo", "description": "Give the call back.", "inputSchema": {"type": "object"}}]


def _call(method: str, params: dict[str, Any] | None = None, *, seen: list[tuple[str, Any]] | None = None) -> Any:
    """Dispatch one request to a server whose one tool gives its call back."""

    async def handle(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if seen is not None:
            seen.append((name, arguments))
        return {"name": name, "arguments": arguments}

    return asyncio.run(
        dispatch_envelope(
            method,
            {} if params is None else params,
            server_name="a-server",
            tool_definitions=_TOOLS,
            handle_tool_call=handle,
        )
    )


def test_initialize_names_the_server_and_takes_the_clients_protocol_version() -> None:
    result = _call("initialize", {"protocolVersion": "2025-03-26"})

    assert result["serverInfo"]["name"] == "a-server"
    assert result["protocolVersion"] == "2025-03-26"
    assert result["capabilities"] == {"tools": {"listChanged": False}}


def test_initialize_without_a_protocol_version_answers_the_default() -> None:
    assert _call("initialize")["protocolVersion"] == "2024-11-05"


def test_tools_list_gives_the_servers_definitions() -> None:
    assert _call("tools/list") == {"tools": _TOOLS}


@pytest.mark.parametrize(
    ("method", "answer"),
    [
        ("ping", {}),
        ("shutdown", {}),
        ("logging/setLevel", {}),
        ("resources/list", {"resources": []}),
        ("prompts/list", {"prompts": []}),
    ],
)
def test_lifecycle_and_list_methods_are_answered_without_the_server(method: str, answer: dict[str, Any]) -> None:
    seen: list[tuple[str, Any]] = []

    assert _call(method, seen=seen) == answer
    assert seen == []


def test_a_tool_call_reaches_the_server_with_its_name_and_arguments() -> None:
    result = _call("tools/call", {"name": "echo", "arguments": {"text": "hi"}})

    assert result == {"name": "echo", "arguments": {"text": "hi"}}


@pytest.mark.parametrize("params", [{"name": "echo"}, {"name": "echo", "arguments": None}])
def test_arguments_left_out_are_an_empty_object(params: dict[str, Any]) -> None:
    assert _call("tools/call", params) == {"name": "echo", "arguments": {}}


def test_a_call_without_a_name_reaches_the_server_with_an_empty_one() -> None:
    assert _call("tools/call", {"arguments": {}})["name"] == ""


@pytest.mark.parametrize("arguments", [[], ["a"], "text", 0, False])
def test_arguments_that_are_no_object_are_refused_before_the_server(arguments: Any) -> None:
    seen: list[tuple[str, Any]] = []

    with pytest.raises(InvalidParamsError, match="must be an object"):
        _call("tools/call", {"name": "echo", "arguments": arguments}, seen=seen)

    assert seen == []


def test_an_unsupported_method_is_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="unsupported MCP method: does/not/exist"):
        _call("does/not/exist")


def test_invalid_params_is_a_value_error() -> None:
    assert issubclass(InvalidParamsError, ValueError)
