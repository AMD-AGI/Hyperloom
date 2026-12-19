# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The MCP request envelope, whatever transport carries the request.

A server answers ``initialize``, ``ping``, ``tools/list`` and the list and lifecycle methods the same way over stdio
and over HTTP; only the tool set behind ``tools/call`` is its own. Keeping the envelope here means a protocol fix --
an error code, a method a client starts sending -- lands in one place, with one set of tests.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any


class InvalidParamsError(ValueError):
    """Invalid agent-supplied MCP tool arguments."""


async def dispatch_envelope(
    method: str,
    params: dict[str, Any],
    *,
    server_name: str,
    tool_definitions: list[dict[str, Any]],
    handle_tool_call: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]],
) -> dict[str, Any]:
    """Answer one supported MCP request, delegating ``tools/call`` to the server."""
    if method == "initialize":
        return {
            "protocolVersion": params.get("protocolVersion") or "2024-11-05",
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": server_name, "version": "0.1.0"},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": tool_definitions}
    if method == "tools/call":
        # Not ``or {}``: a falsy-but-wrong value such as [] would coerce to an
        # empty object and slip past the type check below.
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise InvalidParamsError("tools/call arguments must be an object")
        return await handle_tool_call(str(params.get("name") or ""), arguments)
    if method in {"resources/list", "prompts/list"}:
        return {"resources": []} if method == "resources/list" else {"prompts": []}
    if method in {"logging/setLevel", "shutdown"}:
        return {}
    raise NotImplementedError(f"unsupported MCP method: {method}")
