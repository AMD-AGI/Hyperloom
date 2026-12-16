# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Newline-delimited JSON-RPC transport for the stdio MCP servers.

``knowledge.pr_knowledge.mcp_server`` speaks this wire protocol; only the tool set
behind ``tools/call`` is its own. The request envelope is the shared library's
(``hyperloom_common.mcp_envelope``), so a protocol fix -- an error code, a method
the client starts sending -- lands in one place; the read loop is here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import Awaitable, Callable
from typing import Any

from hyperloom_common.mcp_envelope import InvalidParamsError, dispatch_envelope

__all__ = ["InvalidParamsError", "dispatch_envelope", "serve", "write_error", "write_message"]

log = logging.getLogger(__name__)


def write_message(payload: dict[str, Any]) -> None:
    """Write one newline-delimited JSON-RPC message to stdout."""
    sys.stdout.write(json.dumps(payload, separators=(",", ":"), default=str) + "\n")
    sys.stdout.flush()


def write_error(request_id: Any, code: int, message: str) -> None:
    """Write one JSON-RPC error response."""
    write_message(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }
    )


async def serve(
    dispatch: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]],
) -> None:
    """Serve JSON-RPC requests until stdin closes or an exit notification arrives."""
    while True:
        raw = await asyncio.to_thread(sys.stdin.buffer.readline)
        if not raw:
            return
        try:
            message = json.loads(raw.decode())
        except (UnicodeDecodeError, json.JSONDecodeError):
            write_error(None, -32700, "Parse error")
            continue
        if not isinstance(message, dict):
            write_error(None, -32600, "Invalid Request")
            continue
        method = str(message.get("method") or "")
        request_id = message.get("id")
        if method == "exit":
            return
        if request_id is None:
            continue
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            write_error(request_id, -32602, "params must be an object")
            continue
        try:
            result = await dispatch(method, params)
            write_message({"jsonrpc": "2.0", "id": request_id, "result": result})
        except NotImplementedError as exc:
            write_error(request_id, -32601, str(exc))
        except InvalidParamsError as exc:
            write_error(request_id, -32602, str(exc))
        except Exception as exc:  # outermost JSON-RPC dispatcher: one request becomes a -32603 error
            log.warning("MCP request %s failed: %s", method, exc, exc_info=True)
            write_error(request_id, -32603, f"{type(exc).__name__}: {exc}")
