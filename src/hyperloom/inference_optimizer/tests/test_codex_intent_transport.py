# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Codex intent transport: one schema, derived from the intent vocabulary."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.common import codex_session
from hyperloom.common.codex_session import (
    CodexSession,
    CodexSessionResult,
    CodexTurnRequest,
)


def _intent_type_enum(schema: dict[str, Any]) -> list[str]:
    """Pull the ``intent_type`` enum out of a generated envelope schema."""
    return schema["properties"]["intents"]["items"]["properties"]["intent_type"]["enum"]


def _object_nodes(node: Any) -> list[dict[str, Any]]:
    """Every ``{"type": "object"}` subschema in a generated schema, depth first."""
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("type") == "object":
            found.append(node)
        for value in node.values():
            found.extend(_object_nodes(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_object_nodes(item))
    return found


# Drift guard: the enum is the intent vocabulary, never a hand-written literal.


# Provider constraint: OpenAI strict structured outputs.


# The shared transport text.


# End-to-end round trip through the backend with a mocked Codex SDK.


_KERNEL_REQUEST_PAYLOAD = {
    "target_agent": "kernel_agent",
    "kind": "run_optimization",
    "kernel_id": "k001",
    "backend": "forge",
}


def _schema_enforced_reply(intent_type: str, payload: dict[str, Any]) -> str:
    """Render the exact wire shape ``output_schema`` forces the model to emit."""
    return json.dumps({"intents": [{"intent_type": intent_type, "payload": json.dumps(payload)}]})


def _stub_turn(monkeypatch: pytest.MonkeyPatch, result: CodexSessionResult | BaseException) -> dict[str, Any]:
    """Replace the SDK session with a recorder returning ``result``."""
    captured: dict[str, Any] = {}

    async def _start(session: CodexSession) -> None:
        captured["developer_instructions"] = session.developer_instructions

    async def _turn(session: CodexSession, request: CodexTurnRequest) -> CodexSessionResult:
        captured["prompt"] = request.prompt
        captured["timeout_sec"] = request.timeout_sec
        captured["output_schema"] = request.output_schema
        if isinstance(result, BaseException):
            raise result
        return result

    async def _aclose(session: CodexSession) -> None:
        captured["closed"] = True

    monkeypatch.setattr(CodexSession, "start", _start)
    monkeypatch.setattr(CodexSession, "turn", _turn)
    monkeypatch.setattr(CodexSession, "aclose", _aclose)
    return captured


# The session wrapper actually forwards the schema to the SDK.


class _FakeTurnHandle:
    def __init__(self, recorder: dict[str, Any]) -> None:
        self._recorder = recorder

    async def run(self) -> SimpleNamespace:
        return SimpleNamespace(
            final_response=self._recorder["reply"],
            items=(),
            usage=None,
            error=None,
        )

    async def interrupt(self) -> None:
        return None


class _FakeThread:
    id = "thread-fake"

    def __init__(self, recorder: dict[str, Any]) -> None:
        self._recorder = recorder

    async def turn(self, prompt: str, **kwargs: Any) -> _FakeTurnHandle:
        self._recorder["turn_kwargs"] = kwargs
        self._recorder["turn_prompt"] = prompt
        return _FakeTurnHandle(self._recorder)


class _FakeAsyncCodex:
    def __init__(self, recorder: dict[str, Any]) -> None:
        self._recorder = recorder

    async def __aenter__(self) -> "_FakeAsyncCodex":
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    async def thread_start(self, **kwargs: Any) -> _FakeThread:
        self._recorder["thread_kwargs"] = kwargs
        return _FakeThread(self._recorder)


def _fake_sdk(recorder: dict[str, Any]) -> SimpleNamespace:
    """Minimal stand-in for ``openai_codex`` — no child process, no network."""
    return SimpleNamespace(
        ApprovalMode=SimpleNamespace(deny_all="deny_all"),
        Sandbox=SimpleNamespace(full_access="full", read_only="ro", workspace_write="rw"),
        CodexConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        AsyncCodex=lambda _config: _FakeAsyncCodex(recorder),
    )


def test_run_codex_turn_defaults_to_no_output_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing callers (the specialist path) must be unchanged."""
    recorder: dict[str, Any] = {"reply": "done"}
    monkeypatch.setattr(codex_session, "load_codex_sdk", lambda: _fake_sdk(recorder))

    for _key, _value in {
        "OPENAI_API_KEY": "key",
        "OPENAI_BASE_URL": "https://gateway.invalid/v1",
        "HYPERLOOM_CODEX_SANDBOX_MODE": "bypass",
        "HYPERLOOM_RUNTIME_DIR": str(tmp_path / "runtime"),
    }.items():
        monkeypatch.setenv(_key, _value)
    asyncio.run(
        codex_session.run_codex_turn(
            request=codex_session.CodexTurnRequest(prompt="p", timeout_sec=5.0),
            config=codex_session.CodexSessionConfig(
                cwd=tmp_path,
                model="gpt-5.6-sol",
            ),
            developer_instructions="d",
        )
    )

    assert recorder["turn_kwargs"]["output_schema"] is None
