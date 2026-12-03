# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ClaudeBackend + emit_intent MCP server tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from hyperloom.orchestrator.roles import ClaudeBackend
from hyperloom.orchestrator.roles.mcp_emit_intent import (
    EMIT_INTENT_TOOL_QUALIFIED,
    validate_emit_intent_input,
)
from hyperloom.inference_optimizer.protocol.intent import (
    IntentValidationError,
)

from .conftest import sdk_messages


@dataclass
class FakeToolUseBlock:
    name: str
    input: dict[str, Any]

    @classmethod
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)


# Subclass so type(block).__name__ == "ToolUseBlock" (matching ClaudeBackend).
class ToolUseBlock(FakeToolUseBlock):  # type: ignore[misc, valid-type]
    pass


class TextBlock:
    def __init__(self, text: str):
        self.text = text


@dataclass
class FakeAssistantMessage:
    content: list[Any] = field(default_factory=list)


@dataclass
class FakeSystemMessage:
    """Stand-in for the SDK's SystemMessage; the CLI's init frame carries its tool list in ``data``."""

    subtype: str
    data: dict[str, Any] = field(default_factory=dict)


@pytest.mark.parametrize(
    "payload, error_match",
    [
        pytest.param(
            {"intent_type": "objection", "payload": {}},
            "unknown intent_type",
            id="unknown_intent_type",
        ),
        pytest.param(
            {"payload": {"topic": "x"}},
            "requires both",
            id="missing_intent_type",
        ),
        pytest.param(
            {"intent_type": "send_message", "payload": "not_object"},
            "must be an object",
            id="payload_must_be_object",
        ),
        pytest.param(
            {
                "intent_type": "send_message",
                "payload": {"topic": "heartbeat"},
                "extra": "nope",
            },
            "unexpected keys",
            id="unexpected_top_keys",
        ),
        pytest.param(
            {"intent_type": "alert", "payload": {"severity": "high"}},
            "summary",
            id="alert_missing_summary",
        ),
    ],
)
def test_validate_emit_intent_input_rejects_malformed(payload, error_match):
    with pytest.raises(IntentValidationError, match=error_match):
        validate_emit_intent_input(payload)


def _clear_effort_env(monkeypatch):
    for k in (
        "INFERENCE_OPTIMIZER_CLAUDE_EFFORT",
        "INFERENCE_OPTIMIZER_CLAUDE_ORCHESTRATION_EFFORT",
        "INFERENCE_OPTIMIZER_CLAUDE_THINKING",
    ):
        monkeypatch.delenv(k, raising=False)


def test_build_options_effort_defaults_to_medium(claude_sdk, monkeypatch):
    _clear_effort_env(monkeypatch)
    backend = ClaudeBackend(model="m")
    o = backend._build_options(backend._option_kwargs(tools=[], system_prompt="sp"), [])
    assert o.kwargs["effort"] == "medium"
    assert o.kwargs["thinking"] == {"type": "adaptive"}


def test_build_options_runs_the_cli_the_subprocess_specialists_spawn(claude_sdk, monkeypatch, tmp_path):
    """The in-process backend hands the SDK the same CLI ``resolve_claude_executable`` gives subprocesses."""
    recorded = tmp_path / "claude"
    recorded.write_text("#!/bin/sh\n", encoding="utf-8")
    recorded.chmod(0o755)
    monkeypatch.delenv("HYPERLOOM_CLAUDE_CLI_PATH", raising=False)
    monkeypatch.setenv("GEAK_CLAUDE_BIN", str(recorded))
    backend = ClaudeBackend(model="m")
    assert backend._build_options(backend._option_kwargs(tools=[], system_prompt=None), []).kwargs["cli_path"] == str(
        recorded
    )


@pytest.mark.parametrize(
    ("offered_tools", "offered"),
    [
        pytest.param([EMIT_INTENT_TOOL_QUALIFIED, "mcp__other__tool"], True, id="offered"),
        pytest.param(["mcp__other__tool"], False, id="dropped"),
    ],
)
@pytest.mark.asyncio
async def test_mcp_setup_diagnostic_reports_what_the_cli_offered(claude_sdk, offered_tools, offered):
    """Registering emit_intent does not mean the CLI offered it, so the setup snapshot carries the CLI's own account."""
    init = FakeSystemMessage(
        subtype="init",
        data={
            "claude_code_version": "2.1.294",
            "tools": ["Read", *offered_tools],
            "mcp_servers": [{"name": "inference_optimizer", "status": "connected"}],
        },
    )
    claude_sdk.query = sdk_messages([init, FakeAssistantMessage(content=[TextBlock(text="hi")])])
    backend = ClaudeBackend()
    assert backend.get_mcp_setup_diagnostic()["emit_intent"]["offered"] is None
    await backend.run("p")
    setup = backend.get_mcp_setup_diagnostic()
    assert setup["cli_version"] == "2.1.294"
    assert setup["mcp_tools"] == sorted(offered_tools)
    assert setup["mcp_server_status"] == {"inference_optimizer": "connected"}
    assert setup["emit_intent"]["offered"] is offered


@pytest.mark.asyncio
async def test_options_include_the_system_prompt_and_the_backend_turn_cap(claude_sdk):
    captured: dict[str, Any] = {}

    async def q(*, prompt, options):
        captured["options_kwargs"] = options.kwargs
        captured["prompt"] = prompt
        captured["system_prompt_text"] = Path(options.kwargs["system_prompt"]["path"]).read_text(encoding="utf-8")
        return
        yield  # make it a generator

    claude_sdk.query = q
    backend = ClaudeBackend()
    await backend.run("the prompt", system_prompt="sys", tools=["Read"])
    # Claude Code counts the model's own messages as turns, so the cap leaves room for a tool loop.
    assert captured["options_kwargs"]["max_turns"] == backend.max_turns_default == 32
    assert captured["options_kwargs"]["system_prompt"]["type"] == "file"
    assert captured["system_prompt_text"] == "sys"
    assert "Read" in captured["options_kwargs"]["allowed_tools"]
    assert captured["options_kwargs"]["tools"] == ["Read"]
    # Output instructions appended to prompt
    assert "OUTPUT FORMAT" in captured["prompt"]


@pytest.mark.asyncio
async def test_options_includes_mcp_server_when_emit_intent_enabled(claude_sdk):
    captured: dict[str, Any] = {}

    async def q(*, prompt, options):
        captured["options_kwargs"] = options.kwargs
        return
        yield

    def fake_tool(name, desc, schema):
        def deco(handler):
            return ("decorated", handler)

        return deco

    def fake_server(name, version, tools):
        return {"name": name}

    claude_sdk.query = q
    claude_sdk.tool = fake_tool
    claude_sdk.create_sdk_mcp_server = fake_server
    backend = ClaudeBackend()
    assert backend.get_mcp_setup_diagnostic()["allowed_tools"] == []
    assert backend.get_mcp_setup_diagnostic()["mcp_servers"] == []
    await backend.run("p", tools=["Read", "emit_intent", "get_failure"])
    kw = captured["options_kwargs"]
    setup = backend.get_mcp_setup_diagnostic()
    assert setup["allowed_tools"] == kw["allowed_tools"]
    assert setup["mcp_servers"] == sorted(kw["mcp_servers"])
    assert "mcp_servers" in kw
    assert "inference_optimizer" in kw["mcp_servers"]
    # emit_intent qualified tool name auto-added to allowed_tools
    assert EMIT_INTENT_TOOL_QUALIFIED in kw["allowed_tools"]
    assert kw["tools"] == ["Read"]
