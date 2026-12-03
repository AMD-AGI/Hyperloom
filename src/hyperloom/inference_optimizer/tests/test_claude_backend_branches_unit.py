# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Branch coverage for ClaudeBackend: SDK import, __post_init__ wiring, option building (resume / context tools / raw
mode), timeout handling, the conversational session capture, and SDK-stream error tolerance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.orchestrator.roles import claude as cl
from hyperloom.orchestrator.roles.base import BackendError

from .conftest import call_emit_intent


# ---- SDK fakes ------------------------------------------------------------
class ToolUseBlock:
    def __init__(self, name, input):
        self.name = name
        self.input = input


class TextBlock:
    def __init__(self, text):
        self.text = text


@dataclass
class _Msg:
    content: list = field(default_factory=list)
    result: str = ""
    usage: dict | None = None
    session_id: str | None = None


_EMIT_INPUT = {"intent_type": "send_message", "payload": {"topic": "t", "body_md": "ok"}}


def _query(messages, *, raise_exc=None):
    """A ``query`` that streams ``messages``, making the ``emit_intent`` call of each one that carries its block."""

    async def _q(*, prompt, options):
        for m in messages:
            if any(isinstance(block, ToolUseBlock) for block in m.content):
                await call_emit_intent(options, _EMIT_INPUT)
            yield m
        if raise_exc is not None:
            raise raise_exc

    return _q


def _backend(claude_sdk, messages=None, **over):
    """A backend on the stand-in SDK, whose ``query`` streams ``messages`` until a test assigns another."""
    claude_sdk.query = _query(messages or [])
    return cl.ClaudeBackend(**over)


def _emit_tool_block():
    return ToolUseBlock(name=cl.EMIT_INTENT_TOOL_QUALIFIED, input=_EMIT_INPUT)


# ---- _import_sdk ----------------------------------------------------------
def test_import_sdk_missing(monkeypatch):
    def _raise(name):
        raise ImportError("nope")

    monkeypatch.setattr(cl.importlib, "import_module", _raise)
    with pytest.raises(BackendError, match="claude-agent-sdk not installed"):
        cl._import_sdk()


def test_import_sdk_incomplete(monkeypatch):
    monkeypatch.setattr(cl.importlib, "import_module", lambda name: SimpleNamespace(query=_query([])))
    with pytest.raises(BackendError, match="missing ClaudeAgentOptions / tool / create_sdk_mcp_server"):
        cl._import_sdk()


# ---- _build_options -------------------------------------------------------
def test_build_options_model_and_system_prompt(claude_sdk):
    b = _backend(claude_sdk, model="claude-x")
    opts = b._build_options(b._option_kwargs(tools=["Read"], system_prompt="sys"), [])
    assert opts.kwargs["model"] == "claude-x"
    assert Path(opts.kwargs["system_prompt"]["path"]).read_text(encoding="utf-8") == "sys"
    assert "resume" not in opts.kwargs


def test_build_options_with_context_tools(claude_sdk, monkeypatch):
    monkeypatch.setattr(cl, "build_context_tools_server", lambda sdk, provider: SimpleNamespace(name="ctx"))
    b = _backend(claude_sdk)
    b.set_context_provider(SimpleNamespace())
    opts = b._build_options(b._option_kwargs(tools=[], system_prompt=None), [])
    allowed = opts.kwargs.get("allowed_tools", [])
    for qn in cl.CONTEXT_TOOL_QUALIFIED_NAMES:
        assert qn in allowed
    assert cl.CONTEXT_MCP_SERVER_NAME in opts.kwargs["mcp_servers"]


# ---- CLI stderr -----------------------------------------------------------
async def test_cli_stderr_lines_go_to_the_debug_log(claude_sdk, caplog):
    """The SDK hands each CLI stderr line to the options' callback instead of the operator console."""

    async def _query_writing_stderr(*, prompt, options):
        options.kwargs["stderr"]("  error line  ")
        options.kwargs["stderr"]("   ")
        yield _Msg(content=[TextBlock("hi")], result="hi")

    b = _backend(claude_sdk)
    claude_sdk.query = _query_writing_stderr
    with caplog.at_level(logging.DEBUG, logger=cl.log.name):
        await b.run("hi")
    stderr_records = [r for r in caplog.records if r.getMessage().startswith("claude CLI stderr")]
    assert [(r.levelno, r.getMessage()) for r in stderr_records] == [(logging.DEBUG, "claude CLI stderr: error line")]


# ---- run(): no intents ----------------------------------------------------
async def test_run_without_intents_returns_an_empty_result(claude_sdk):
    msg = _Msg(content=[TextBlock("just text")], result="hi")
    b = _backend(claude_sdk)
    claude_sdk.query = _query([msg])
    result = await b.run("hi")
    assert result.intents == []
    assert result.raw_text == "hi"


# ---- gateway endpoint identifier -----------------------------------------
def test_gateway_endpoint_drops_url_userinfo(claude_sdk, monkeypatch):
    """The diagnostic is appended to an on-disk trace, and a base URL of the form ``https://user:key@gw/...`` puts the key in netloc."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://user:s3cret@gw.example.com:8443/api/v1")
    assert _backend(claude_sdk)._gateway_endpoint_identifier() == "gw.example.com"


# ---- _invoke_and_collect: error-result-success tolerance ------------------
async def test_invoke_error_result_success_with_intents(claude_sdk):
    msg = _Msg(content=[_emit_tool_block()])
    b = _backend(claude_sdk)
    claude_sdk.query = _query([msg], raise_exc=Exception("error result: success"))
    res = await b.run("hi")
    assert len(res.intents) == 1


async def test_invoke_error_result_success_no_intents(claude_sdk):
    msg = _Msg(content=[TextBlock("hello")])
    b = _backend(claude_sdk)
    claude_sdk.query = _query([msg], raise_exc=Exception("error result: success"))
    res = await b.run("hi")
    assert res.intents == []


async def test_invoke_other_exception_reraises(claude_sdk):
    b = _backend(claude_sdk)
    claude_sdk.query = _query([], raise_exc=RuntimeError("real failure"))
    with pytest.raises(RuntimeError, match="real failure"):
        await b.run("hi")


# ---- per-request context water level -------------------------------------
@dataclass
class _ResultMsg(_Msg):
    num_turns: int = 0


async def test_context_peak_prefers_the_largest_single_request(claude_sdk):
    # Three internal turns, then the terminal cumulative summary.
    stream = [
        _Msg(usage={"input_tokens": 10, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 90}),
        _Msg(usage={"input_tokens": 5, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 45}),
        _Msg(
            content=[TextBlock("done")],
            usage={"input_tokens": 5, "cache_read_input_tokens": 150, "cache_creation_input_tokens": 20},
        ),
        _ResultMsg(
            result="done",
            num_turns=3,
            usage={"input_tokens": 20, "cache_read_input_tokens": 250, "cache_creation_input_tokens": 155},
        ),
    ]
    b = _backend(claude_sdk)
    claude_sdk.query = _query(stream)
    res = await b.run("hi")
    assert res.metadata["context_tokens_peak"] == 175
    # The cumulative counters are still reported verbatim for cost accounting.
    assert res.metadata["cache_read_input_tokens"] == 250


async def test_context_peak_falls_back_to_a_per_turn_estimate(claude_sdk):
    # Only the terminal cumulative usage is available: divide by the turn count.
    stream = [
        _ResultMsg(
            result="done",
            num_turns=4,
            usage={"input_tokens": 0, "cache_read_input_tokens": 300_000, "cache_creation_input_tokens": 100_000},
        ),
    ]
    b = _backend(claude_sdk)
    claude_sdk.query = _query(stream)
    res = await b.run("hi")
    assert res.metadata["context_tokens_peak"] == 100_000


# ---- stop_reason passthrough ---------------------------------------------
@dataclass
class _StopMsg(_Msg):
    stop_reason: str | None = None


async def test_stop_reason_reaches_metadata(claude_sdk):
    """Without it a truncated reply is indistinguishable from a badly formatted one, so the SDK's own stop reason must survive to the caller."""
    stream = [_StopMsg(content=[TextBlock("half a rep")], result="half a rep", stop_reason="max_tokens")]
    b = _backend(claude_sdk)
    claude_sdk.query = _query(stream)
    res = await b.run("hi")
    assert res.metadata["stop_reason"] == "max_tokens"


# ---- mcp_emit_intent: handler + validation branches -----------------------

from hyperloom.orchestrator.roles import mcp_emit_intent as mei
from hyperloom.inference_optimizer.protocol.intent import (
    IntentValidationError,
)


@pytest.mark.parametrize(
    ("tool_input", "error_match"),
    [
        pytest.param(
            {"intent_type": "send_message", "payload": "nope"}, "'payload' must be an object", id="non-dict-payload"
        ),
        pytest.param(["not", "a", "dict"], "must be an object", id="not-an-object"),
        pytest.param(
            {"intent_type": "send_message", "payload": {}, "extra": 1}, "unexpected keys", id="unexpected-keys"
        ),
        pytest.param({"intent_type": "send_message"}, "requires both", id="missing-top-level-key"),
        # send_message requires 'topic'; the message names the field, which is what tells the agent what to fix.
        pytest.param({"intent_type": "send_message", "payload": {}}, "topic", id="missing-required-payload-field"),
    ],
)
def test_validate_emit_intent_input_rejects(tool_input, error_match):
    with pytest.raises(IntentValidationError, match=error_match):
        mei.validate_emit_intent_input(tool_input)
