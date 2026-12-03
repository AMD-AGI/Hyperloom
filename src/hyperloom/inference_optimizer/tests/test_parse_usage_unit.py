# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for out-of-process token-usage parsers."""

from __future__ import annotations

import json

import pytest

from hyperloom.inference_optimizer.trace import parse_usage as pu


# ---- reasoning_output_tokens ----


def test_reasoning_output_tokens_reads_every_provider_shape():
    """One helper, so the same model bills the same on every call path."""
    # Codex CLI / codex-agent metadata spelling.
    assert pu.reasoning_output_tokens({"reasoning_output_tokens": "2048"}) == 2048
    # OpenAI HTTP shape: nested under completion_tokens_details, as a mapping...
    assert pu.reasoning_output_tokens({"completion_tokens_details": {"reasoning_tokens": 512}}) == 512

    # ...and as an SDK object.
    class _Details:
        reasoning_tokens = 96

    class _Usage:
        completion_tokens = 40
        completion_tokens_details = _Details()

    assert pu.reasoning_output_tokens(_Usage()) == 96


def test_reasoning_output_tokens_absent_is_none():
    """No reasoning concept must stay None, not become 0."""
    assert pu.reasoning_output_tokens(None) is None
    assert pu.reasoning_output_tokens({}) is None
    assert pu.reasoning_output_tokens({"output_tokens": 10}) is None
    assert pu.reasoning_output_tokens({"completion_tokens_details": {}}) is None


# ---- normalize_usage ----


# ---- parse_claude_stream_json_turn_usages ----


def test_parse_turn_usages_collapses_the_content_blocks_of_one_response(tmp_path):
    """One API response streams as one line per content block, sharing a usage."""
    block = (
        '{{"type": "assistant", "message": {{"id": "msg_1", "content": [{{"type": "{kind}"}}], '
        '"usage": {{"input_tokens": 10, "output_tokens": 1, '
        '"cache_creation_input_tokens": 5, "cache_read_input_tokens": 7}}}}}}\n'
    )
    log = tmp_path / "p.log"
    log.write_text(
        block.format(kind="thinking")
        + block.format(kind="text")
        + block.format(kind="tool_use")
        + '{"type": "result", "usage": {"output_tokens": 400}}\n',
        encoding="utf-8",
    )
    usages = pu.parse_claude_stream_json_turn_usages(log)
    assert len(usages) == 1
    assert usages[0]["input_tokens"] == 10
    assert usages[0]["cache_creation_input_tokens"] == 5
    assert usages[0]["cache_read_input_tokens"] == 7
    assert usages[0]["output_tokens"] == 400


def test_parse_turn_usages_prefers_model_usage_over_result_usage(tmp_path):
    """``usage`` omits Task sub-agent output; ``modelUsage`` is what cost uses."""
    log = tmp_path / "p.log"
    log.write_text(
        '{"type": "assistant", "message": {"id": "msg_1", "usage": {"output_tokens": 1}}}\n'
        '{"type": "assistant", "message": {"id": "msg_2", "usage": {"output_tokens": 1}}}\n'
        '{"type": "result", "usage": {"output_tokens": 300}, "modelUsage": {'
        '"claude-opus-4-8": {"outputTokens": 400}, "claude-haiku-4": {"outputTokens": 50}}}\n',
        encoding="utf-8",
    )
    usages = pu.parse_claude_stream_json_turn_usages(log)
    assert [u["output_tokens"] for u in usages] == [None, 450]


def test_parse_turn_usages_defers_to_cumulative_row_without_message_ids(tmp_path):
    """Unidentifiable rows could be duplicates; the caller must use the total."""
    log = tmp_path / "p.log"
    log.write_text(
        '{"type": "assistant", "message": {"usage": {"input_tokens": 10}}}\n'
        '{"type": "assistant", "message": {"usage": {"input_tokens": 10}}}\n'
        '{"type": "result", "usage": {"input_tokens": 10, "output_tokens": 9}}\n',
        encoding="utf-8",
    )
    assert pu.parse_claude_stream_json_turn_usages(log) == []


def test_parse_turn_usages_keeps_per_turn_output_that_reconciles(tmp_path):
    """A CLI reporting true per-response output keeps its finer attribution."""
    log = tmp_path / "p.log"
    log.write_text(
        '{"type": "assistant", "message": {"id": "msg_1", "usage": {"output_tokens": 4}}}\n'
        '{"type": "assistant", "message": {"id": "msg_2", "usage": {"output_tokens": 6}}}\n'
        '{"type": "result", "usage": {"output_tokens": 10}}\n',
        encoding="utf-8",
    )
    usages = pu.parse_claude_stream_json_turn_usages(log)
    assert [u["output_tokens"] for u in usages] == [4, 6]


def test_parse_turn_usages_none_when_no_per_message_usage(tmp_path):
    log = tmp_path / "p.log"
    log.write_text(
        '{"type": "assistant", "message": {"content": [{"type": "text", "text": "hi"}]}}\n'
        '{"type": "result", "usage": {"input_tokens": 5}}\n',
        encoding="utf-8",
    )
    assert pu.parse_claude_stream_json_turn_usages(log) == []


# ---- parse_claude_stream_json_tool_calls ----


def test_parse_tool_calls_extracts_in_order(tmp_path):
    log = tmp_path / "p.log"
    log.write_text(
        '{"type": "assistant", "message": {"content": ['
        '{"type": "text", "text": "thinking"},'
        '{"type": "tool_use", "name": "WebSearch", "input": {"query": "rocm flash attn"}},'
        '{"type": "tool_use", "name": "mcp__recipe_kb__lookup", "input": {"q": "x"}}'
        "]}}\n"
        "garbled\n"
        '{"type": "assistant", "message": {"content": ['
        '{"type": "tool_use", "name": "Read", "input": {"path": "/a/b.py"}}'
        "]}}\n"
        '{"type": "result", "result": "done"}\n',
        encoding="utf-8",
    )
    calls = pu.parse_claude_stream_json_tool_calls(log)
    assert [c["tool"] for c in calls] == [
        "WebSearch",
        "mcp__recipe_kb__lookup",
        "Read",
    ]
    assert calls[0]["query"] == "rocm flash attn"
    assert calls[2]["query"] == "/a/b.py"
    # No recognised query key -> compact JSON fallback.
    assert '"q"' in calls[1]["query"]


# ---- parse_claude_stream_json_usage ----


# ---- parse_claude_stream_json_response ----


def test_parse_claude_response_result_wins(tmp_path):
    log = tmp_path / "p.log"
    log.write_text(
        '{"type": "assistant", "message": {"content": [{"type": "text", "text": "chunk"}]}}\n'
        '{"type": "result", "result": "final answer"}\n',
        encoding="utf-8",
    )
    assert pu.parse_claude_stream_json_response(log) == "final answer"


# ---- parse_codex_jsonl_error ----


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (
            {"type": "turn.failed", "error": {"message": "The requested model is not supported"}},
            "The requested model is not supported",
        ),
        (
            {"type": "error", "message": "401 Unauthorized: invalid API key"},
            "401 Unauthorized: invalid API key",
        ),
        (
            {
                "type": "item.completed",
                "item": {
                    "id": "item_7",
                    "type": "error",
                    "message": "Your account has reached its usage limit",
                },
            },
            "Your account has reached its usage limit",
        ),
    ],
)
def test_parse_codex_error_reads_official_exec_event_shapes(tmp_path, event, expected):
    """Pin all three error shapes from the installed Codex 0.144.4 schema."""
    log = tmp_path / "codex.jsonl"
    log.write_text(json.dumps(event) + "\n", encoding="utf-8")

    assert pu.parse_codex_jsonl_error(log) == expected


def test_parse_codex_error_prefers_turn_failure_over_later_lower_authority_events(tmp_path):
    log = tmp_path / "codex.jsonl"
    events = [
        {
            "type": "item.completed",
            "item": {"id": "item_1", "type": "error", "message": "retrying gateway request"},
        },
        {"type": "error", "message": "gateway request failed"},
        {"type": "turn.failed", "error": {"message": "model access is not permitted"}},
        {"type": "error", "message": "late transport shutdown"},
    ]
    log.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")

    assert pu.parse_codex_jsonl_error(log) == "model access is not permitted"


def test_parse_codex_error_tolerates_sdk_error_wrapper(tmp_path):
    log = tmp_path / "codex.jsonl"
    log.write_text(
        '{"type":"error","error":{"message":"nested gateway timeout"}}\n',
        encoding="utf-8",
    )

    assert pu.parse_codex_jsonl_error(log) == "nested gateway timeout"
