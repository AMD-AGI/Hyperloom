# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read what a specialist's agent CLI recorded, with the parsers of the CLI that wrote it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from hyperloom_common.llm.llm_config import AGENT_BACKEND_CODEX, AGENT_BACKEND_DEEPSEEK
from hyperloom.inference_optimizer.trace.agent_trace import AgentTrace
from hyperloom.inference_optimizer.trace.parse_dsh_session import parse_dsh_session_trace
from hyperloom.inference_optimizer.trace.parse_usage import (
    parse_claude_stream_json_response,
    parse_claude_stream_json_tool_calls,
    parse_claude_stream_json_turn_usages,
    parse_claude_stream_json_usage,
    parse_codex_jsonl_error,
    parse_codex_jsonl_response,
    parse_codex_jsonl_tool_calls,
    parse_codex_jsonl_turn_usages,
    parse_codex_jsonl_usage,
    recover_claude_session_usage,
)

from hyperloom.agent_runtime.dsh_launch import dsh_home


def harvest_agent_trace(backend: str, workspace: Path, process_log: Path, env: Mapping[str, str]) -> AgentTrace:
    """Read the run's trace with the parsers for the CLI that wrote it.

    ``env`` is the environment the CLI was launched with: it names where the CLI wrote its own session record.

    Cumulative session token usage, the reply text that lands in
    conversations.jsonl, the intel/tool calls, and per-turn usage for
    fine-grained tracing (which falls back to ``usage`` when absent).
    """
    if backend == AGENT_BACKEND_DEEPSEEK:
        return harvest_dsh_trace(workspace)
    if backend == AGENT_BACKEND_CODEX:
        structured_error = parse_codex_jsonl_error(process_log)
        return AgentTrace(
            usage=parse_codex_jsonl_usage(process_log),
            response=parse_codex_jsonl_response(process_log),
            tool_calls=parse_codex_jsonl_tool_calls(process_log),
            turn_usages=parse_codex_jsonl_turn_usages(process_log),
            error=f"codex: {structured_error}" if structured_error else "",
        )
    usage = parse_claude_stream_json_usage(process_log)
    turn_usages = parse_claude_stream_json_turn_usages(process_log)
    recovered = recover_claude_session_usage(process_log, usage, _claude_config_dirs(env))
    if recovered is not None:
        usage, turn_usages = recovered
    return AgentTrace(
        usage=usage,
        response=parse_claude_stream_json_response(process_log),
        tool_calls=parse_claude_stream_json_tool_calls(process_log),
        turn_usages=turn_usages,
    )


def harvest_dsh_trace(workspace: Path) -> AgentTrace:
    """What a finished ``dsh`` run left under its ``DSH_HOME``.

    dsh prints only its final message and reasoning, so the session logs are the record.
    """
    return parse_dsh_session_trace(dsh_home(workspace))


def _claude_config_dirs(env: Mapping[str, str]) -> list[Path]:
    """Where a CLI launched with ``env`` keeps its session records: ``CLAUDE_CONFIG_DIR``, else ``$HOME/.claude``."""
    configured = env.get("CLAUDE_CONFIG_DIR", "").strip()
    if configured:
        return [Path(configured)]
    home = env.get("HOME", "").strip()
    return [Path(home, ".claude")] if home else []
