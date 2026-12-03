# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the in-process context-pull MCP tool surface."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer.session.session_paths import failure_evidence_path
from hyperloom.orchestrator.roles import mcp_context_tools as mct
from hyperloom.orchestrator.state.failure_packets import write_failure


def _shared_state():
    """Build a fake SharedState exposing the gaps projection."""
    return SimpleNamespace(to_gaps_summary=lambda max_attempts=0: f"gaps(max_attempts={max_attempts})")


def _provider(shared_state, session_dir=Path("/nonexistent-session"), **readers):
    """Build a ContextProvider whose readers are empty stubs unless overridden."""
    stubs = {
        "session_dir": session_dir,
        "inbox_reader": lambda since_seq: "",
        "recent_outcomes_reader": lambda top_k: "",
        "running_tasks_reader": lambda: "",
        "reference_reader": lambda name: "",
    }
    return mct.ContextProvider(shared_state=shared_state, **{**stubs, **readers})


def test_qualified():
    assert mct.qualified_context_tool_name("get_gaps") == "mcp__inference_optimizer_context__get_gaps"
    with pytest.raises(KeyError):
        mct.qualified_context_tool_name("foo")


def test_runtime_findings_reads_current_best_slot(tmp_path):
    slot = tmp_path / "variant_00_v"
    slot.mkdir()
    (slot / "runtime_findings.json").write_text(
        json.dumps({"framework": "vllm", "log_path": "/s/server.log", "findings": []}), encoding="utf-8"
    )
    state = SimpleNamespace(current_best_measurement={"launch_evidence_path": str(slot / "launch_evidence.json")})
    p = _provider(shared_state=state)

    assert p.runtime_findings() == "runtime findings for /s/server.log [vllm]"
    assert "get_runtime_findings" in mct.CONTEXT_TOOL_NAMES


# ---- _make_handler ----


# ---- build_context_tools_server ----


def _mounted_handlers():
    """The handlers ``build_context_tools_server`` registers with the SDK, by tool name."""
    handlers = {}
    mct.build_context_tools_server(
        SimpleNamespace(
            tool=lambda name, _description, _schema: lambda handler: handlers.setdefault(name, handler),
            create_sdk_mcp_server=lambda _name, _version, tools: tools,
        ),
        _provider(shared_state=_shared_state()),
    )
    return handlers


async def test_get_gaps_returns_the_gaps_ledger_with_attempt_rows():
    """The pushed gaps block carries no attempt rows; the tool asks for five per gap."""
    out = await _mounted_handlers()["get_gaps"]({})
    assert out["content"][0]["text"] == "gaps(max_attempts=5)"


def test_the_mounted_names_and_the_tool_rows_are_one_set():
    """The server mounts ``CONTEXT_TOOL_NAMES``; a row no name mounts would be a tool nothing can call."""
    assert set(mct.CONTEXT_TOOLS) == set(mct.CONTEXT_TOOL_NAMES)


def _failed_variant(session_dir: Path, failure_id: str, task_id: str, **fields) -> None:
    write_failure(session_dir, {"failure_id": failure_id, "task_id": task_id, **fields})
    # Packets are listed by the time they were written; give each its own instant.
    packet = failure_evidence_path(session_dir, failure_id)
    stamp = len(list(packet.parent.iterdir()))
    os.utime(packet, ns=(stamp, stamp))


def test_get_failure_of_an_id_nothing_was_written_as_says_so(tmp_path):
    out = _provider(shared_state=_shared_state(), session_dir=tmp_path).get_failure("fail.t1.abc")
    assert out == "(get_failure: no failure evidence was written as 'fail.t1.abc')"


def test_get_failure_requires_failure_id():
    p = _provider(shared_state=_shared_state())
    out = p.get_failure("")
    assert "required" in out


def test_get_variant_failures_empty(tmp_path):
    out = _provider(shared_state=_shared_state(), session_dir=tmp_path).get_variant_failures()
    assert out == "(no failure entries)"


def test_get_variant_failures_reaches_a_packet_older_than_the_thirty_newest(tmp_path):
    for index in range(35):
        _failed_variant(tmp_path, f"fail.t1.{index:04d}", "t1")
    provider = _provider(shared_state=_shared_state(), session_dir=tmp_path)
    assert len(provider.get_variant_failures(top_k=50).splitlines()) == 35
    assert json.loads(provider.get_failure("fail.t1.0000"))["failure_id"] == "fail.t1.0000"
