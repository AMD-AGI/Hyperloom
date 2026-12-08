# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the ``reports/trace/trajectory/`` event ledger."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.inference_optimizer.session.session_paths import trajectory_dir
from hyperloom.orchestrator.loop.coordinator import Coordinator, RunOptions
from hyperloom.orchestrator.tests.mock_backend import MockBackend, ScriptedPlan
from hyperloom.inference_optimizer.trace import trajectory_trace as tt


def _rows(session_dir: Path) -> list[dict]:
    return tt.load_events(session_dir)


def test_record_event_is_a_noop_without_a_session_in_scope(tmp_path):
    assert tt.record_event(tt.EVENT_SESSION) is None
    assert not trajectory_dir(tmp_path).exists()


def test_rows_carry_the_closed_schema_and_ambient_keys(tmp_path):
    sd = tmp_path / "SID"
    with tt.trajectory_scope(session_dir=sd, component="coordinator", agent="orchestration", tick=4, phase="EXPLORE"):
        tt.record_event(tt.EVENT_SESSION, attributes={"name": "x", "path": Path("/p")})
        tt.record_event(tt.EVENT_SESSION, task_id="t-1")

    shards = tt.trajectory_shards(sd)
    assert len(shards) == 1
    first, second = _rows(sd)
    assert set(first) == tt._ROW_FIELDS
    assert first["schema_version"] == tt.SCHEMA_VERSION
    assert first["session_id"] == "SID"
    assert (first["component"], first["agent"], first["tick"], first["phase"]) == (
        "coordinator",
        "orchestration",
        4,
        "EXPLORE",
    )
    assert first["attributes"] == {"name": "x", "path": "/p"}
    assert first["status"] == tt.STATUS_POINT
    assert second["task_id"] == "t-1"
    assert first["writer"] == second["writer"] == shards[0].stem
    assert second["seq"] == first["seq"] + 1


def test_unknown_vocabulary_is_rejected(tmp_path):
    with tt.trajectory_scope(session_dir=tmp_path):
        with pytest.raises(tt.TrajectoryRowError):
            tt.record_event("not-an-event")
        with pytest.raises(tt.TrajectoryRowError):
            tt.record_event(tt.EVENT_SESSION, span=tt.EventSpan(status="done"))
        with pytest.raises(tt.TrajectoryRowError):
            tt.record_event(tt.EVENT_SESSION, component="nobody")


def test_phase_and_tick_follow_the_live_source_when_unset(tmp_path):
    live = {"phase": "BASELINE", "tick": 1}
    with tt.trajectory_scope(session_dir=tmp_path, phase_tick_source=lambda: (live["phase"], live["tick"])):
        tt.record_event(tt.EVENT_SESSION)
        live.update(phase="EXPLORE", tick=2)
        tt.record_event(tt.EVENT_SESSION)
        tt.record_event(tt.EVENT_SESSION, tick=9)
    assert [(r["phase"], r["tick"]) for r in _rows(tmp_path)] == [("BASELINE", 1), ("EXPLORE", 2), ("EXPLORE", 9)]


def test_span_pairs_rows_and_parents_its_children(tmp_path):
    with tt.trajectory_scope(session_dir=tmp_path):
        with tt.trajectory_span(tt.EVENT_SESSION, attributes={"name": "outer"}) as span:
            tt.record_event(tt.EVENT_SESSION)
            span.finish(stop_reason="max_ticks")
    started, child, closed = _rows(tmp_path)
    assert (started["status"], closed["status"]) == (tt.STATUS_STARTED, tt.STATUS_COMPLETED)
    assert started["span_id"] == closed["span_id"] == span.span_id
    assert closed["start_ts"] <= started["ts"] <= closed["ts"]
    assert closed["attributes"] == {"stop_reason": "max_ticks"}
    assert child["parent_span_id"] == span.span_id
    assert started["parent_span_id"] is None


def test_span_records_failure_and_cancellation(tmp_path):
    with tt.trajectory_scope(session_dir=tmp_path):
        with pytest.raises(RuntimeError):
            with tt.trajectory_span(tt.EVENT_SESSION):
                raise RuntimeError("boom")
        with pytest.raises(asyncio.CancelledError):
            with tt.trajectory_span(tt.EVENT_SESSION):
                raise asyncio.CancelledError
    closed = [r for r in _rows(tmp_path) if r["status"] in tt.TERMINAL_STATUSES]
    assert [r["status"] for r in closed] == [tt.STATUS_FAILED, tt.STATUS_CANCELLED]
    assert closed[0]["attributes"] == {"error_type": "RuntimeError", "error_message": "boom"}


@pytest.mark.asyncio
async def test_asyncio_tasks_and_threads_inherit_the_scope(tmp_path):
    def _in_thread() -> None:
        tt.record_event(tt.EVENT_SESSION, attributes={"where": "thread"})

    async def _in_task() -> None:
        tt.record_event(tt.EVENT_SESSION, attributes={"where": "task"})

    with tt.trajectory_scope(session_dir=tmp_path, task_id="t-9"):
        await asyncio.create_task(_in_task())
        await asyncio.to_thread(_in_thread)
    rows = _rows(tmp_path)
    assert sorted(r["attributes"]["where"] for r in rows) == ["task", "thread"]
    assert {r["task_id"] for r in rows} == {"t-9"}


def _heartbeat() -> Intent:
    return Intent(type=IntentType.SEND_MESSAGE, payload={"topic": "heartbeat", "body_md": "ok"})


@pytest.mark.asyncio
async def test_coordinator_run_is_one_session_span(session_dir):
    silent = ScriptedPlan(turns=[], default_intent=_heartbeat())
    c = Coordinator(session_dir, backends={"orchestration": MockBackend(silent, name="o")})
    try:
        assert await c.run(options=RunOptions(max_ticks=2)) == "max_ticks"
    finally:
        await c.stop()
    sessions = [r for r in _rows(session_dir) if r["event_type"] == tt.EVENT_SESSION]
    assert [r["status"] for r in sessions] == [tt.STATUS_STARTED, tt.STATUS_COMPLETED]
    assert sessions[1]["attributes"]["stop_reason"] == "max_ticks"
    assert sessions[1]["tick"] == 2
    assert {r["component"] for r in sessions} == {"coordinator"}
