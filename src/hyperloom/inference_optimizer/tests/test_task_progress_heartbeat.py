# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A long task's heartbeat: reported by the executor, landed on its own row."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from datetime import datetime, timezone

import pytest

from hyperloom.rounds import task_progress
from hyperloom.rounds.task_progress import (
    OutputActivity,
    heartbeat_while_output_flows,
    progress_scope,
    report_progress,
)


def _progress_notes(task) -> list[dict]:
    return [row["progress"] for row in task.history if "progress" in row]


def _iso_ago(seconds: float) -> str:
    """Build the ISO timestamp a task that started ``seconds`` ago would carry."""
    return datetime.fromtimestamp(time.time() - seconds, tz=timezone.utc).isoformat()


# Bound on every wait paced by the heartbeat driver, so a regression that stops the driver fails in seconds instead of
# hanging the suite.
_HEARTBEAT_BACKSTOP_S = 10.0

# Bound on every wait for a worker thread the rollback tests hold a lock in, so a regression that never frees it fails
# instead of hanging the suite.
_ROLLBACK_BACKSTOP_S = 5.0

# How long a cancelled write is given to come back before it is called early.
_RETURNED_EARLY_WINDOW_S = 0.2


async def _await_notes(notes: list[dict], label: str, count: int, *, interval_s: float) -> None:
    """Wait until the driver stamping ``label`` has reported ``count`` notes."""

    async def _reached() -> None:
        while sum(1 for note in notes if note.get("label") == label) < count:
            await asyncio.sleep(interval_s)

    await asyncio.wait_for(_reached(), timeout=_HEARTBEAT_BACKSTOP_S)


async def _await_cancelled(task: asyncio.Task) -> None:
    """Await a cancelled task so the caller can inspect leftover state."""
    try:
        await task
        pytest.fail(f"expected CancelledError; the task ended as {task.exception()!r}")
    except asyncio.CancelledError:
        # Expected: cancel is the success path; the caller asserts leftover state.
        return


@pytest.mark.asyncio
async def test_a_sink_that_raises_is_swallowed_not_propagated(tmp_path, monkeypatch):
    """The reporter is an observability path; it owns its own failures."""

    async def _broken(**_note) -> None:
        raise sqlite3.OperationalError("database is locked")

    with progress_scope(_broken):
        await report_progress(unit="variant")


@pytest.mark.asyncio
async def test_a_long_step_keeps_reporting_while_its_child_talks() -> None:
    """The 55-minute analysis has one await and no completion report to lean on."""
    notes: list[dict] = []

    async def _sink(**note) -> None:
        notes.append(note)

    interval = 0.02
    with progress_scope(_sink):
        async with heartbeat_while_output_flows(
            unit="kernel_tool",
            label="trace_analyze",
            interval_s=interval,
        ) as activity:
            for line in range(1, 4):
                activity.note()
                await _await_notes(notes, "trace_analyze", line, interval_s=interval)

    assert len(notes) == 3
    assert {n["label"] for n in notes} == {"trace_analyze"}
    assert all(n["status"] == "running" for n in notes)
    assert [n["output_lines"] for n in notes] == sorted(n["output_lines"] for n in notes)


@pytest.mark.asyncio
async def test_a_step_whose_child_went_quiet_is_allowed_to_go_stale() -> None:
    """A timer would keep vouching for a wedged process; that is the failure to catch."""
    notes: list[dict] = []

    async def _sink(**note) -> None:
        notes.append(note)

    interval = 0.02
    with progress_scope(_sink):
        async with heartbeat_while_output_flows(
            unit="kernel_tool",
            label="trace_analyze",
            interval_s=interval,
        ) as activity:
            activity.note()
            await _await_notes(notes, "trace_analyze", 1, interval_s=interval)
            async with heartbeat_while_output_flows(label="pacer", interval_s=interval) as pacer:
                for tick in range(1, 4):
                    pacer.note()
                    await _await_notes(notes, "pacer", tick, interval_s=interval)

    assert [note["label"] for note in notes] == ["trace_analyze", "pacer", "pacer", "pacer"]


@pytest.mark.asyncio
async def test_the_driver_stops_with_the_step_it_watches() -> None:
    """A leaked driver task would report a step that already returned."""
    notes: list[dict] = []

    async def _sink(**note) -> None:
        notes.append(note)

    interval = 0.02
    with progress_scope(_sink):
        async with heartbeat_while_output_flows(label="t", interval_s=interval) as activity:
            activity.note()
            await _await_notes(notes, "t", 1, interval_s=interval)
        activity.note()  # the step it belonged to is over; nothing may report this
        async with heartbeat_while_output_flows(label="pacer", interval_s=interval) as pacer:
            for tick in range(1, 4):
                pacer.note()
                await _await_notes(notes, "pacer", tick, interval_s=interval)

    assert [note["label"] for note in notes] == ["t", "pacer", "pacer", "pacer"]


@pytest.mark.asyncio
async def test_teardown_lets_the_note_in_flight_finish_before_giving_up() -> None:
    """A note is a ``tasks`` write; cancelling one mid-write wedges the connection."""
    events: list[str] = []
    writing = asyncio.Event()

    async def _slow_sink(**_note) -> None:
        events.append("begin")
        writing.set()
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            events.append("cancelled")
            raise
        events.append("end")

    interval = 0.01
    with progress_scope(_slow_sink):
        async with heartbeat_while_output_flows(label="t", interval_s=interval) as activity:
            activity.note()
            await asyncio.wait_for(writing.wait(), timeout=_HEARTBEAT_BACKSTOP_S)

    assert events == ["begin", "end"]


@pytest.mark.asyncio
async def test_a_wedged_sink_cannot_hold_the_step_open(monkeypatch) -> None:
    """Cooperative shutdown is bounded: past the grace the driver is cancelled."""
    monkeypatch.setattr(task_progress, "_DRIVER_STOP_GRACE_S", 0.05)
    events: list[str] = []
    entered = asyncio.Event()

    async def _wedged_sink(**_note) -> None:
        entered.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    interval = 0.01

    async def _step() -> None:
        with progress_scope(_wedged_sink):
            async with heartbeat_while_output_flows(label="t", interval_s=interval) as activity:
                activity.note()
                await entered.wait()

    await asyncio.wait_for(_step(), timeout=_HEARTBEAT_BACKSTOP_S)

    await asyncio.sleep(0)
    # The cancellation is the whole claim: a teardown that waited on the sink instead would still be inside the
    # ``async with``, not here.
    assert events == ["cancelled"]


@pytest.mark.asyncio
async def test_a_cancel_landing_in_teardown_still_cancels_the_step() -> None:
    """Suppressing the driver's cancellation used to absorb the caller's too."""
    entered = asyncio.Event()

    async def _slow_to_die_sink(**_note) -> None:
        entered.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)
            raise

    async def _step() -> str:
        with progress_scope(_slow_to_die_sink):
            async with heartbeat_while_output_flows(label="t", interval_s=0.01) as activity:
                activity.note()
                await entered.wait()
        return "finished"

    step = asyncio.create_task(_step())
    await entered.wait()
    await asyncio.sleep(0.02)  # the body has returned; teardown is waiting
    step.cancel()
    await _await_cancelled(step)


def _rollback_gated_on(db, entered: threading.Event, release: threading.Event, monkeypatch) -> None:
    """Make ``db``'s rollback announce itself and then wait for ``release``."""
    real_rollback = db._rollback

    def _gated_rollback() -> None:
        entered.set()
        release.wait(_ROLLBACK_BACKSTOP_S)
        real_rollback()

    monkeypatch.setattr(db, "_rollback", _gated_rollback)


def test_the_tally_is_safe_to_advance_from_reader_threads() -> None:
    """The pump threads write it; the event loop reads it."""
    activity = OutputActivity()
    threads = [threading.Thread(target=lambda: [activity.note() for _ in range(200)]) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert activity.count() == 800
