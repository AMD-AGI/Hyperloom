# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Liveness, as ``arbor.host`` 2.4 says (arbor/component.py ``Heartbeat``): the heartbeat in both modes, each phase
with its start and deadline and the loop's own time beside the thread's; and the phase watchdog, which ends a run whose
phase ran past its deadline as a crash ends, so that the next start books its iteration NOT MEASURED, saying why."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from arbor import component, interface, master
# The part that holds the heartbeat: a stand-in for a name it reads is set there, not on arbor.component.
from arbor.component_parts import heartbeat as heartbeat_part
from arbor.tests.test_iteration_safety import Turn, run, stub, world
from arbor.tests.test_resume_shared import _rows, _session


def _beat(session: Path) -> dict:
    return json.loads((session / component.HEARTBEAT_FILE).read_text())


def _until(check, seconds: float = 5.0) -> None:
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.02)


# ── the heartbeat ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_each_phase_says_when_it_would_be_stuck(tmp_path):
    hb = component.Heartbeat(tmp_path)              # not started: no thread
    hb.write()
    first = _beat(tmp_path)
    assert first["phase"] == "start" and first["phase_deadline"] is None
    assert first["loop_epoch"] == first["phase_started"]

    hb.mark("bench", 600, iteration=3)
    doc = _beat(tmp_path)
    assert (doc["phase"], doc["iteration"], doc["loop_epoch"]) == ("bench", 3, doc["phase_started"])
    assert doc["phase_deadline"] == pytest.approx(doc["phase_started"] + 600 + component.PHASE_GRACE_S, abs=0.2)
    assert interface.check_record("heartbeat", doc) == []

    hb.mark("between")
    assert _beat(tmp_path)["phase_deadline"] is None, "a phase with no cap is never stuck"
    hb.mark("server", -5)                           # no time left: the grace alone
    late = _beat(tmp_path)
    assert late["phase_deadline"] == pytest.approx(late["phase_started"] + component.PHASE_GRACE_S, abs=0.2)
    assert late["iteration"] == 3, "the iteration stays until the loop says another"


def test_only_the_loop_moves_loop_epoch(tmp_path):
    """The thread says the process lives; a stuck loop leaves ``loop_epoch`` where it was."""
    hb = component.Heartbeat(tmp_path, interval=0.05, watch_s=0.02).start()
    try:
        hb.mark("agent", 60)
        marked = _beat(tmp_path)
        _until(lambda: _beat(tmp_path)["epoch"] != marked["epoch"])
        later = _beat(tmp_path)
    finally:
        hb.stop()
    assert later["epoch"] != marked["epoch"], "the thread wrote"
    assert (later["loop_epoch"], later["phase_started"]) == (marked["loop_epoch"], marked["phase_started"])


# ── the phase watchdog ──────────────────────────────────────────────────────────────────────────────────────────────

def test_the_watchdog_fires_once_past_the_deadline_and_says_which_phase(tmp_path):
    seen: list = []
    hb = component.Heartbeat(tmp_path, on_stuck=seen.append)
    hb.mark("critic", 10, iteration=5)
    deadline = hb.doc["phase_deadline"]

    assert not hb.check(now=deadline), "at the deadline: slow, not stuck"
    assert hb.check(now=deadline + 1)
    assert not hb.check(now=deadline + 2), "once"

    [was] = seen
    assert (was["phase"], was["iteration"], was["phase_deadline"]) == ("critic", 5, deadline)
    doc = _beat(tmp_path)
    assert (doc["phase"], doc["reason"]) == ("stuck", "the critic phase ran past its deadline")
    assert (doc["phase_started"], doc["phase_deadline"]) == (was["phase_started"], deadline), "the stuck phase's"
    assert interface.check_record("heartbeat", doc) == []


def test_the_thread_looks_and_a_phase_that_moves_on_in_time_is_never_stuck(tmp_path, monkeypatch):
    monkeypatch.setattr(heartbeat_part, "PHASE_GRACE_S", 0)
    seen: list = []
    hb = component.Heartbeat(tmp_path, interval=60, watch_s=0.02, on_stuck=seen.append).start()
    try:
        hb.mark("agent", 3600)
        hb.mark("between")                          # no cap: never stuck
        time.sleep(0.2)
        assert seen == []
        hb.mark("bench", 0.05, iteration=2)
        _until(lambda: bool(seen))
    finally:
        hb.stop()
    assert [w["phase"] for w in seen] == ["bench"]


def test_stuck_ends_the_run_as_a_crash_and_leaves_a_note_for_the_booking(tmp_path, monkeypatch):
    exits: list = []
    signalled: list = []
    monkeypatch.setattr(component, "EXIT", exits.append)
    monkeypatch.setattr(component, "STUCK_EXIT_S", 0.05)          # the hard exit, if the first did not end it
    monkeypatch.setattr("arbor.execute.preflight.signal_own_server", signalled.append)
    was = {"phase": "correctness", "iteration": 7, "phase_started": 1000.0, "phase_deadline": 2500.0}

    component.stuck(tmp_path, was)

    assert exits[0] == component.EXIT_STUCK == 70
    assert signalled == [component.server_paths(tmp_path)[0]], "our own server's group, before the exit"
    note = json.loads((tmp_path / "iter_7" / component.STUCK_FILE).read_text())
    assert note["phase"] == "correctness" and note["why"].startswith("the correctness phase ran past its deadline")
    _until(lambda: len(exits) > 1)
    assert exits == [70, 70], "the hard exit fires whatever holds the first"
    row = {e["end"]: e for e in interface.exit_table()}["stuck"]
    assert (row["code"], row["outcome"], row["resumable"], row["record"]) == (70, interface.RESUMABLE, True, None)


def test_the_next_start_books_the_stuck_iteration_and_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(component, "STUCK_EXIT_S", 0.01)
    campaign, session, state_path = _session(tmp_path, claim={"iteration": 3, "claim_class": "B",
                                                               "change": "fuse the norm"})
    component.stuck(session, {"phase": "bench", "iteration": 3, "phase_started": 1000.0, "phase_deadline": 7000.0})

    assert master._book_unfinished(campaign, session, state_path) == 3

    row = _rows(state_path)[-1]
    assert row["iteration"] == 3 and "stuck" in row["reason"] and "bench phase ran past its deadline" in row["reason"]


# ── both modes ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_standalone_run_has_the_heartbeat_a_host_s_run_has(tmp_path, monkeypatch):
    """Each turn on the heartbeat with its cap, standalone's own; the exit at the end; stopped with the command."""
    from arbor.policy import claude_loop

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn()])
    fake = claude_loop._run_claude
    seen: dict = {}

    async def peek(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        seen.setdefault(label, _beat(session))
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", peek)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", peek)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", peek)

    assert run(cfg, 1) == 0

    for label in ("agent", "server", "bench"):
        doc = seen[label]
        cap = component.turn_seconds(json.loads(cfg.read_text()), label)
        assert (doc["phase"], doc["iteration"]) == (label, 1), doc
        assert doc["phase_deadline"] == pytest.approx(doc["phase_started"] + cap + component.PHASE_GRACE_S, abs=0.2)
    end = _beat(session)
    assert (end["phase"], end["reason"], end["phase_deadline"]) == ("exit", "done", None)
    assert interface.check_record("heartbeat", end) == []
    assert component._heartbeat is None, "stopped with the command"
