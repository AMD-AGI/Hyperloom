# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the next pass must clear (arbor/master/ ``before_pass``), in its order: STOP, then a pause, then ABORTED.md,
then a retraction conflict; then the iteration limit and the time budget; then a pending round end before the target.
The order is the behaviour: a run with STOP and a pause both asked ends as stopped, not paused, and a host reads the
difference (the exit record's reason). The end-to-end tests reach a few of these orders; this file holds all of them,
on a session of plain files and a stand-in Session."""

from __future__ import annotations

import itertools
import json
import time
from types import SimpleNamespace

import pytest

from arbor import checkpoints, master
from arbor.launcher import rounds
from arbor.records import retraction
from arbor.state import CampaignState

#: The early ladder, in its order: what each leaves as the exit's reason ("done" when the step says nothing).
LADDER = ("STOP", "PAUSE", "ABORTED", "CONFLICT")
REASON = {"STOP": "done", "PAUSE": "paused", "ABORTED": "aborted", "CONFLICT": retraction.CONFLICT_REASON}


def _session(tmp_path, iteration=0, best=None, **kw) -> SimpleNamespace:
    session = tmp_path / "session"
    session.mkdir(exist_ok=True)
    state = CampaignState(iteration=iteration, best_metric=best)
    state.save(session / "session.json")
    return SimpleNamespace(
        session_dir=session,
        state_path=session / "session.json",
        map_set=lambda: None,
        exit_reason="done",
        exit_detail="",
        comp=None,
        fire=lambda *a, **k: None,
        args=SimpleNamespace(max_iters=kw.get("max_iters", 0)),
        start_time=kw.get("start", time.time()),
        clock=kw.get("clock", time.time),
        time_budget=kw.get("budget"),
        campaign=SimpleNamespace(config={}),
        roll=None,
        target=lambda: kw.get("target"),
        direction="max",
        unit="tok/s",
    )


def _ask(session, signal: str) -> None:
    if signal == "STOP":
        (session / "STOP").write_text("stop")
    elif signal == "PAUSE":
        checkpoints.request_pause(session, "lunch")
    elif signal == "ABORTED":
        (session / "ABORTED.md").write_text("# Harness failure\n\nthe bench never ran\n")
    else:
        (session / retraction.CONFLICT_FILE).write_text("KEEP 4 could not be taken back\n")


@pytest.fixture(autouse=True)
def _a_fixed_pack(monkeypatch):
    """The pass's own reloads stand aside: the measurement block (re-read from the pack) and the next kind."""
    monkeypatch.setattr(master.passes, "_reload_measurement", lambda s: None)
    monkeypatch.setattr(master.passes, "_next_kind", lambda s, state: None)


@pytest.mark.parametrize(
    "asked",
    [c for n in range(1, len(LADDER) + 1) for c in itertools.combinations(LADDER, n)],
    ids=lambda c: "+".join(c),
)
def test_the_first_signal_in_the_ladder_ends_the_run_whatever_else_is_asked(tmp_path, asked):
    s = _session(tmp_path)
    for signal in asked:
        _ask(s.session_dir, signal)
    step = master.before_pass(s)
    first = next(sig for sig in LADDER if sig in asked)
    assert step.kind == "exit" and s.exit_reason == REASON[first], f"{asked}: {s.exit_reason}"


def test_a_session_with_nothing_asked_runs_its_next_iteration(tmp_path):
    s = _session(tmp_path, iteration=4)
    step = master.before_pass(s)
    assert (step.kind, step.iteration) == ("run", 5)


def test_the_iteration_limit_ends_the_run_before_the_time_budget(tmp_path):
    s = _session(tmp_path, iteration=3, max_iters=3, budget=10, start=time.time() - 11 * 60)
    assert master.before_pass(s).kind == "exit" and s.exit_detail == "", "the limit, saying nothing more"
    s = _session(tmp_path, iteration=3, max_iters=4, budget=10, start=time.time() - 11 * 60)
    assert master.before_pass(s).kind == "exit" and master.BUDGET_SAID in s.exit_detail


def test_a_budget_is_spent_when_the_time_used_reaches_it(tmp_path):
    """On the session's clock, exactly at the limit: 10 of 10 minutes ends the run; one second short of it runs."""
    now = 1_800_000_000.0
    s = _session(tmp_path, iteration=1, budget=10, start=now - 10 * 60, clock=lambda: now)
    assert master.before_pass(s).kind == "exit" and s.exit_detail == f"{master.BUDGET_SAID} is spent (10 of 10 min)"
    s = _session(tmp_path, iteration=1, budget=10, start=now - 10 * 60 + 1, clock=lambda: now)
    assert master.before_pass(s).kind == "run"


def test_a_budget_with_time_left_runs_and_records_what_was_spent(tmp_path):
    s = _session(tmp_path, iteration=1, budget=60, start=time.time() - 5 * 60)
    assert master.before_pass(s).kind == "run"
    assert master._spent(s.session_dir) >= 299


def test_a_pending_round_end_comes_before_the_target(tmp_path):
    s = _session(tmp_path, iteration=6, best=150.0, target=100.0)
    rounds.request(s.session_dir, CampaignState.load(s.state_path), "target", "reached")
    step = master.before_pass(s)
    assert step.kind == "round_end" and step.iteration == 7


def test_a_target_reached_without_a_round_ab_ends_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rounds, "hook", lambda campaign=None: None)
    s = _session(tmp_path, iteration=6, best=150.0, target=100.0)
    assert master.before_pass(s).kind == "exit"
    s = _session(tmp_path, iteration=6, best=90.0, target=100.0)
    assert master.before_pass(s).kind == "run", "below the target: on"


def test_a_target_reached_with_a_round_ab_opens_the_round_end_instead(tmp_path, monkeypatch):
    monkeypatch.setattr(rounds, "hook", lambda campaign=None: "ab")
    s = _session(tmp_path, iteration=6, best=150.0, target=100.0)
    assert master.before_pass(s).kind == "again"
    assert rounds.pending(s.session_dir)["trigger"] == "target"
    assert json.loads(s.state_path.read_text())["iteration"] == 6, "no iteration was booked"


def test_a_session_s_time_left_is_read_on_its_own_clock(tmp_path):
    """``Session.time_left``: the time budget's end less the session's clock; None with no budget and no host."""
    now = 1_800_000_000.0
    s = master.Session(
        args=SimpleNamespace(max_iters=0),
        held={},
        config_path="c",
        arbor_root="r",
        campaign=None,
        session_dir=tmp_path,
        state_path=tmp_path / "session.json",
        roll=None,
        comp=None,
        start_time=now - 600,
        metric_name="tput",
        config_target=None,
        direction="max",
        time_budget=30,
        unit="tok/s",
        clock=lambda: now,
    )
    assert s.time_left() == 1200.0
    s.time_budget = None
    assert s.time_left() is None
