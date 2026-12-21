# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A host's hand-off time (``component.handoff``): a second time bound beside the deadline. No iteration starts that
would end after the earlier of the two, a phase is cut at it, and a run it stops ends ``handed_off``: the host's next
job continues the campaign. The deadline stays the campaign's own end."""

from __future__ import annotations

import json
import time

import pytest

from arbor import component, interface
from arbor import directions as d
from arbor import master as master_mod
from arbor.tests.test_component_mode import BLOCK, _exit, _walls, _world
from arbor.tests.test_review_gate import _human, _run, gate_on  # noqa: F401 - gate_on is a fixture

HOUR = 3600.0


def test_the_key_is_one_a_host_may_write_and_takes_the_forms_a_deadline_takes(tmp_path):
    assert "handoff" in component.BLOCK_KEYS and component.HANDED_OFF in component.REASONS
    for good in (2_000_000_000, "2000000000", "2033-05-18T03:33:20Z", "2033-05-18T03:33:20+00:00"):
        assert component.config_errors({"mode": "component", "component": {**BLOCK, "handoff": good}}) == [], good
        assert component._handoff({"handoff": good}) == 2_000_000_000
    for bad, said in (("soon", "neither epoch seconds nor ISO 8601"), ("2033-05-18T03:33:20", "has no timezone"),
                      (True, "is not a time")):
        errors = component.config_errors({"mode": "component", "component": {**BLOCK, "handoff": bad}})
        assert len(errors) == 1 and errors[0].startswith("component.handoff: hand-off time ") and said in errors[0]
        assert component._handoff({"handoff": bad}) is None


def test_a_hand_off_time_already_past_is_refused_and_one_after_the_deadline_is_not(tmp_path):
    """A job that must hand over at once would hand off without running, and mis-set jobs would hand off to each
    other for ever: a refusal is never started again."""
    cfg, _, session, _ = _world(tmp_path, component={**BLOCK, "handoff": time.time() - 5})
    refused = component.refusals(json.loads(cfg.read_text()), env={}, session_dir=session)
    assert len(refused) == 1 and "is already past" in refused[0] and refused[0].startswith("component.handoff 20")
    for later in (time.time() + HOUR, time.time() + 1000 * HOUR):       # the second is past the deadline: no error
        cfg, _, session, _ = _world(tmp_path / str(int(later)), component={**BLOCK, "handoff": later})
        assert component.refusals(json.loads(cfg.read_text()), env={}, session_dir=session) == []
    # Rolling the old way stays refused under a host, and now says what a host does instead.
    rolled = component.refusals(json.loads(cfg.read_text()), env={"ARBOR_ROLL": "1"}, session_dir=session)
    assert len(rolled) == 1 and "component.handoff" in rolled[0]


def test_the_hand_off_time_is_each_starts_own_and_the_deadline_stays_the_campaigns(tmp_path):
    session = tmp_path / "s"
    session.mkdir()
    config = {"mode": "component", "component": {"host": "h", "seconds": 10 * HOUR, "handoff": 1000 + 3 * HOUR}}
    rec = component.resolve_deadline(config, session, now=1000.0)
    assert rec["deadline_epoch"] == 1000 + 10 * HOUR and rec["handoff_epoch"] == 1000 + 3 * HOUR
    assert rec["handoff"] == component.iso(1000 + 3 * HOUR)
    assert component.handoff_of(session) == 1000 + 3 * HOUR and component.deadline_of(session) == 1000 + 10 * HOUR
    assert component.bound_of(session) == (1000 + 3 * HOUR, "handoff")
    # A deadline message moves the deadline only.
    component.move_deadline(session, 1000 + 12 * HOUR, by="m1", now=2000.0)
    assert component.handoff_of(session) == 1000 + 3 * HOUR and component.deadline_of(session) == 1000 + 12 * HOUR
    # The next job gives its own time; the campaign's clock still runs from the first start.
    config["component"]["handoff"] = 1000 + 7 * HOUR
    rec = component.resolve_deadline(config, session, now=1000 + 4 * HOUR)
    assert rec["first_start"] == 1000.0 and component.handoff_of(session) == 1000 + 7 * HOUR
    # A start without one has none: the deadline alone binds again.
    del config["component"]["handoff"]
    rec = component.resolve_deadline(config, session, now=1000 + 8 * HOUR)
    assert "handoff_epoch" not in rec and component.handoff_of(session) is None
    assert component.bound_of(session)[1] == "deadline"
    assert component.bound_of(tmp_path) == (None, None) and component.handoff_of(tmp_path) is None


def test_the_earlier_bound_binds_and_a_hand_off_at_or_after_the_deadline_never_does():
    assert component.earlier(100.0, 50.0) == (50.0, "handoff")
    assert component.earlier(100.0, 100.0) == (100.0, "deadline") and component.earlier(100.0, 150.0)[1] == "deadline"
    assert component.earlier(None, 50.0) == (50.0, "handoff")
    assert component.earlier(100.0, None) == (100.0, "deadline") and component.earlier(None, None) == (None, None)


def test_the_gate_holds_the_next_iteration_to_the_earlier_bound_and_names_which_stopped_it(tmp_path):
    now, lessons = 10_000.0, _walls(20)                   # est 23 min
    fits = now + 23 * 60 + component.DEADLINE_MARGIN_S
    far = now + 100 * HOUR
    # The hand-off time binding: the run hands off, and says so.
    assert component.gate(tmp_path, lessons, far, now, start=component.NextStart(handoff=fits))[:2] == (True, None)
    ok, reason, line = component.gate(tmp_path, lessons, far, now, start=component.NextStart(handoff=fits - 1))
    assert (ok, reason) == (False, "handed_off") and "the hand-off time" in line and "deadline" not in line
    early = component.NextStart(handoff=fits - 1)
    assert component.gate(tmp_path, lessons, None, now, start=early)[:2] == (False, "handed_off")
    # The deadline binding, with a hand-off time after it: as before, the hand-off never binds.
    ok, reason, line = component.gate(tmp_path, lessons, fits - 1, now, start=component.NextStart(handoff=far))
    assert (ok, reason) == (False, "deadline") and "(deadline " in line
    assert component.gate(tmp_path, lessons, fits - 1, now, start=early)[:2] == (False, "deadline")
    assert component.gate(tmp_path, lessons, fits, now, start=component.NextStart(handoff=far))[:2] == (True, None)
    # A map with every direction closed: the hand-off is still a hand-off (its update round runs in the next job);
    # `map_exhausted` is for a campaign that is ending.
    doc = d.new_doc()
    doc["directions"] = [{"id": "m-a", "status": "done"}, {"id": "m-b", "status": "killed"}]
    d.save(tmp_path, doc)
    assert component.gate(tmp_path, lessons, far, now, start=early)[:2] == (False, "handed_off")
    late = component.NextStart(handoff=far)
    assert component.gate(tmp_path, lessons, fits - 1, now, start=late)[:2] == (False, "map_exhausted")
    # Neither given: nothing bounds it, as before.
    assert component.gate(tmp_path, lessons, None, now) == (True, None, "no deadline")


def test_a_phase_is_cut_at_the_hand_off_time_and_its_timeout_names_the_bound(tmp_path):
    session = tmp_path / "s"
    session.mkdir()
    config = {"mode": "component", "session_root": str(session),
              "component": {"host": "h", "seconds": 10 * HOUR, "handoff": 1000 + 2 * HOUR}}
    component.resolve_deadline(config, session, now=1000.0)
    margin = component.DEADLINE_MARGIN_S
    # Far from the hand-off: the phase's own cap.
    assert component.phase_seconds(config, "critic", now=1000.0) == 15 * 60
    assert component.bound_name(config, "critic", now=1000.0) is None
    # Close to it: the time left before the hand-off, not before the deadline.
    near = 1000 + 2 * HOUR - 600
    assert component.phase_seconds(config, "agent", now=near) == 600 - margin
    assert component.deadline_bound(config, "agent", now=near), "true for either of the host's bounds"
    assert component.bound_name(config, "agent", now=near) == "handoff"
    # With no hand-off time the deadline bounds, and is named.
    del config["component"]["handoff"]
    component.resolve_deadline(config, session, now=1000.0)
    late = 1000 + 10 * HOUR - 600
    assert component.phase_seconds(config, "agent", now=late) == 600 - margin
    assert component.bound_name(config, "agent", now=late) == "deadline"
    assert component.bound_name({}, "agent") is None, "standalone: no host's bound"

    cut = component.PhaseTimeout("bench", 60, bound="handoff")
    assert cut.by_deadline and cut.bound == "handoff", "a host's time bound cut it: it holds the unmeasured streak"
    old = component.PhaseTimeout("bench", 60, by_deadline=True)
    assert old.by_deadline and old.bound == "deadline"
    own = component.PhaseTimeout("bench", 60)
    assert not own.by_deadline and own.bound is None


def test_a_run_its_hand_off_time_stops_ends_handed_off_as_a_hand_over(tmp_path):
    cfg, _, session, _ = _world(tmp_path, component={**BLOCK, "handoff": time.time() + 20 * 60})
    config = json.loads(cfg.read_text())
    run = component.Run(config, session, heartbeat_s=3600)
    run.start()
    try:
        state = type("S", (), {"lessons": []})()          # nothing measured: an iteration is estimated at an hour
        assert run.may_start(state) is False and run.reason == "handed_off"
        code = run.finish(run.reason)
    finally:
        run.close()
    rec = json.loads((session / component.EXIT_RECORD).read_text())
    end = interface.end_of("handed_off")
    assert (rec["reason"], rec["outcome"], rec["resumable"]) == ("handed_off", "handed_over", False)
    assert code == rec["code"] == end["code"] == 75, "as a rolling job's hand-off exits"
    assert json.loads((session / component.EXIT_FILE).read_text()) == rec, "the host's name: the same record"
    assert interface.check_record("exit", rec) == []
    # Without the key the same run starts its iteration: the deadline is ten hours away.
    cfg, _, session, _ = _world(tmp_path / "plain")
    run = component.Run(json.loads(cfg.read_text()), session, heartbeat_s=3600)
    run.start()
    try:
        assert run.may_start(state) is True and run.reason is None
    finally:
        run.close()


@pytest.mark.parametrize("handoff", [None, 0, ""])
def test_no_hand_off_time_is_no_bound(handoff):
    block = {**BLOCK} if handoff is None else {**BLOCK, "handoff": handoff}
    if handoff in (0, ""):
        return                                            # 0 and "" are times or errors of their own, not "none"
    assert component._handoff(block) is None


# ── the master's places that read the host's time bound ─────────────────────────────────────

def test_the_masters_waits_and_budgets_take_the_earlier_bound(tmp_path):
    session = tmp_path / "s"
    session.mkdir()
    config = {"mode": "component", "component": {"host": "h", "seconds": 10 * HOUR, "handoff": 1000 + 2 * HOUR}}
    component.resolve_deadline(config, session, now=1000.0)
    run = type("Run", (), {"deadline": 1000 + 10 * HOUR})()
    assert master_mod._bound(run, session) == (1000 + 2 * HOUR, "handoff")
    run.deadline = 1000 + HOUR                       # a deadline message moved it before the hand-off time
    assert master_mod._bound(run, session) == (1000 + HOUR, "deadline")
    assert master_mod._bound(run, tmp_path) == (1000 + HOUR, "deadline"), "no hand-off time: the deadline alone"
    assert master_mod._bound(None, tmp_path) == (None, None)


def test_a_review_the_hand_off_time_ends_is_handed_over_not_ended(tmp_path, monkeypatch, gate_on):
    """The deadline ends a campaign that still waits for its review; a job's hand-off time only hands the wait over:
    the host's next job starts the same command, which goes on waiting."""
    cfg, _, session, _ = _world(tmp_path, component={**BLOCK, "handoff": time.time() + 60})   # within the margin
    _human(monkeypatch, session, lambda s: None)
    assert _run(cfg) == interface.end_of("handed_off")["code"] == 75
    rec = _exit(session)
    assert (rec["reason"], rec["outcome"]) == ("handed_off", "handed_over")
    assert "awaiting review" in rec["detail"]
    from arbor.cli import review
    assert review.status(session) == review.PENDING, "nothing was decided: the next job finds it pending"


class _Reached(Exception):
    """The root's accuracy run was started."""


def test_a_root_accuracy_run_with_no_room_before_the_hand_off_is_left_to_the_next_job(tmp_path, monkeypatch, capsys):
    from arbor.measure import accuracy
    session = tmp_path / "s"
    session.mkdir()
    state_path = session / "session.json"
    state = type("State", (), {"policy": type("P", (), {"accuracy_gate": True})(), "iteration": 0})()
    monkeypatch.setattr(master_mod.CampaignState, "load", classmethod(lambda cls, path: state))
    due: list = []
    monkeypatch.setattr(accuracy, "root_skip",
                        lambda config, policy, iteration, left: due.append(left) or "")
    monkeypatch.setattr(accuracy, "measure_root", lambda *a, **k: pytest.fail("measured with no room for it"))
    campaign = type("C", (), {"config": {}})()
    now = time.time()
    config = {"mode": "component", "component": {"host": "h", "seconds": 10 * HOUR, "handoff": now + 10 * 60}}
    component.resolve_deadline(config, session, now=now)
    run = type("Run", (), {"deadline": now + 10 * HOUR})()
    master_mod._root_accuracy(campaign, state_path, run)
    said = capsys.readouterr().out
    assert "Root accuracy: not measured in this job" in said and "the next job measures it" in said
    assert due == [None], "asked only whether it is due at all: no skip for the campaign is decided here"
    # With room before the hand-off, or with no hand-off time, it is measured as before.
    for handoff in (now + 3 * HOUR, None):
        config["component"] = {"host": "h", "seconds": 10 * HOUR, **({"handoff": handoff} if handoff else {})}
        component.resolve_deadline(config, session, now=now)
        monkeypatch.setattr(accuracy, "measure_root", lambda *a, **k: (_ for _ in ()).throw(_Reached()))
        with pytest.raises(_Reached):
            master_mod._root_accuracy(campaign, state_path, run)

