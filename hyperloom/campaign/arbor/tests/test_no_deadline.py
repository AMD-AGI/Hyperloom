# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A host's run with no deadline, said in so many words (``"deadline": "none"``, arbor.host 2.55): what is still
refused, what the records say, what bounds such a run, and a deadline message giving it one."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from arbor import component, master
from arbor.cli import plan
from arbor.pack.loader import load_campaign, validate_campaign
from arbor.tests.test_component_mode import _world

NONE = {"mode": "component", "component": {"host": "h", "deadline": "none"}}


def test_none_is_said_in_so_many_words_and_a_block_without_a_deadline_is_still_refused(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    c = load_campaign(cfg, root)
    c.config["component"] = {"host": "h", "deadline": "none"}
    assert validate_campaign(c) == [] and component.no_deadline(c.config)
    assert not [r for r in component.refusals(c.config) if "needs a deadline" in r]
    c.config["component"] = {"host": "h", "deadline": "None "}
    assert component.no_deadline(c.config), "as written by a person"
    c.config["component"] = {"host": "h", "deadline": "none", "seconds": 600}
    assert validate_campaign(c) == ['component.deadline is "none" and component.seconds gives one: state one of them']
    c.config["component"] = {"host": "h", "deadline": "none", "seconds": 0}
    assert validate_campaign(c) == [], "seconds 0 is none already"
    c.config["component"] = {"host": "h"}
    assert [r for r in component.refusals(c.config) if "needs a deadline" in r], "a forgotten key is no endless run"
    assert not component.no_deadline({"component": {"deadline": "none"}}), "a standalone run has its time budget"


def test_the_records_say_null_and_nothing_but_a_hand_off_bounds_the_run(tmp_path, capsys, monkeypatch):
    session = tmp_path / "s"
    config = {**NONE, "session_root": str(session), "docker_container": "@host"}
    run = component.Run(config, session)
    monkeypatch.setattr(run, "_start_heartbeat", lambda s: None)
    run.start()
    assert "no deadline (the host says so)" in capsys.readouterr().out
    rec = json.loads((session / component.STATE_FILE).read_text())
    assert rec["deadline_epoch"] is None and rec["deadline"] is None and rec["source"] == "none"
    assert run.deadline is None and component.deadline_of(session) is None
    assert component.bound_of(session) == (None, None)
    assert run.may_start(SimpleNamespace(lessons=[])), "an iteration always fits"
    assert component.last_that_fits([], None) is None, "deadline_near never fires"
    assert component.phase_seconds(config, "agent", session) == 90 * 60, "a phase keeps its cap"
    assert not component.deadline_bound(config, "agent", session)
    assert component.exit_record(session, "done")["deadline"] is None
    # A job's hand-off time still bounds it.
    soon = time.time() + 3600
    run2 = component.Run({**config, "component": {**config["component"], "handoff": soon}}, session)
    monkeypatch.setattr(run2, "_start_heartbeat", lambda s: None)
    run2.start()
    bound, name = component.bound_of(session)
    assert name == component.HANDOFF and abs(bound - soon) < 1
    assert component.phase_seconds({**config, "component": {**config["component"], "handoff": soon}}, "agent",
                                   session) < 3600


def test_the_start_says_what_none_changes_for_a_budget_and_for_a_phase_without_a_cap(tmp_path, capsys,
                                                                                 monkeypatch):
    session = tmp_path / "s"
    block = {"host": "h", "deadline": "none", "phase_minutes": {"agent": -1, "bench": 45}}
    config = {"mode": "component", "component": block, "session_root": str(session),
              "docker_container": "@host"}
    assert component.uncapped_phases(config) == ["agent"]
    run = component.Run(config, session)
    monkeypatch.setattr(run, "_start_heartbeat", lambda s: None)
    run.start(time_budget=90)
    out = capsys.readouterr().out
    assert "time_budget_minutes=90 is ignored: a host's run reads the host's deadline, and this one has none" in out
    assert "WARNING: no cap on the agent phase" in out and "nothing ends such a turn" in out
    assert component.phase_seconds(config, "agent", session) is None, "as a standalone turn with no cap"
    dated = {**config, "component": {**block, "deadline": time.time() + 3600}}
    run = component.Run(dated, tmp_path / "t")
    monkeypatch.setattr(run, "_start_heartbeat", lambda s: None)
    run.start(time_budget=90)
    out = capsys.readouterr().out
    assert "the deadline is the clock" in out and "WARNING: no cap" not in out


def test_a_deadline_message_gives_such_a_run_one_and_it_holds_across_a_restart(tmp_path):
    session = tmp_path / "s"
    session.mkdir()
    config = {**NONE, "session_root": str(session)}
    assert component.resolve_deadline(config, session)["deadline_epoch"] is None
    later = time.time() + 7200
    component.move_deadline(session, later, "m-1")
    assert component.deadline_of(session) == later
    again = component.resolve_deadline(config, session)
    assert again["deadline_epoch"] == later and "message m-1" in again["source"], "a restart keeps the moved one"
    stated = component.resolve_deadline({**config, "component": {"host": "h", "seconds": 600}}, session)
    assert stated["deadline_epoch"] != later, "a config that states a deadline since wins"


def test_a_config_that_says_it_has_no_time_budget_runs_under_arbor_run_too(tmp_path):
    cfg, root, _, _ = _world(tmp_path, mode=None, component=None, time_budget_minutes="None")
    c = load_campaign(cfg, root)
    assert c.config["time_budget_minutes"] is None and validate_campaign(c) == []
    cfg, root, _, _ = _world(tmp_path / "n", mode=None, component=None, time_budget_minutes=90)
    assert load_campaign(cfg, root).config["time_budget_minutes"] == 90


def test_the_plan_says_nothing_bounds_the_run(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    c = load_campaign(cfg, root)
    assert plan._bounds(c)["no_deadline"] is False
    c.config["component"] = {"host": "h", "deadline": "none"}
    bounds = plan._bounds(c)
    assert bounds["deadline"] is None and bounds["no_deadline"] is True
    assert "no_deadline" in plan.FIELDS["bounds"]


def test_a_round_end_that_does_not_fit_the_schedulers_job_hands_over_where_the_host_gives_no_bound(tmp_path,
                                                                                                 monkeypatch):
    monkeypatch.setattr(master.passes, "_round_end", lambda *a, **k: "exit")
    monkeypatch.setattr(component, "bound_of", lambda s: (None, None))
    s = SimpleNamespace(campaign=None, session_dir=tmp_path, state_path=tmp_path / "x", roll=None, comp=object(),
                        exit_reason="done", exit_detail="", fire=lambda *a, **k: None)
    assert master.round_end(s, 2).kind == "exit"
    assert s.exit_reason == component.HANDED_OFF and "this job's own time" in s.exit_detail
