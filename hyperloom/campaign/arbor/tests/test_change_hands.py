# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A session changes hands (arbor.host 2.57): between a standalone run and a host's run whose campaign owns its
KEEPs, in either direction, and in no other case; what the start, the journal and ``arbor check`` say of it; and a
standalone session's spent time, written at a run's end too."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from arbor import component, master
from arbor.cli import plan
from arbor.pack.loader import load_campaign
from arbor.tests.test_component_mode import _world

OWNED = {"mode": "component", "component": {"host": "arbor-launcher", "seconds": 3600, "keeps": "campaign"}}
GATED = {"mode": "component", "component": {"host": "mb", "seconds": 3600}}


def _session(tmp_path, mode: str, record: dict | None = None):
    session = tmp_path / "s"
    session.mkdir(parents=True, exist_ok=True)
    (session / "session.json").write_text(json.dumps({"mode": mode}))
    if record is not None:
        (session / component.STATE_FILE).write_text(json.dumps(record))
    return session


@pytest.mark.parametrize("recorded, record, config, may", [
    ("standalone", None, OWNED, True),                       # the launcher takes a standalone session over
    ("standalone", None, GATED, False),                      # a gating host does not
    ("component", {"host": "arbor-launcher", "keeps": "campaign"}, {}, True),      # and back
    ("component", {"host": "arbor-launcher"}, {}, True),      # a launcher's record from before the key
    ("component", {"host": "mb", "keeps": "host"}, {}, False),
    ("component", {"host": "mb"}, {}, False),                 # a gating host's session stays that host's
])
def test_who_may_take_a_session_over(tmp_path, recorded, record, config, may):
    session = _session(tmp_path, recorded, record)
    own = {**config, "session_root": str(session), "docker_container": "box"}
    assert component.may_change_hands(own, session, recorded) is may
    assert component.changing_from(own, session) == (recorded if may else None)
    refused = [r for r in component.refusals(own, session_dir=session) if "keeps its mode" in r]
    assert bool(refused) is not may, refused


def test_a_session_that_stays_in_its_mode_or_is_new_changes_nothing(tmp_path):
    session = _session(tmp_path, "standalone")
    assert component.changing_from({"session_root": str(session)}, session) is None
    assert component.changing_from(OWNED, tmp_path / "none") is None
    assert component.changing_from(OWNED, None) is None


def test_the_component_record_says_who_owns_the_keeps(tmp_path):
    session = tmp_path / "s"
    session.mkdir()
    assert component.resolve_deadline({**OWNED, "session_root": str(session)}, session)["keeps"] == "campaign"
    assert json.loads((session / component.STATE_FILE).read_text())["keeps"] == "campaign"
    other = tmp_path / "t"
    other.mkdir()
    assert component.resolve_deadline({**GATED, "session_root": str(other)}, other)["keeps"] == "host"


def test_the_plan_gives_the_spent_time_and_says_the_session_changes_hands(tmp_path):
    cfg, root, session, _ = _world(tmp_path)
    c = load_campaign(cfg, root)
    c.config["component"] = {"host": "arbor-launcher", "seconds": 3600, "keeps": "campaign"}
    session.mkdir(parents=True, exist_ok=True)
    assert component.spent_s(session) is None, "a new session"
    (session / "session.json").write_text(json.dumps({"mode": "standalone"}))
    (session / component.CLOCK_FILE).write_text(json.dumps({"spent_s": 1500.0, "ts": 1.0}))
    assert component.spent_s(session) == 1500.0 and master._spent(session) == 1500.0
    got = plan.of(c, root, session)
    assert got["bounds"]["spent_s"] == 1500.0 and got["bounds"]["changing_from"] == "standalone"
    said = plan.text(got, str(root))
    assert "The session changes hands" in said and "25 minutes of its time budget" in said
    assert "changing_from" in plan.FIELDS["bounds"] and "spent_s" in plan.FIELDS["bounds"]


def test_a_standalone_runs_spent_time_is_written_at_its_end_too(tmp_path, monkeypatch):
    """Written only at each pass's start, the last pass was missing: 156 s after a run of nearly eight minutes."""
    import time
    session = tmp_path / "s"
    session.mkdir()
    monkeypatch.setattr(master.ending, "_guard", lambda s: None)
    monkeypatch.setattr(master.ending, "end_event", lambda s, rec, budget_s: None)
    monkeypatch.setattr(component, "exit_record", lambda *a, **k: {"code": 0})
    s = SimpleNamespace(session_dir=session, comp=None, start_time=time.time() - 470)
    assert master._ended(s, "done") == 0
    assert 465 <= component.spent_s(session) <= 480
    hosted = tmp_path / "h"
    hosted.mkdir()
    assert master._ended(SimpleNamespace(session_dir=hosted, comp=object(), start_time=time.time() - 470), "done") == 0
    assert component.spent_s(hosted) is None, "a host's run keeps no clock of its own"


def test_the_driver_takes_a_standalone_session_over_and_the_journal_says_so(tmp_path, monkeypatch, capsys):
    import argparse

    from arbor import lifecycle
    from arbor.cli.iterate import cmd_init
    from arbor.state import CampaignState
    from arbor.tests.test_component_mode import _exit, _fake_iterations, _run

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, root, session, _ = _world(tmp_path, component={"host": "arbor-launcher", "seconds": 36000,
                                                       "keeps": "campaign"})
    doc = json.loads(cfg.read_text())
    alone = cfg.with_name("alone.json")                    # the person's own config: the same session, no host
    alone.write_text(json.dumps({k: v for k, v in doc.items() if k not in ("mode", "component")}))
    assert cmd_init(argparse.Namespace(config=str(alone))) == 0
    assert CampaignState.load(session / "session.json").mode == "standalone"

    assert _run(cfg, "--max-iters", "1") == 0, "refused before 2.57: a session keeps its mode"
    assert ran == [1] and _exit(session)["reason"] == "done"
    assert CampaignState.load(session / "session.json").mode == "component"
    assert "This session changes hands: it was last run in standalone mode" in capsys.readouterr().out
    start = lifecycle.last(session, "event", "session_start")
    assert start.get("changed_from") == "standalone" and start["mode"] == "component"
    assert json.loads((session / component.STATE_FILE).read_text())["keeps"] == "campaign"

    # The same command again: the session is the launcher's now, and nothing changes hands.
    assert _run(cfg, "--max-iters", "2") == 0
    assert "changed_from" not in lifecycle.last(session, "event", "session_start")
    # A gating host's config on it is refused, as before.
    gated = cfg.with_name("gated.json")
    gated.write_text(json.dumps({**doc, "component": {"host": "mb", "seconds": 36000}}))
    CampaignState.load(session / "session.json")            # still loads
    (session / "session.json").write_text(json.dumps({**json.loads((session / "session.json").read_text()),
                                                      "mode": "standalone"}))
    assert _run(gated, "--max-iters", "3") == 2


def test_a_standalone_run_that_took_a_hosts_session_over_writes_no_deadline(tmp_path):
    """The host's `component.json` stays in the session; a standalone run's exit record read the old deadline from it."""
    session = tmp_path / "s"
    session.mkdir()
    component.resolve_deadline({**OWNED, "session_root": str(session)}, session)
    assert component.deadline_of(session) is not None
    assert component.exit_record(session, "done", component.Ended(hosted=False))["deadline"] is None
    hosted = component.exit_record(session, "done", component.Ended(hosted=True))
    assert hosted["deadline"] is not None, "a host's run, as before"
