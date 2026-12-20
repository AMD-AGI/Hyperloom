# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How a run ends, as ``arbor.host`` 2.3 says (arbor/interface.py): the exit record in both modes, with its exit table's
code, outcome and resumable; ``end`` after it, once for every start that fired ``session_start``; a refusal that clears
the run before it; a worker's pause that stops ``--split processes``, and a worker whose model could not be reached
that stops it too, until a restart resumes; and a trigger skill on ``end`` that runs at the campaign's end only."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import checkpoints, component, driver, interface, lifecycle, master, roles, triggers
from arbor.tests.test_iteration_safety import Turn, run, stub, world


def _journal(session: Path) -> list[dict]:
    return [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()]


def _ends(session: Path) -> list[dict]:
    return [e for e in _journal(session) if e.get("kind") == "event" and e["name"] == "end"]


def _fields(doc: dict) -> dict:
    return {k: doc.get(k) for k in ("reason", "code", "outcome", "resumable")}


# ── the record, then end ─────────────────────────────────────────────────────────────────────────────────────────────

def test_a_standalone_run_writes_its_exit_record_and_then_fires_end(tmp_path, monkeypatch):
    """A standalone run writes exit.json, as a host's does, and no component_exit.json; ``end`` fires after it, with
    its fields, so an ``end`` callback (the KB export) reads the record of the run it was called for."""
    cfg, session, ws = world(tmp_path)
    config = json.loads(cfg.read_text())
    config["callbacks"] = {"end": [["notify-end"]]}
    cfg.write_text(json.dumps(config))
    seen: list = []
    monkeypatch.setattr(triggers, "SPAWN", lambda argv, **kw: seen.append((argv, component.read_exit(session),
                                                                           json.loads(kw["env"]["ARBOR_EVENT_JSON"]))))
    stub(monkeypatch, ws, session, [Turn(), Turn()])

    assert run(cfg, 2) == 0

    rec = component.read_exit(session)
    assert _fields(rec) == {"reason": "done", "code": 0, "outcome": "finished", "resumable": False}
    assert rec["deadline"] is None and interface.check_record("exit", rec) == []
    assert not (session / component.EXIT_FILE).exists(), "the host's name is a host's alone"
    [(argv, at_call, entry)] = seen
    assert argv == ["notify-end"] and at_call == rec, "the callback starts after the record is written"
    assert _fields(entry) == _fields(rec) and interface.campaign_ended(entry)
    assert [e["name"] for e in _journal(session) if e.get("kind") == "event"][-1] == "end"


def test_a_run_that_ends_before_its_session_starts_writes_its_record_and_fires_no_end(tmp_path):
    """The review gate or a skill conflict that ends a run before ``session_start``: its record, in both modes, and
    no ``end``, which pairs with ``session_start``."""
    session = tmp_path / "s"
    session.mkdir()
    assert master._early_end(None, session, "review_rejected", "not this one") == 0
    rec = component.read_exit(session)
    assert _fields(rec) == {"reason": "review_rejected", "code": 0, "outcome": "finished", "resumable": False}
    assert rec["detail"] == "not this one" and not (session / lifecycle.JOURNAL).exists()


def test_a_rolling_hand_off_writes_handed_off_and_fires_end_with_no_time_for_a_blocking_skill(tmp_path):
    """The successor job waits a minute for the session lock: the hand-off's ``end`` holds nothing up."""
    session = tmp_path / "s"
    session.mkdir()
    fired: list = []
    s = SimpleNamespace(session_dir=session, state_path=session / "session.json",
                        fire=lambda event, at=None, budget_s=None, **kw: fired.append((event, budget_s, kw)))

    assert master.handed_off(s, 75) == 75

    rec = component.read_exit(session)
    assert _fields(rec) == {"reason": "handed_off", "code": 75, "outcome": "handed_over", "resumable": False}
    assert interface.check_record("exit", rec) == []
    [(event, budget, kw)] = fired
    assert (event, budget) == ("end", 0) and _fields(kw) == _fields(rec) and not interface.campaign_ended(kw)
    # A host's run ends handed_off too, since arbor.host 2.41: its host's hand-off time stopped the next iteration.
    # The record is the same, written under the host's name as well.
    hosted = component.exit_record(session, "handed_off")
    assert _fields(hosted) == _fields(rec) and interface.check_record("exit", hosted) == []
    assert component._read_json(session / component.EXIT_FILE) == hosted


def test_a_sigterm_after_the_record_leaves_it_standing(tmp_path):
    """``end`` fires while the heartbeat still beats and SIGTERM is still handled. A SIGTERM then changes nothing the
    host reads: the run has ended, and its record stands."""
    from arbor.tests.test_component_mode import _world

    cfg, _, session, _ = _world(tmp_path)
    r = component.Run(json.loads(cfg.read_text()), session)
    r.exit_after = None
    r.start()
    during: list = []

    def end(rec):
        during.append(component._heartbeat is r.heartbeat)
        r._on_sigterm(15, None)                 # neither Terminated nor a new record
        during.append(component.read_exit(session)["reason"])

    assert r.finish("done", "STOP", then=end) == 0
    assert during == [True, "done"]
    assert json.loads((session / component.EXIT_FILE).read_text()) == component.read_exit(session)
    assert component._heartbeat is None, "closed once end has fired"


# ── a refusal ───────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("hosted", [False, True])
def test_a_refused_start_clears_the_record_of_the_run_before_it(tmp_path, monkeypatch, hosted):
    cfg, session, _ws = world(tmp_path, component_mode=hosted)
    session.mkdir(parents=True)
    for name in (component.EXIT_RECORD, component.EXIT_FILE):
        (session / name).write_text('{"reason": "done"}')        # the run before
    config = json.loads(cfg.read_text())
    config["callbacks"] = {"kept": ["notify"]}                    # no such event: refused
    cfg.write_text(json.dumps(config))
    monkeypatch.delenv("ARBOR_ROLL", raising=False)

    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == component.EXIT_REFUSED

    assert component.read_exit(session) is None and not (session / component.EXIT_FILE).exists()
    refused = json.loads((session / component.REFUSED_RECORD).read_text())
    assert "unknown event 'kept'" in " ".join(refused["reasons"]) and interface.check_record("refused", refused) == []
    assert (session / component.REFUSED_FILE).exists() == hosted, "the host's name, under a host"


# ── --split processes ───────────────────────────────────────────────────────────────────────────────────────────────

def _split_world(tmp_path, monkeypatch, before_worker=None):
    """test_roles' mapping campaign, ``arbor run --split processes`` running each command in this process;
    ``before_worker(session)`` runs before each worker. (config, session, the commands run, the iterations run)"""
    from arbor.tests.test_roles import _mapping_world

    ran: list = []
    cfg, session = _mapping_world(tmp_path, monkeypatch, ran)
    monkeypatch.setattr("arbor.policy.claude_loop._stop_server", lambda *a, **k: None)
    calls: list = []

    def in_process(cmd: list[str]) -> int:
        calls.append(cmd[3])
        if cmd[3] == "worker" and before_worker:
            before_worker(session)
        return {"master": driver.main_master, "worker": driver.main_worker}[cmd[3]](cmd[4:])

    monkeypatch.setattr(driver, "_call", in_process)
    monkeypatch.setattr(driver, "_stopping", [])
    return cfg, session, calls, ran


def test_a_worker_that_pauses_exits_76_and_the_split_run_stops_there(tmp_path, monkeypatch):
    """A worker's pause once exited 0, and the split run went on into the master, which carried on: the pause was
    lost. It exits 76 now, as ``arbor run`` does."""
    from arbor.tests.test_roles import RUN

    cfg, session, calls, _ran = _split_world(tmp_path, monkeypatch, lambda s: checkpoints.request_pause(s, "lunch"))

    assert driver.main(["--config", str(cfg), "--split", "processes", *RUN]) == checkpoints.EXIT_PAUSED

    assert calls == ["master", "worker"]
    told = roles.load(session, roles.EXIT_FILE)
    assert (told["side"], told["outcome"], told["reason"]) == ("worker", roles.REPORTED, "paused")
    assert _fields(component.read_exit(session)) == {"reason": "paused", "code": 76, "outcome": "paused",
                                                     "resumable": True}
    assert [e["outcome"] for e in _ends(session)] == ["handed_over", "paused"], "an end per command"


def test_a_worker_whose_model_was_unreachable_stops_the_split_run_until_a_restart_resumes_it(tmp_path, monkeypatch,
                                                                                               capsys):
    """Standalone, ``unreachable`` exits 0 and its record says resumable: the split run stops there, as a host's does
    on its exit 3, instead of going on into the master while the model is away. Started again, the run resumes."""
    from arbor.tests.test_roles import RUN

    cfg, session, calls, ran = _split_world(tmp_path, monkeypatch)
    real = driver.run_iteration

    def away_once(config_path, arbor_root, session_dir, iteration):
        out = real(config_path, arbor_root, session_dir, iteration)
        if iteration == 3 and not list(Path(session_dir).glob("ABORTED-unreachable-*.md")):
            (Path(session_dir) / "ABORTED.md").write_text(f"{component.UNREACHABLE_HEAD}\n\nno answer\n")
        return out

    monkeypatch.setattr("arbor.driver.run_iteration", away_once)
    split = ["--config", str(cfg), "--split", "processes", *RUN]

    assert driver.main(split) == 0
    assert calls == ["master", "worker"] and ran == [1, 2, 3]
    assert _fields(component.read_exit(session)) == {"reason": "unreachable", "code": 0, "outcome": "resumable",
                                                     "resumable": True}

    assert driver.main(split) == 0
    assert "Resumed after the model could not be reached" in capsys.readouterr().out
    assert ran == [1, 2, 3, 4, 5, 6] and list(session.glob("ABORTED-unreachable-*.md"))
    assert roles.load(session, roles.EXIT_FILE)["outcome"] == roles.ENDED
    assert component.read_exit(session)["reason"] == "done"


# ── what reads end ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_trigger_skill_on_end_runs_at_the_campaign_s_end_only(tmp_path, monkeypatch):
    from arbor.tests.test_triggers import _campaign, _Spawn

    session = tmp_path / "session"
    session.mkdir()
    spawn, run_ = _Spawn(), _Spawn()
    monkeypatch.setattr(triggers, "SPAWN", spawn)
    monkeypatch.setattr(triggers, "RUN", run_)
    campaign = _campaign(tmp_path, load=("collector",))

    triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "end", 4, reason="reported",
                  outcome="handed_over")
    assert spawn.calls == []
    skipped = [e for e in _journal(session) if e["kind"] == "trigger"]
    assert [(e["name"], e["status"]) for e in skipped] == [("collector", "skipped")]
    assert "handed_over, not the campaign's" in skipped[0]["reason"]

    for outcome in ("finished", "broken", "needs_person", None):     # None: an end written before 2.3
        triggers.fire(lifecycle.Scene(campaign, session, tmp_path, "/cfg.json"), "end", 5,
                      **({"outcome": outcome} if outcome else {}))
    assert len(spawn.calls) == 4
