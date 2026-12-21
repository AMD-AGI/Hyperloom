# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``arbor check`` and ``arbor status`` (``arbor.host`` 2.7, arbor/cli/check.py, arbor/cli/status.py): what a start of a config
would meet, said without starting it or touching its session; and where a session is, read from its records."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from arbor import checkpoints, component, interface, lifecycle
from arbor.cli import check, review, status
from arbor.records import inbox
from arbor.tests.test_component_mode import _fake_iterations, _run, _world

REPO = Path(__file__).resolve().parents[2]


def _arbor(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "arbor", *args], cwd=REPO, capture_output=True, text=True, timeout=120)


# ── arbor check ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_check_says_a_start_would_go_and_writes_nothing(tmp_path):
    cfg, _, session, _ = _world(tmp_path)

    doc = check.check(cfg)

    assert (doc["ok"], doc["refused"], doc["waits"], doc["held_by"]) == (True, [], [], None)
    assert (doc["mode"], doc["session"]) == ("component", str(session)) and doc["interface"] == interface.ID
    assert interface.check_record("check", doc) == []
    assert not session.exists(), "a check writes nothing in the session"


def test_check_refuses_what_a_start_refuses_and_leaves_the_last_end(tmp_path, monkeypatch):
    from arbor import driver

    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    cfg, _, session, _ = _world(tmp_path)
    config = json.loads(cfg.read_text())
    config["component"]["deadine"] = 1                                   # a key the block does not have
    cfg.write_text(json.dumps(config))
    session.mkdir(parents=True)
    (session / component.EXIT_RECORD).write_text('{"reason": "done"}')    # the run before

    out = _arbor("check", "--config", str(cfg))

    assert out.returncode == 2 and "a start would be refused" in out.stderr
    doc = json.loads(out.stdout)
    assert not doc["ok"] and any("deadine" in r for r in doc["refused"])
    assert component.read_exit(session) == {"reason": "done"}, "a check never clears the run before"
    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == component.EXIT_REFUSED
    assert json.loads((session / component.REFUSED_RECORD).read_text())["reasons"] == doc["refused"], (
        "what a start refuses, word for word")


def test_check_of_a_config_that_does_not_load(tmp_path):
    doc = check.check(tmp_path / "missing.json")
    assert not doc["ok"] and doc["session"] is None and doc["refused"][0].startswith("the config ")
    assert interface.check_record("check", doc) == []


def test_check_names_what_a_start_waits_for(tmp_path, monkeypatch):
    cfg, _, session, _ = _world(tmp_path)
    monkeypatch.setenv(review.ENV, "1")
    assert check.check(cfg)["waits"] == ["review"], "a new session waits for its review"
    session.mkdir(parents=True)
    (session / "session.json").write_text("{}")
    assert check.check(cfg)["waits"] == [], "a resumed one does not"


def test_check_refuses_skill_conflicts_under_a_host_without_recording_them(tmp_path, monkeypatch):
    from arbor.lifecycle import conflicts
    from arbor.tests.test_conflicts import _driver_world

    cfg, _root, session = _driver_world(tmp_path, monkeypatch)

    doc = check.check(cfg)

    assert not doc["ok"] and doc["refused"][0].startswith("skill conflicts, and no person under a host to decide them")
    assert not (session / conflicts.CONFLICTS_FILE).exists(), "detected, not recorded"


def test_check_and_status_say_a_driver_holds_the_session(tmp_path):
    cfg, _, session, _ = _world(tmp_path)
    session.mkdir(parents=True)
    held: dict = {}
    assert checkpoints.hold_session(session, held) is None
    try:
        doc = check.check(cfg)
        now = status.status(session)
    finally:
        checkpoints.release_session(held)
    assert doc["ok"] and doc["held_by"] and "exits 73" in doc["warnings"][-1]
    assert now["running"] and now["held_by"] == doc["held_by"]
    assert not status.status(session)["running"], "let go"


# ── arbor status ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_status_sums_a_session_up(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    assert _run(cfg, "--max-iters", "2") == 0
    inbox.send(session, inbox.NOTE, {"text": "later"}, envelope=inbox.Envelope(msg_id="n1"))

    now = status.status(session)

    assert interface.check_record("status", now) == []
    assert (now["running"], now["mode"], now["iteration"], now["keeps"]) == (False, "component", 2, 0)
    assert (now["phase"], now["stuck"], now["messages"]) == ("exit", False, ["n1"])
    assert now["end"]["reason"] == "done" and now["end"]["outcome"] == "finished" and now["refused"] is None
    lines = (session / lifecycle.JOURNAL).read_text().splitlines()
    assert now["seq"] == len(lines) == json.loads(lines[-1])["seq"]
    assert isinstance(now["heartbeat_age_s"], float) and isinstance(now["loop_age_s"], float)

    out = _arbor("status", "--session", str(session))
    assert out.returncode == 0 and json.loads(out.stdout)["seq"] == now["seq"]
    assert _arbor("status", "--session", str(tmp_path / "nowhere")).returncode == 2


def test_status_says_stuck(tmp_path):
    session = tmp_path / "s"
    session.mkdir()
    (session / component.HEARTBEAT_FILE).write_text(json.dumps(
        {"phase": "stuck", "iteration": 3, "phase_deadline": time.time() - 5, "epoch": time.time()}))
    assert status.status(session)["stuck"], "the phase watchdog fired"
    (session / component.HEARTBEAT_FILE).write_text(json.dumps(
        {"phase": "bench", "iteration": 3, "phase_deadline": time.time() - 5, "epoch": time.time()}))
    assert not status.status(session)["stuck"], "no driver runs: what it was doing when it ended"


def test_the_contract_lists_the_queries():
    doc = interface.contract()
    assert {"check", "status"} <= set(doc["commands"])
    assert doc["queries"]["check"]["fields"] == check.FIELDS and doc["queries"]["status"]["fields"] == status.FIELDS
    assert set(interface.schema("status")["required"]) - {"schema", "session", "at", "interface", "arbor"} == set(
        status.FIELDS), "each field the schema requires is described, and each described is required"
