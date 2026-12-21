# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The review gate: a fresh session waits for a human before Arbor executes anything.

A human's decision: on by default, everywhere; in Arbor at
the session's start, before cmd_init. The driver runs on the "@host" fakes of
test_component_mode.py: nothing starts a GPU server, an agent or docker. The human is a
fake sleep that decides on the gate's first poll.
"""

from __future__ import annotations

import json
import time
import types
from pathlib import Path

import pytest
import yaml

from arbor import component, driver
from arbor.cli import review
from arbor.state import CampaignState
from arbor.tests.test_component_mode import BLOCK, SERVE_PACK, _exit, _fake_iterations, _world


@pytest.fixture
def gate_on(monkeypatch):
    monkeypatch.setenv(review.ENV, "1")


def _human(monkeypatch, session: Path, decide):
    """The gate's sleep calls ``decide(session)`` once, as a human acting while it waits.

    Only the gate's: arbor/cli/review.py's ``time`` becomes a copy whose sleep is this one. Patching ``time.sleep`` itself
    counted every sleep in the process, subprocess's among them: its wait for a git child with a timeout sleeps in a
    loop, which a sleep returning at once turns into a spin, so under load the count passed 50 with the decision long
    seen (three failures in one full run on a loaded laptop)."""
    calls = {"n": 0}

    def sleep(_s):
        calls["n"] += 1
        if calls["n"] == 1:
            decide(session)
        elif calls["n"] > 50:
            raise AssertionError("the gate never saw the human's decision")
    gate_time = types.ModuleType("time")
    gate_time.__dict__.update(vars(time))
    gate_time.sleep = sleep
    monkeypatch.setattr(review, "time", gate_time)
    return calls


def _run(cfg, *args) -> int:
    return driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "1", *args])


# ── the switch ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cli,env,config,on", [
    (None, None, {}, True),                          # on by default
    (None, None, {"review_gate": False}, False),
    (None, "0", {}, False),
    (None, "1", {"review_gate": False}, True),       # the environment wins over the config
    (False, "1", {}, False),                         # the flag wins over both
    (True, "0", {"review_gate": False}, True),
    (None, None, {"review_gate": "off"}, False),
])
def test_the_switch(cli, env, config, on):
    environ = {} if env is None else {review.ENV: env}
    assert review.enabled(config, cli, environ) is on


# ── the gate in the driver ────────────────────────────────────────────────────

def test_a_fresh_session_waits_and_runs_nothing_until_approved(tmp_path, monkeypatch, gate_on):
    cfg, _, session, _ = _world(tmp_path)
    seen = {}

    def decide(s):
        # While waiting: the request is written and nothing has run.
        seen["review"] = review.load(s)
        seen["session_json"] = (s / "session.json").exists()
        seen["doc"] = (s / review.REVIEW_DOC).read_text()
        assert review.approve(s, note="looks right", by="tester") == []
    _human(monkeypatch, session, decide)
    ran: list = []
    _fake_iterations(monkeypatch, ran)

    assert _run(cfg) == 0
    assert seen["review"]["status"] == review.PENDING
    assert seen["session_json"] is False
    assert "Review before Arbor runs" in seen["doc"] and "approve" in seen["doc"]
    assert ran == [1]
    state = CampaignState.load(session / "session.json")
    assert state.review["by"] == "tester" and state.review["note"] == "looks right"


def test_an_edit_made_during_the_review_is_what_runs(tmp_path, monkeypatch, gate_on):
    cfg, root, session, _ = _world(tmp_path)
    pack_yaml = root / "packs" / "serve-pack" / "pack.yaml"

    def decide(s):
        edited = dict(SERVE_PACK, objective=dict(SERVE_PACK["objective"], metric="tput2"))
        pack_yaml.write_text(yaml.dump(edited))
        assert review.approve(s, by="tester") == []
    _human(monkeypatch, session, decide)
    _fake_iterations(monkeypatch, [])

    assert _run(cfg) == 0
    state = CampaignState.load(session / "session.json")
    assert state.metric_name == "tput2"                  # cmd_init ran on the reloaded pack
    assert str(pack_yaml) in state.review["changed"]


def test_an_approval_of_a_broken_campaign_is_refused_and_stays_pending(tmp_path, gate_on):
    cfg, root, session, _ = _world(tmp_path)
    campaign = driver.load_campaign(str(cfg), str(root))
    review.request(campaign, str(cfg), str(root), session)
    (root / "packs" / "serve-pack" / "validator" / "bench.sh").unlink()   # component mode checks it
    found = review.approve(session, by="tester")
    assert found and review.status(session) == review.PENDING


def test_a_rejection_ends_the_run_before_anything_ran(tmp_path, monkeypatch, gate_on):
    cfg, _, session, _ = _world(tmp_path)
    _human(monkeypatch, session, lambda s: review.reject(s, note="wrong target", by="tester"))
    ran: list = []
    _fake_iterations(monkeypatch, ran)

    assert _run(cfg) == 0
    assert ran == [] and not (session / "session.json").exists()
    record = _exit(session)
    assert record["reason"] == "review_rejected"
    assert "wrong target" in record["detail"]


def test_stop_while_waiting_exits_cleanly(tmp_path, monkeypatch, gate_on):
    cfg, _, session, _ = _world(tmp_path)
    _human(monkeypatch, session, lambda s: (s / "STOP").write_text(""))
    assert _run(cfg) == 0
    assert _exit(session)["reason"] == "done"
    assert "STOP" in _exit(session)["detail"]


def test_a_deadline_reached_while_waiting_says_so(tmp_path, monkeypatch, gate_on):
    # Within the margin from the start: the gate gives up at its first check.
    cfg, _, session, _ = _world(tmp_path, component={"host": "mb-test", "seconds": 60})
    _human(monkeypatch, session, lambda s: None)
    assert _run(cfg) == 0
    assert _exit(session)["reason"] == "deadline"
    assert "awaiting review" in _exit(session)["detail"]


def test_the_heartbeat_says_review_while_waiting(tmp_path, monkeypatch, gate_on):
    cfg, _, session, _ = _world(tmp_path)

    def decide(s):
        beat = json.loads((s / component.HEARTBEAT_FILE).read_text())
        assert beat.get("phase") == "review"
        review.approve(s, by="tester")
    _human(monkeypatch, session, decide)
    _fake_iterations(monkeypatch, [])
    assert _run(cfg) == 0


def test_standalone_waits_too(tmp_path, monkeypatch, gate_on):
    cfg, _, session, _ = _world(tmp_path, mode=None, component=None)
    _human(monkeypatch, session, lambda s: review.reject(s, by="tester"))

    def no_init(_ns):
        raise AssertionError("cmd_init ran before the review")
    monkeypatch.setattr("arbor.master.cmd_init", no_init)   # the setup moved to the master
    assert _run(cfg) == 0
    assert review.status(session) == review.REJECTED


def test_a_resumed_session_is_not_gated_again(tmp_path, monkeypatch, gate_on):
    cfg, _, session, _ = _world(tmp_path)
    _human(monkeypatch, session, lambda s: review.approve(s, by="tester"))
    _fake_iterations(monkeypatch, [])
    assert _run(cfg) == 0

    def no_wait(*_a, **_k):
        raise AssertionError("a resumed session waited")
    monkeypatch.setattr(review, "wait", no_wait)
    _fake_iterations(monkeypatch, [])
    assert _run(cfg) == 0                        # session.json exists: straight on


@pytest.mark.parametrize("off,why", [(["--no-review-gate"], "--no-review-gate"),
                                     ([], f"{review.ENV}=0")])
def test_off_runs_at_once_and_says_which_switch(tmp_path, monkeypatch, off, why):
    # [] relies on the suite's ARBOR_REVIEW_GATE=0 (conftest.py).
    cfg, _, session, _ = _world(tmp_path)
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    assert _run(cfg, *off) == 0
    assert ran == [1] and not (session / review.REVIEW_DOC).exists()
    state = CampaignState.load(session / "session.json")
    assert state.review == {"status": review.SKIPPED, "by": why,
                            "decided_at_iso": state.review["decided_at_iso"]}


def test_off_in_the_config_says_so(tmp_path, monkeypatch, gate_on):
    monkeypatch.delenv(review.ENV)
    cfg, _, session, _ = _world(tmp_path, review_gate=False)
    _fake_iterations(monkeypatch, [])
    assert _run(cfg) == 0
    assert CampaignState.load(session / "session.json").review["by"] == "config review_gate=False"


def test_a_host_that_reviews_starts_the_run_at_once(tmp_path, monkeypatch, gate_on):
    # MB pauses after its dossier pass and tells its Arbors so:
    # no Arbor waits while it holds a lease.
    cfg, _, session, _ = _world(tmp_path, component=dict(BLOCK, review="host"))

    def no_wait(*_a, **_k):
        raise AssertionError("an Arbor whose host reviews waited")
    monkeypatch.setattr(review, "wait", no_wait)
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    assert _run(cfg, "--review-gate") == 0          # even the flag does not make it wait
    assert ran == [1]
    assert CampaignState.load(session / "session.json").review["status"] == review.HOST


def test_component_review_takes_host_only():
    assert component.config_errors({"mode": "component",
                                    "component": dict(BLOCK, review="human")}) == [
        "component.review is 'human', not one of host"]


# ── the CLI ───────────────────────────────────────────────────────────────────

def test_the_record_is_the_contracts_in_every_status_and_the_client_reads_it(tmp_path):
    """``arbor.host`` 2.35: review.json carries its schema id and the Arbor that wrote it, validates against its
    schema as each writer leaves it, and the reference client reads it with the document beside it."""
    from arbor import host, interface, version

    def record(session) -> dict:
        doc = review.load(session)
        assert doc["schema"] == interface.SCHEMAS["review"] == review.SCHEMA and doc["arbor"] == version.provenance()
        assert interface.check_record("review", doc) == [], interface.check_record("review", doc)
        return doc

    schema = interface.schema("review")
    assert tuple(schema["properties"]["status"]["enum"]) == host.REVIEW_STATUSES == (
        review.PENDING, review.APPROVED, review.REJECTED, review.HOST, review.SKIPPED)
    assert (host.REVIEW_RECORD, host.REVIEW_DOC) == (review.REVIEW_FILE, review.REVIEW_DOC)

    cfg, root, session, ws = _world(tmp_path)
    assert host.review(session) is None, "before the session reaches its gate there is no review to read"
    campaign = driver.load_campaign(str(cfg), str(root))
    review.request(campaign, str(cfg), str(root), session)
    doc = record(session)
    got = host.review(session)
    assert got.pending and got.status == "pending" and got.document == str(session / review.REVIEW_DOC)
    assert got.requested_at == doc["requested_at_iso"] and got.decided_at is None and got.changed == ()
    text = Path(got.document).read_text()
    assert "\n## The campaign\n" in text and "\n## The plan: what happens before the first iteration\n" in text

    (ws / "serve.py").write_text("x = 5\n")                    # a reviewer's edit, if serve.py is reviewed
    (root / "configs" / "serve.json").write_text((root / "configs" / "serve.json").read_text() + "\n")
    assert review.approve(session, note="looks right", by="tester") == []
    doc = record(session)
    got = host.review(session)
    assert (got.status, got.pending, got.by, got.note) == ("approved", False, "tester", "looks right")
    assert got.decided_at == doc["decided_at_iso"] and list(got.changed) == doc["changed"] and got.changed
    assert set(got.as_dict()) - set(schema["properties"]) == set(host.ADDS["review"])

    other = tmp_path / "other"
    cfg2, root2, session2, _ = _world(other)
    review.request(driver.load_campaign(str(cfg2), str(root2)), str(cfg2), str(root2), session2)
    assert review.reject(session2, note="wrong target", by="tester") == []
    record(session2)
    assert (host.review(session2).status, host.review(session2).pending) == ("rejected", False)

    for how, status in (("host", "host"), ("--no-review-gate", "skipped")):
        place = tmp_path / how.strip("-")
        review.record_bypass(place, how)
        doc = record(place)
        got = host.review(place)
        assert (got.status, got.pending, got.by, got.document) == (status, False, how, None)
        assert got.decided_at == doc["decided_at_iso"] and got.requested_at is None


def test_the_cli_shows_approves_and_refuses_twice(tmp_path, capsys):
    cfg, root, session, _ = _world(tmp_path)
    campaign = driver.load_campaign(str(cfg), str(root))
    review.request(campaign, str(cfg), str(root), session)
    assert review.main(["show", "--session", str(session)]) == 0
    assert "Status: pending" in capsys.readouterr().out
    assert review.main(["approve", "--session", str(session), "--by", "tester", "--note", "ok"]) == 0
    assert review.status(session) == review.APPROVED
    assert review.main(["reject", "--session", str(session)]) == 2      # already decided


@pytest.mark.parametrize("error", [KeyError("getpwuid(): uid not found: 4242"), ImportError("no module named pwd"),
                                   OSError("no login name")])
def test_a_decision_with_no_login_name_takes_the_environments_or_none(monkeypatch, error) -> None:
    """``getpass.getuser`` raises KeyError for a uid with no entry (a container's), ImportError where there is no
    password database, and OSError from Python 3.13 on: each falls back, and a name given is taken as given."""
    def no_name():
        raise error
    monkeypatch.setattr(review.getpass, "getuser", no_name)
    monkeypatch.setenv("USER", "someone")
    assert review._who(None) == "someone" and review._who("a name") == "a name"
    monkeypatch.delenv("USER")
    assert review._who(None) == ""
