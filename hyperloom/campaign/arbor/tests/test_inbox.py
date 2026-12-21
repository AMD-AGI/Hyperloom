# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The inbox, as ``arbor.host`` 2.5 says (arbor/records/inbox.py): a message per file, ``arbor send`` to write one, each
answered by a ``message`` event; a stop and a pause through their aliases at the next boundary; a cancel, an expired
message, a duplicate and a file that is not a message; a host's verdict booked; a host's deadline moved; a note in the
next prompt; the review gate and a skill conflict decided by message while the start waits."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arbor import component, host, interface, lifecycle, master, triggers
from arbor.cli import review
from arbor.lifecycle import conflicts
from arbor.records import inbox
from arbor.state import CampaignState
from arbor.tests.test_component_mode import _exit, _fake_iterations, _run, _world

REPO = Path(__file__).resolve().parents[2]


def _answers(session: Path) -> list[tuple]:
    path = session / lifecycle.JOURNAL
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [(e["id"], e["message"], e["status"]) for e in rows if e.get("name") == inbox.EVENT]


# ── the message ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_send_writes_a_message_atomically_and_refuses_one_that_is_not(tmp_path):
    msg = inbox.send(tmp_path, inbox.NOTE, {"text": "try the fp8 kv cache"}, envelope=inbox.Envelope(sender="mb"))
    [path] = (tmp_path / inbox.INBOX).glob("*.json")
    assert json.loads(path.read_text()) == msg and msg["id"].startswith("note-") and msg["from"] == "mb"
    assert interface.check_record("message", msg) == []
    assert not list((tmp_path / inbox.INBOX).glob(".*")), "no temporary file is left"

    for kind, body, said in [
        ("verdict", {"verdict": "refused"}, "needs `keep`"),
        ("verdict", {"keep": 0, "verdict": "refused"}, "a KEEP number"),
        ("verdict", {"keep": 2, "verdict": "great"}, "confirmed | merged | refused | invalid"),
        ("note", {"text": "  "}, "must be text"),
        ("deadline", {"epoch": "soon"}, "epoch seconds"),
        ("stop", {"why": "x"}, "takes `reason`, not `why`"),
        ("review", {"decision": "maybe"}, "approve | reject"),
        ("shout", None, "is not one of"),
    ]:
        with pytest.raises(ValueError, match=said.replace("|", r"\|")):
            inbox.send(tmp_path, kind, body)
    with pytest.raises(ValueError, match="ISO 8601"):
        inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(expires="tomorrow"))
    with pytest.raises(ValueError, match="never empty"):
        inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id=" "))


def test_arbor_send_writes_one_and_says_what_is_wrong(tmp_path):
    def send(*args):
        return subprocess.run([sys.executable, "-m", "arbor", "send", "--session", str(tmp_path), *args],
                              cwd=REPO, capture_output=True, text=True, timeout=60)

    ok = send("--kind", "verdict", "--body", '{"keep": 1, "verdict": "merged"}', "--from", "mb", "--id", "v1")
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["id"] == "v1" and len(list((tmp_path / inbox.INBOX).glob("*.json"))) == 1
    bad = send("--kind", "note", "--body", '{"txt": 1}')
    assert bad.returncode == 2 and "needs `text`" in bad.stderr
    assert send("--kind", "note", "--body", "{not json").returncode == 2


# ── answers ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_each_message_is_answered_once_and_moved_to_done(tmp_path):
    acted: list = []
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", sender="mb"))
    inbox.send(tmp_path, inbox.NOTE, {"text": "later"}, envelope=inbox.Envelope(msg_id="n1"))

    for _ in range(2):
        inbox.process(tmp_path, {inbox.STOP: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "stops")})

    assert acted == ["s1"], "acted on once"
    assert _answers(tmp_path) == [("s1", "stop", "applied"), ("n1", "note", "pending")], "pending said once"
    assert inbox.done(tmp_path, "s1")["answer"]["status"] == "applied"
    assert [p.name for p in (tmp_path / inbox.INBOX).glob("*.json")][0].endswith("-n1.json"), "the note waits"


def test_a_cancel_withdraws_a_stop_still_in_the_inbox(tmp_path):
    acted: list = []
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1"))
    inbox.send(tmp_path, inbox.CANCEL, {"id": "s1"}, envelope=inbox.Envelope(msg_id="c1"))
    inbox.send(tmp_path, inbox.CANCEL, {"id": "nobody"}, envelope=inbox.Envelope(msg_id="c2"))

    inbox.process(tmp_path, {inbox.STOP: lambda m: acted.append(m) or (inbox.APPLIED, "")})

    assert acted == []
    assert _answers(tmp_path) == [("s1", "stop", "refused"), ("c1", "cancel", "applied"), ("c2", "cancel", "refused")]
    assert inbox.done(tmp_path, "s1")["answer"]["why"] == "withdrawn by c1"


def test_an_expired_message_a_duplicate_and_a_file_that_is_not_one(tmp_path):
    acted: list = []
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="old", expires="2000-01-01T00:00:00Z"))
    inbox.send(tmp_path, inbox.PAUSE, envelope=inbox.Envelope(msg_id="p1"))
    inbox.process(tmp_path, {inbox.PAUSE: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "")})
    inbox.send(tmp_path, inbox.PAUSE, envelope=inbox.Envelope(msg_id="p1"))                       # delivered twice
    (tmp_path / inbox.INBOX / "junk.json").write_text("{nope")

    inbox.process(tmp_path, {inbox.PAUSE: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "")})

    assert acted == ["p1"], "idempotent by id"
    assert _answers(tmp_path) == [("old", "stop", "expired"), ("p1", "pause", "applied"), ("junk", None, "refused"),
                                  ("p1", "pause", "refused")]
    assert (tmp_path / inbox.INBOX / inbox.BAD / "junk.json").exists()
    assert not list((tmp_path / inbox.INBOX).glob("*.json")), "nothing is left to read"


def test_a_message_delivered_twice_in_one_batch_acts_once(tmp_path):
    """At least once: a host that sends again before the first copy was read leaves two files of one id, each named by
    its own time. Both used to be applied in the same pass; the first acts, and the second is refused as its
    duplicate once the first is answered."""
    acted: list = []
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", now=1_800_000_000.0))
    inbox.send(tmp_path, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", now=1_800_000_001.0))
    out = inbox.process(tmp_path, {inbox.STOP: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "")})
    assert acted == ["s1"], "one effect for one id"
    assert [status for _m, status, _why in out] == ["applied", "refused"] and "a duplicate" in out[1][2]
    assert inbox.done(tmp_path, "s1")["answer"]["status"] == "applied", "the record of the id is the one that acted"
    assert len(list((tmp_path / inbox.INBOX / inbox.DONE).glob("s1.duplicate-*.json"))) == 1
    assert not list((tmp_path / inbox.INBOX).glob("*.json")), "nothing is left to read"


def test_two_copies_of_a_message_that_waits_wait_together(tmp_path):
    inbox.send(tmp_path, inbox.PAUSE, envelope=inbox.Envelope(msg_id="p1", now=1_800_000_000.0))
    inbox.send(tmp_path, inbox.PAUSE, envelope=inbox.Envelope(msg_id="p1", now=1_800_000_001.0))
    inbox.process(tmp_path, {})
    assert len(list((tmp_path / inbox.INBOX).glob("*.json"))) == 2 and inbox.done(tmp_path, "p1") is None
    acted: list = []
    out = inbox.process(tmp_path, {inbox.PAUSE: lambda m: acted.append(m["id"]) or (inbox.APPLIED, "")})
    assert acted == ["p1"] and [status for _m, status, _why in out] == ["applied", "refused"]


# ── at a pass boundary ──────────────────────────────────────────────────────────────────────────────────────────────

def test_a_stop_message_ends_the_run_at_the_next_boundary(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    inbox.send(session, inbox.STOP, {"reason": "the host has enough"},
               envelope=inbox.Envelope(msg_id="s1", sender="mb"))

    assert _run(cfg, "--max-iters", "3") == 0

    assert ran == [] and (session / "STOP").read_text().startswith("stop: message s1 from mb")
    rec = _exit(session)
    assert (rec["reason"], rec["detail"]) == ("done", "stop: message s1 from mb: the host has enough")
    assert ("s1", "stop", "applied") in _answers(session)


def test_a_pause_message_pauses_at_the_next_boundary(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    inbox.send(session, inbox.PAUSE, {"reason": "lunch"}, envelope=inbox.Envelope(msg_id="p1"))

    assert _run(cfg, "--max-iters", "3") == 76

    assert ran == [] and _exit(session)["reason"] == "paused" and "message p1: lunch" in _exit(session)["detail"]
    assert ("p1", "pause", "applied") in _answers(session)


def test_a_deadline_message_moves_a_host_s_deadline_and_a_passed_one_ends_the_run(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    inbox.send(session, inbox.DEADLINE, {"epoch": time.time() - 60}, envelope=inbox.Envelope(msg_id="d1", sender="mb"))

    assert _run(cfg, "--max-iters", "3") == 0

    assert ran == [] and _exit(session)["reason"] == "deadline"
    assert ("d1", "deadline", "applied") in _answers(session)
    assert json.loads((session / component.STATE_FILE).read_text())["source"] == "message d1"


def test_a_moved_deadline_holds_across_a_restart_until_the_config_s_own_changes(tmp_path):
    cfg, _, session, _ = _world(tmp_path)
    config = json.loads(cfg.read_text())
    session.mkdir(parents=True)
    first = component.resolve_deadline(config, session, now=1000.0)["deadline_epoch"]

    component.move_deadline(session, first + 3600, "d1")
    assert component.resolve_deadline(config, session, now=2000.0)["deadline_epoch"] == first + 3600, "a restart"
    config["component"]["seconds"] = 999
    assert component.resolve_deadline(config, session, now=3000.0)["deadline_epoch"] == 1999.0, "the config's, new"
    assert master._move_deadline(None, session, {"id": "d2", "body": {"epoch": 5.0}})[0] == inbox.REFUSED


def test_a_verdict_is_booked_as_a_note_the_agent_reads(tmp_path):
    state = CampaignState(iteration=4, metric_name="tok_s")
    state.lessons += [{"iteration": 2, "decision": "KEEP", "change": "fuse the norm"},
                      {"iteration": 3, "decision": "REVERT", "change": "x"},
                      {"iteration": 4, "decision": "KEEP", "change": "fp8 kv cache"}]
    path = tmp_path / "session.json"
    state.save(path)
    before = (state.best_metric, state.null_streak)

    said = master._book_verdict(path, {"id": "v1", "from": "mb", "body": {"keep": 2, "verdict": "refused",
                                                                         "why": "below the host's bar"}})

    assert said == (inbox.APPLIED, "booked: KEEP 2 refused")
    row = CampaignState.load(path).lessons[-1]
    assert row["decision"] == "NOTE" and "KEEP 2 (iteration 4: fp8 kv cache): refused: below the host's bar" in row[
        "change"]
    assert row["host_verdict"] == {"keep": 2, "iteration": 4, "verdict": "refused", "why": "below the host's bar",
                                   "message": "v1", "from": "mb"}
    after = CampaignState.load(path)
    assert (after.best_metric, after.null_streak) == before, "booking only: no counter moves"
    assert master._book_verdict(path, {"id": "v2", "body": {"keep": 3, "verdict": "confirmed"}})[0] == inbox.REFUSED
    # Read again (a stop between its booking and its answer): booked once.
    again = master._book_verdict(path, {"id": "v1", "from": "mb", "body": {"keep": 2, "verdict": "refused"}})
    assert again == (inbox.APPLIED, "booked already: KEEP 2 refused")
    assert sum(1 for r in CampaignState.load(path).lessons if r.get("host_verdict")) == 1


def test_a_note_goes_into_the_next_prompt_then_is_answered_applied(tmp_path, monkeypatch):
    from arbor.policy import claude_loop
    from arbor.tests.test_iteration_safety import Turn, run, stub, world

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn()])
    fake, prompts = claude_loop._run_claude, []

    async def peek(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "agent":
            prompts.append(prompt)
        return await fake(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.measure, "_run_claude", peek)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", peek)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", peek)
    inbox.send(session, inbox.NOTE, {"text": "the host merged the fp8 kv cache already"},
               envelope=inbox.Envelope(msg_id="n1", sender="mb"))

    assert run(cfg, 1) == 0

    assert "## Notes from the host" in prompts[0] and "the host merged the fp8 kv cache already" in prompts[0]
    assert [a for a in _answers(session) if a[0] == "n1"] == [("n1", "note", "pending"), ("n1", "note", "applied")]


# ── while the start waits ───────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("decision,code,ended", [("approve", 0, "done"), ("reject", 0, "review_rejected")])
def test_a_review_message_decides_the_review_gate(tmp_path, monkeypatch, decision, code, ended):
    from arbor.tests.test_review_gate import _human

    monkeypatch.setenv(review.ENV, "1")
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    cfg, _, session, _ = _world(tmp_path)
    _human(monkeypatch, session, lambda s: inbox.send(s, inbox.REVIEW, {"decision": decision, "note": "fine"},
                                                      envelope=inbox.Envelope(msg_id="r1", sender="mb")))

    assert driver_main(cfg) == code

    assert review.load(session)["status"] == {"approve": review.APPROVED, "reject": review.REJECTED}[decision]
    assert review.load(session)["by"] == "mb" and _exit(session)["reason"] == ended
    assert ("r1", "review", "applied") in _answers(session)
    assert bool(ran) == (decision == "approve")


def driver_main(cfg) -> int:
    from arbor import driver
    return driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "1"])


def test_a_conflict_message_decides_a_skill_conflict_while_the_start_waits(tmp_path):
    from arbor.tests.test_conflicts import _campaign, _merger

    campaign = _campaign(tmp_path)
    session = campaign.session_root
    inbox.send(session, inbox.CONFLICT, {"id": "c1", "choice": "pick", "keep": "dossier:discover"},
               envelope=inbox.Envelope(msg_id="k1"))
    inbox.send(session, inbox.CONFLICT, {"id": "c2", "choice": "pick", "keep": "dossier:read"},
               envelope=inbox.Envelope(msg_id="k2"))
    inbox.send(session, inbox.PAUSE,
               envelope=inbox.Envelope(msg_id="p1"))                        # waits for the first pass boundary

    poll = master._while_waiting(campaign, "/cfg.json", tmp_path, session, None)
    polled = conflicts.Gate(run_agent=_merger(), waiting=conflicts.Waiting(on_poll=poll))
    assert conflicts.gate(campaign, tmp_path, session, polled) == ("go", [])

    assert [a for a in _answers(session) if a[0] in ("k1", "k2")] == [("k1", "conflict", "applied"),
                                                                       ("k2", "conflict", "applied")]
    assert ("p1", "pause", "pending") in _answers(session) and inbox.done(session, "p1") is None


# ── the contract ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_contract_lists_the_inbox():
    doc = interface.contract()
    assert list(doc["messages"]["kinds"]) == list(inbox.KINDS)
    assert interface.schema("message")["properties"]["kind"]["enum"] == list(inbox.KINDS)
    assert set(doc["messages"]["answers"]) == {inbox.APPLIED, inbox.REFUSED, inbox.EXPIRED, inbox.PENDING}
    assert inbox.EVENT in triggers.FIRED and "send" in doc["commands"]
    assert any(r["file"] == "inbox/*.json" and r["schema"] == interface.MESSAGE_SCHEMA for r in doc["records"])


def _stopped(tmp_path, cause="agent_failed", by="agent"):
    """A session ABORTED.md ended after three iterations with no measurement."""
    from types import SimpleNamespace
    session = tmp_path / "session"
    session.mkdir()
    state = CampaignState(iteration=7)
    state.invalid_streak = 3
    state.save(session / "session.json")
    (session / "ABORTED.md").write_text("# The agent's turns\n\n" + component.cause_line(cause, by)
                                        + "\n\n3 iterations in a row had no measurement\n")
    return SimpleNamespace(session_dir=session, state_path=session / "session.json")


def test_a_clear_message_sets_the_stop_aside_and_the_rows_say_who_cleared_what(tmp_path):
    s = _stopped(tmp_path)
    with pytest.raises(ValueError, match="a clear message's body needs `reason`"):
        inbox.send(s.session_dir, inbox.CLEAR, {}, envelope=inbox.Envelope(msg_id="c0"))
    with pytest.raises(ValueError, match="what was put right"):
        inbox.send(s.session_dir, inbox.CLEAR, {"reason": "  "}, envelope=inbox.Envelope(msg_id="c0"))
    msg = inbox.send(s.session_dir, inbox.CLEAR, {"reason": "the gateway key was renewed"},
                     envelope=inbox.Envelope(msg_id="c1", sender="ops"))

    status, why = master._clear_by(s, msg)

    assert status == inbox.APPLIED and "the run goes on" in why
    assert not (s.session_dir / "ABORTED.md").exists()
    kept = list(s.session_dir.glob("ABORTED-cleared-*.md"))
    assert len(kept) == 1 and "Cause: agent_failed (agent)" in kept[0].read_text(), "kept, under its time"
    state = CampaignState.load(s.state_path)
    row = state.lessons[-1]
    assert state.invalid_streak == 0 and row["decision"] == "NOTE" and row["iteration"] == 7
    assert row["cleared"] == {"cause": "agent_failed", "by": "agent", "reason": "the gateway key was renewed",
                              "message": "c1", "from": "ops", "aborted": kept[0].name}
    assert "cleared by message c1 from ops: the gateway key was renewed" in row["change"]
    # Delivered again (a kill between the booking and the answer): cleared once.
    assert master._clear_by(s, msg) == (inbox.APPLIED, f"cleared already: {kept[0].name}")
    assert len(CampaignState.load(s.state_path).lessons) == 1


def test_a_clear_is_refused_when_nothing_ended_the_run_and_for_a_stop_with_its_own_way_back(tmp_path):
    s = _stopped(tmp_path, "instrument_moved", "harness")
    msg = {"id": "c2", "kind": "clear", "body": {"reason": "I looked"}}
    status, why = master._clear_by(s, msg)
    assert status == inbox.REFUSED and "arbor repin" in why and (s.session_dir / "ABORTED.md").exists()
    (s.session_dir / "ABORTED.md").write_text("# Harness failure\n\n" + component.cause_line("server_stuck",
                                                                                              "undetermined") + "\n")
    status, why = master._clear_by(s, msg)
    assert status == inbox.REFUSED and "once that server is gone" in why
    (s.session_dir / "ABORTED.md").unlink()
    assert master._clear_by(s, msg) == (inbox.REFUSED, "nothing ended this run: there is no ABORTED.md to clear")
    # A stop a person wrote by hand names no cause: cleared, and the row says so.
    (s.session_dir / "ABORTED.md").write_text("stopped by hand\n")
    status, _ = master._clear_by(s, msg)
    assert status == inbox.APPLIED
    assert CampaignState.load(s.state_path).lessons[-1]["cleared"]["cause"] is None


def test_the_exit_record_and_the_message_ask_one_function(tmp_path):
    """`clearable` on an aborted end's record is what a `clear` message would be answered: never yes where the
    message is refused."""
    s = _stopped(tmp_path)
    assert component.clearable(s.session_dir) == (True, "")
    (s.session_dir / "ABORTED.md").write_text("stopped by hand\n")
    assert component.clearable(s.session_dir) == (True, ""), "a stop that names no cause is a person's to clear"
    for cause, by, way in (("instrument_moved", "harness", "arbor repin"),
                           ("server_stuck", "undetermined", "once that server is gone")):
        (s.session_dir / "ABORTED.md").write_text("# Stopped\n\n" + component.cause_line(cause, by) + "\n")
        ok, why = component.clearable(s.session_dir)
        assert not ok and way in why
        assert master._clear_by(s, {"id": f"c-{cause}", "kind": "clear", "body": {"reason": "x"}}) \
            == (inbox.REFUSED, why), "the message's answer is the function's"
    (s.session_dir / "ABORTED.md").unlink()
    assert component.clearable(s.session_dir)[0] is False
    info = host.ExitInfo("exit", 0, "broken", False, reason="aborted", clearable=True)
    assert info.as_dict()["clearable"] is True
