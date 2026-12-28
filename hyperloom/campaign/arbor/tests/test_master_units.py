# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The master's own small parts (arbor/master/) that the loop's tests reach only through whole runs: what a
message does at a pass boundary and while a start waits for a person (``_read_inbox``, ``_while_waiting``), the
target read from a config and compared on the first node's scale, ABORTED.md's detail for the exit record, and the
root baseline's helpers for a bench in the campaign's container (``_as_mounted``, ``_container_bench``,
``_stop_bench_inside``) and for a forge that may still run (``_forge_runs``). test_inbox.py holds the verdict, the
clear and the deadline; test_pass_admission.py the boundary's order."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import checkpoints, forge, master
from arbor.cli import review
from arbor.lifecycle import conflicts
from arbor.records import inbox
from arbor.state import CampaignState

T0 = 1_800_000_000.0


def _answer(session: Path, msg_id: str) -> tuple[str, str]:
    a = (inbox.done(session, msg_id) or {}).get("answer") or {}
    return a.get("status"), a.get("why")


def _boundary(tmp_path: Path) -> SimpleNamespace:
    session = tmp_path / "session"
    session.mkdir(exist_ok=True)
    CampaignState().save(session / "session.json")
    return SimpleNamespace(
        session_dir=session, state_path=session / "session.json", comp=None, fire=None, exit_detail=""
    )


# ── the inbox at a pass boundary ─────────────────────────────────────────────────────────────────────────────────


def test_a_stop_at_the_boundary_writes_stop_and_says_who_asked_on_the_exit(tmp_path):
    s = _boundary(tmp_path)
    inbox.send(
        s.session_dir,
        inbox.STOP,
        {"reason": "the node is wanted"},
        envelope=inbox.Envelope(msg_id="s1", sender="ops", now=T0),
    )
    master._read_inbox(s)
    assert (s.session_dir / "STOP").read_text() == "stop: message s1 from ops: the node is wanted\n"
    assert s.exit_detail == "stop: message s1 from ops: the node is wanted"
    assert _answer(s.session_dir, "s1") == ("applied", "STOP is written: the run ends at this boundary")


def test_a_stop_without_a_reason_or_a_sender_says_only_the_message(tmp_path):
    s = _boundary(tmp_path)
    inbox.send(s.session_dir, inbox.STOP, envelope=inbox.Envelope(msg_id="s2", now=T0))
    master._read_inbox(s)
    assert (s.session_dir / "STOP").read_text() == "stop: message s2\n" and s.exit_detail == "stop: message s2"


def test_a_pause_at_the_boundary_asks_for_the_pause_with_who_and_why(tmp_path):
    s = _boundary(tmp_path)
    inbox.send(
        s.session_dir, inbox.PAUSE, {"reason": "lunch"}, envelope=inbox.Envelope(msg_id="p1", sender="qa", now=T0)
    )
    master._read_inbox(s)
    assert checkpoints.pause_requested(s.session_dir)["reason"] == "message p1 from qa: lunch"
    assert _answer(s.session_dir, "p1") == ("applied", "PAUSE is written: the run pauses at this boundary")
    assert not (s.session_dir / "STOP").exists()


@pytest.mark.parametrize(
    "kind,body,why",
    [
        (
            inbox.REVIEW,
            {"decision": "approve"},
            "no review waits: a review message acts while a new session waits for one",
        ),
        (
            inbox.CONFLICT,
            {"id": "c1", "choice": "pick"},
            "no skill conflict waits: a conflict message acts while the start waits for one",
        ),
    ],
)
def test_a_review_or_a_conflict_at_a_boundary_is_refused_with_when_it_acts(tmp_path, kind, body, why):
    s = _boundary(tmp_path)
    inbox.send(s.session_dir, kind, body, envelope=inbox.Envelope(msg_id="m1", now=T0))
    master._read_inbox(s)
    assert _answer(s.session_dir, "m1") == ("refused", why)


def test_a_note_at_the_boundary_waits_for_the_iteration_s_prompt(tmp_path):
    s = _boundary(tmp_path)
    inbox.send(s.session_dir, inbox.NOTE, {"text": "try fp8"}, envelope=inbox.Envelope(msg_id="n1", now=T0))
    master._read_inbox(s)
    assert inbox.done(s.session_dir, "n1") is None and [m["id"] for m in inbox.notes(s.session_dir)] == ["n1"]


# ── the inbox while a start waits for a person ───────────────────────────────────────────────────────────────────


def _waiting(tmp_path: Path, comp=None):
    session = tmp_path / "session"
    session.mkdir(exist_ok=True)
    return session, master._while_waiting(
        SimpleNamespace(config={}), str(tmp_path / "c.json"), str(tmp_path), session, comp
    )


def test_while_waiting_a_review_is_decided_by_its_message(tmp_path):
    session, read = _waiting(tmp_path)
    inbox.send(
        session, inbox.REVIEW, {"decision": "reject", "note": "too wide"}, envelope=inbox.Envelope(msg_id="r0", now=T0)
    )
    read()
    assert _answer(session, "r0") == ("refused", "no review waits (it is not asked for)")
    (session / review.REVIEW_FILE).write_text(json.dumps({"status": review.PENDING}))
    inbox.send(
        session,
        inbox.REVIEW,
        {"decision": "reject", "note": "too wide"},
        envelope=inbox.Envelope(msg_id="r1", sender="lead", now=T0 + 1),
    )
    read()
    assert _answer(session, "r1") == ("applied", "rejected")
    doc = review.load(session)
    assert (doc["status"], doc["note"], doc["by"]) == (review.REJECTED, "too wide", "lead")


def test_while_waiting_an_approval_that_cannot_load_the_campaign_is_refused_and_the_review_still_waits(tmp_path):
    session, read = _waiting(tmp_path)
    (session / review.REVIEW_FILE).write_text(json.dumps({"status": review.PENDING}))
    inbox.send(
        session, inbox.REVIEW, {"decision": "approve", "by": "lead"}, envelope=inbox.Envelope(msg_id="r2", now=T0)
    )
    read()
    status, why = _answer(session, "r2")
    assert status == "refused" and why.startswith("the edited campaign does not load:")
    assert review.status(session) == review.PENDING


def test_while_waiting_a_conflict_is_decided_and_an_unknown_one_refused(tmp_path):
    session, read = _waiting(tmp_path)
    inbox.send(session, inbox.CONFLICT, {"id": "c9", "choice": "pick"}, envelope=inbox.Envelope(msg_id="k0", now=T0))
    read()
    status, why = _answer(session, "k0")
    assert status == "refused" and why.startswith("no conflict 'c9' in ")
    (session / conflicts.CONFLICTS_FILE).write_text(
        json.dumps({"conflicts": [{"id": "c1", "key": "k", "skills": ["a:x", "b:x"], "status": "open"}]})
    )
    inbox.send(
        session,
        inbox.CONFLICT,
        {"id": "c1", "choice": "pick", "keep": "b:x"},
        envelope=inbox.Envelope(msg_id="k1", sender="lead", now=T0 + 1),
    )
    read()
    assert _answer(session, "k1") == ("applied", "c1: pick")
    rec = conflicts.load(session)["conflicts"][0]
    assert (rec["keep"], rec["drop"], rec["by"]) == ("b:x", "a:x", "lead")


def test_while_waiting_a_stop_acts_and_a_standalone_deadline_is_refused(tmp_path):
    session, read = _waiting(tmp_path)
    inbox.send(session, inbox.STOP, envelope=inbox.Envelope(msg_id="s1", now=T0))
    inbox.send(session, inbox.DEADLINE, {"epoch": T0 + 3600}, envelope=inbox.Envelope(msg_id="d1", now=T0 + 1))
    inbox.send(session, inbox.PAUSE, envelope=inbox.Envelope(msg_id="p1", now=T0 + 2))
    read()
    assert (session / "STOP").read_text() == "stop: message s1\n"
    assert _answer(session, "d1") == (
        "refused",
        "a standalone run has no host deadline: its time is time_budget_minutes",
    )
    assert inbox.done(session, "p1") is None, "a pause waits for the first pass boundary"


# ── the target ───────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "target,want",
    [
        (120, 120.0),
        (120.5, 120.5),
        (None, None),
        (True, None),
        ("120", None),
        ({"_source": "ci", "tput": 140}, 140.0),
        ({"tput_per_chip": 17.5}, 17.5),
        ({"output_tok_per_chip": 9, "value": 3}, 9.0),
        ({"value": 3}, 3.0),
        ({"tput": True, "value": 4}, 4.0),
        ({"_source": "ci"}, None),
    ],
)
def test_a_config_target_is_a_number_or_the_metric_s_number_in_its_reference_points(target, want):
    assert master._resolve_target(target, "tput") == want


@pytest.mark.parametrize(
    "target,baseline,direction,want",
    [
        ({"gain_pct": 20}, 200.0, "max", 240.0),
        ({"gain_pct": 20}, 200.0, "min", 160.0),
        ({"gain_pct": 20}, None, "max", None),  # no number before the baseline is measured
        ({"gain_pct": 20}, 0.0, "max", None),
        ({"gain_pct": 0}, 200.0, "max", None),
        ({"gain_pct": -5}, 200.0, "max", None),
        ({"gain_pct": True}, 200.0, "max", None),
        ({"gain_pct": 20, "tput": 300}, 200.0, "max", 300.0),  # the metric's own number comes first
        (250, 200.0, "max", 250.0),
    ],
)
def test_a_config_target_may_be_a_gain_over_the_baseline(target, baseline, direction, want):
    got = master._resolve_target(target, "tput", baseline, direction)
    assert got == want if want is None else got == pytest.approx(want)


def test_a_session_s_target_is_its_gain_once_the_baseline_is_measured(tmp_path, monkeypatch):
    """The loop and a worker's order ask the session as they always did: a gain has a number from the baseline on,
    read from the session's state, and a round end's target or the config's own number comes before it."""
    from types import SimpleNamespace

    held = SimpleNamespace(baseline=None)
    monkeypatch.setattr(master.CampaignState, "load", staticmethod(lambda path: held))

    def session(target, config_target=None):
        s = object.__new__(master.Session)
        s.session_dir, s.metric_name, s.direction, s.config_target = tmp_path, "tput", "max", config_target
        s.state_path = tmp_path / "session.json"
        s.campaign = SimpleNamespace(config={"target": target})
        return s

    gain = session({"gain_pct": 25})
    assert gain.target() is None  # no baseline yet: the target has no number, and reaches nothing
    held.baseline = 400.0
    assert gain.target() == pytest.approx(500.0)
    state = SimpleNamespace(baseline=400.0, best_metric=499.0, lessons=[])
    assert not master._target_reached(state, gain.target(), "max")
    state.best_metric = 500.5
    assert master._target_reached(state, gain.target(), "max")
    assert session(450, config_target=450.0).target() == 450.0
    assert session(None).target() is None and session({"_source": "a note"}).target() is None


def test_the_target_is_reached_on_the_first_node_s_scale_in_the_campaign_s_direction():
    state = CampaignState(best_metric=100.0)
    assert master._target_reached(state, 100.0, "max") and not master._target_reached(state, 100.5, "max")
    assert master._target_reached(state, 100.0, "min") and not master._target_reached(state, 99.5, "min")
    assert not master._target_reached(state, None, "max") and not master._target_reached(state, True, "max")
    assert not master._target_reached(CampaignState(), 1.0, "max"), "no bar yet"
    # After a rebase to a node 20% slower, this node's 100 is the first node's 125.
    state.lessons.append({"iteration": 3, "decision": "REBASELINE", "bar_before": 125.0, "metric": 100.0})
    assert master._target_reached(state, 120.0, "max") and not master._target_reached(state, 130.0, "max")


# ── ABORTED.md's detail ──────────────────────────────────────────────────────────────────────────────────────────


def test_the_exit_record_carries_aborted_md_s_message_without_its_head_and_record_lines(tmp_path):
    assert master._aborted_detail(tmp_path) == ""
    (tmp_path / "ABORTED.md").write_text(
        "# Harness failure\n\nCause: start_failed (harness)\nNode: n7\n\n"
        "3 consecutive not-measured iterations\n  Last: it never served  \n"
    )
    assert master._aborted_detail(tmp_path) == "3 consecutive not-measured iterations Last: it never served"
    (tmp_path / "ABORTED.md").write_text("# X\n" + "word " * 200)
    assert len(master._aborted_detail(tmp_path)) == 500


# ── the root baseline's bench in the container, and a forge left running ─────────────────────────────────────────


def test_a_session_file_is_given_as_the_container_mounts_the_sessions(tmp_path, capsys):
    session = tmp_path / "sessions" / "s1"
    out = session / "root_baseline" / "bench_output.json"
    assert master._as_mounted({}, session, out) == "/workspace/sessions/s1/root_baseline/bench_output.json"
    assert master._as_mounted({"session_mount": "/mnt/s/"}, session, out) == "/mnt/s/s1/root_baseline/bench_output.json"
    elsewhere = tmp_path / "other" / "x.json"
    assert master._as_mounted({}, session, elsewhere) == str(elsewhere)
    assert "is not under" in capsys.readouterr().err


def test_the_root_s_bench_runs_in_the_container_with_its_variables_on_the_line(monkeypatch):
    from arbor.policy import claude_loop

    monkeypatch.setattr(
        claude_loop,
        "_bench_env",
        lambda cfg, port, out: {"PORT": str(port), "BENCH_OUTPUT": out, "MODEL_NAME": "a model"},
    )
    line = master._container_bench(
        {"docker_container": "box", "bench_script": "/pack/validator/bench.sh"}, 8123, "/workspace/sessions/s1/out.json"
    )
    assert shlex.split(line) == [
        "docker",
        "exec",
        "-e",
        "PORT=8123",
        "-e",
        "BENCH_OUTPUT=/workspace/sessions/s1/out.json",
        "-e",
        "MODEL_NAME=a model",
        "box",
        "bash",
        "/pack/validator/bench.sh",
    ]


def test_the_root_s_bench_is_stopped_in_the_container_and_what_is_left_said(monkeypatch, capsys):
    from arbor.execute import turns

    asked = []
    monkeypatch.setattr(
        turns, "stop_container_tree", lambda box, pattern: asked.append((box, pattern)) or ([11, 12], [12])
    )
    cfg = {"docker_container": "box", "bench_script": "/pack/validator/bench.sh"}
    assert master._stop_bench_inside(cfg) == [12]
    assert asked[0][0] == "box"
    assert "stopped the bench in the container (pids 11, 12); still running: 12" in capsys.readouterr().out
    monkeypatch.setattr(turns, "stop_container_tree", lambda box, pattern: ([], []))
    assert master._stop_bench_inside(cfg) == [] and capsys.readouterr().out == ""

    def broken(box, pattern):
        raise RuntimeError("docker is gone")

    monkeypatch.setattr(turns, "stop_container_tree", broken)
    assert master._stop_bench_inside(cfg) == []
    assert "could not look for the bench in the container (docker is gone)" in capsys.readouterr().err


def test_a_forge_runs_only_when_a_pid_it_wrote_is_alive_and_names_the_session_s_forge(tmp_path, monkeypatch):
    asked: list = []
    answers: list = []
    monkeypatch.setattr(
        forge, "quiet", lambda container, argv, workdir=None: asked.append((container, argv)) or answers.pop(0)
    )
    assert master._forge_runs({}, tmp_path) is False and asked == [], "no pid file: none runs"
    for name in ("r1", "r2"):
        (forge.where(tmp_path) / name).mkdir(parents=True)
        (forge.where(tmp_path) / name / "forge.pid").write_text("4242\n")
    answers[:] = [1, 0]
    assert master._forge_runs({}, tmp_path) is True and len(asked) == 2
    container, argv = asked[1]
    assert container == forge.ws.HOST and argv[:2] == ["bash", "-c"]
    assert str(forge.where(tmp_path) / "r2" / "forge.pid") in argv[2] and str(forge.where(tmp_path)) in argv[2]
    asked.clear()
    answers[:] = [1, 1]
    assert master._forge_runs({"docker_container": "box"}, tmp_path) is False and asked[0][0] == "box"
    answers[:] = [2, 124]  # a check that itself failed (grep's error, a timeout) finds none running
    assert master._forge_runs({}, tmp_path) is False


def test_the_end_events_failure_is_one_raw_line_on_standard_error(tmp_path, capfd):
    """The end event is fired on a run's last step, which a stop signal reaches too: when it cannot be fired, the
    warning is one unbuffered line on standard error, the one it was, with where the error came from, and
    standard output gains nothing."""

    def fire(*_args, **_kwargs):
        raise RuntimeError("no journal")

    s = SimpleNamespace(state_path=tmp_path / "none.json", fire=fire)

    master.end_event(s, {"reason": "done", "code": 0})

    out, err = capfd.readouterr()
    assert "[arbor] WARNING: the end event was not fired (no journal); " in err
    assert "says how the run ended (at test_master_units.py:" in err
    assert out == ""
