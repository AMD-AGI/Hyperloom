# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints and revisits, piece by piece (arbor/checkpoints/, arbor/directions/revisit.py): the commands ``arbor checkpoint``
(list, show, verify), ``arbor pause`` and ``arbor restore`` as a person runs them, who holds the session lock, a pause
whose stop or checkpoint fails, what a fork copies of its parent's session, and a revisit that is not armed or does
not apply. test_checkpoints.py holds the design's acceptance criteria end to end; this file the parts it skips."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import checkpoints
from arbor.directions import revisit
from arbor.execute import kept
from arbor.execute import trees as _trees


def _session(tmp_path: Path, name: str = "session") -> Path:
    s = tmp_path / name
    s.mkdir()
    (s / "session.json").write_text(json.dumps({"iteration": 2, "best_metric": 110.0, "lessons": []}))
    (s / "ledger.jsonl").write_text('{"id": "f1"}\n')
    return s


def _written(tmp_path: Path) -> Path:
    """A session with checkpoint 0002, no workspace (the tree is not captured), and the name ``kept``."""
    s = _session(tmp_path)
    checkpoints.write(checkpoints.Of({}, s), 2, name="kept")
    return s


@pytest.fixture
def steered(monkeypatch):
    """The commands' invocation records (arbor/cli/payload.py): which command was recorded, per session."""
    seen: list = []
    monkeypatch.setattr(checkpoints, "_steered", lambda session, args, command: seen.append((str(session), command)))
    return seen


def test_a_reference_is_latest_an_iteration_or_a_name():
    assert [checkpoints._ref(v) for v in (None, "latest", "7", "0012", "pause-0002")] == [None, None, 7, 12,
                                                                                          "pause-0002"]


def test_the_session_is_the_one_named_or_the_config_s(monkeypatch, tmp_path):
    assert checkpoints._session_arg(SimpleNamespace(session=str(tmp_path))) == tmp_path
    from arbor import master
    monkeypatch.setattr(master, "session_of", lambda config: f"/sessions/of/{config}")
    assert checkpoints._session_arg(SimpleNamespace(session=None, config="c.json")) == Path("/sessions/of/c.json")


# ── arbor checkpoint list | show | verify ─────────────────────────────────────────────────────────────────────────────

def test_list_names_each_checkpoint_its_names_and_the_fork_it_came_from(tmp_path, capsys):
    s = _written(tmp_path)
    (s / checkpoints.FORK).write_text(json.dumps({"branch_id": "b2", "policy": "exact",
                                                  "parent": {"session": "/p", "checkpoint": 7}}))
    assert checkpoints.main(["list", "--session", str(s)]) == 0
    lines = capsys.readouterr().out.splitlines()
    doc = checkpoints.load(s, 2)[1]
    assert lines[0] == "fork b2 of /p at checkpoint 0007 (exact)"
    assert lines[1].startswith(f"0002  format {doc['session_format']}  {doc['at']}  head -  {doc['id'][:19]}")
    assert lines[1].endswith("names: kept") and len(lines) == 2


def test_a_name_whose_checkpoint_was_written_again_is_listed_as_frozen(tmp_path, capsys):
    s = _written(tmp_path)
    (s / "session.json").write_text(json.dumps({"iteration": 2, "best_metric": 120.0, "lessons": []}))
    checkpoints.write(checkpoints.Of({}, s), 2)
    kept_id = checkpoints.load(s, "kept")[1]["id"]
    assert checkpoints.main(["list", "--session", str(s)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == f"  kept: iteration 0002, {kept_id[:19]} (frozen)"
    assert checkpoints.load(s, 2)[1]["id"] != kept_id


def test_a_name_whose_checkpoint_was_written_again_is_not_on_that_checkpoint_s_line(tmp_path, capsys):
    """The line of checkpoint 0002 lists the names of THAT checkpoint: after 0002 is written again, `kept` names the
    older one (listed as frozen), not the new 0002."""
    s = _written(tmp_path)
    (s / "session.json").write_text(json.dumps({"iteration": 2, "best_metric": 120.0, "lessons": []}))
    checkpoints.write(checkpoints.Of({}, s), 2)
    assert checkpoints.main(["list", "--session", str(s)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("0002 ") and "names:" not in lines[0]
    assert [ln for ln in lines if "kept" in ln] == [lines[-1]] and lines[-1].endswith("(frozen)")


def test_list_of_a_session_with_none_says_so(tmp_path, capsys):
    assert checkpoints.main(["list", "--session", str(_session(tmp_path))]) == 0
    assert capsys.readouterr().out == "no checkpoints\n"


def test_show_prints_the_manifest_or_says_there_is_none(tmp_path, capsys):
    s = _written(tmp_path)
    assert checkpoints.main(["show", "--session", str(s), "kept"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == checkpoints.load(s, "kept")[1]["id"]
    assert checkpoints.main(["show", "--session", str(s), "9"]) == 1
    assert capsys.readouterr().err == f"no checkpoint {checkpoints.label('9')}\n"


def test_verify_all_names_each_checkpoint_and_fails_on_an_altered_object(tmp_path, capsys):
    s = _written(tmp_path)
    assert checkpoints.main(["verify", "--session", str(s), "--all"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and all(": ok " in line for line in out)
    sha = checkpoints.load(s, 2)[1]["state"]["session.json"]
    obj = next(p for p in (s / checkpoints.DIR / checkpoints.OBJECTS).rglob("*") if p.is_file() and sha in p.name)
    obj.write_bytes(b"{}")
    assert checkpoints.main(["verify", "--session", str(s), "--all"]) == 1
    assert all(": FAILED: " in line for line in capsys.readouterr().out.splitlines())


def test_a_command_that_fails_says_so_and_a_refusal_exits_2(tmp_path, monkeypatch, capsys):
    def refuse(*a, **k):
        raise checkpoints.Refused("a driver is running")

    def broken(*a, **k):
        raise OSError("disk gone")
    monkeypatch.setattr(checkpoints, "load", refuse)
    assert checkpoints.main(["show", "--session", str(tmp_path)]) == 2
    assert capsys.readouterr().err == "[arbor] checkpoint show refused: a driver is running\n"
    monkeypatch.setattr(checkpoints, "load", broken)
    assert checkpoints.main(["show", "--session", str(tmp_path)]) == 1
    assert capsys.readouterr().err == "[arbor] checkpoint show failed: disk gone\n"


# ── arbor pause ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_pause_asks_and_cancel_takes_it_back_once(tmp_path, steered, capsys):
    s = _session(tmp_path)
    assert checkpoints.main_pause(["--session", str(s), "--reason", "lunch"]) == 0
    assert checkpoints.pause_requested(s)["reason"] == "lunch"
    assert "pause asked" in capsys.readouterr().out
    assert checkpoints.main_pause(["--session", str(s), "--cancel"]) == 0
    assert not (s / checkpoints.PAUSE).exists()
    assert capsys.readouterr().out == f"[arbor] pause taken back: {s}\n"
    assert checkpoints.main_pause(["--session", str(s), "--cancel"]) == 0
    assert capsys.readouterr().out == f"[arbor] pause was not asked: {s}\n"
    assert steered == [(str(s), "pause"), (str(s), "pause")], "a cancel of no pause records nothing"


def test_pause_of_no_session_exits_2(tmp_path, steered, capsys, monkeypatch):
    assert checkpoints.main_pause(["--session", str(tmp_path / "none")]) == 2
    assert capsys.readouterr().err == f"[arbor] pause: no session at {tmp_path / 'none'}\n"
    from arbor import master

    def no_config(config):
        raise OSError("no such config")
    monkeypatch.setattr(master, "session_of", no_config)
    assert checkpoints.main_pause(["--config", "c.json"]) == 2
    assert capsys.readouterr().err == "[arbor] pause: no such config\n" and steered == []


def test_a_pause_whose_stop_or_checkpoint_fails_still_pauses_and_says_so(tmp_path, monkeypatch):
    s = _session(tmp_path)
    checkpoints.request_pause(s, "x")

    def no_stop(cfg):
        raise RuntimeError("docker gone")

    def no_write(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(checkpoints.pausing, "write", no_write)   # its reader is pause_now, in that part
    done = checkpoints.pause_now(checkpoints.Of({}, s), 3, stop=no_stop)
    assert done["server"] == "not stopped: docker gone" and done["checkpoint_error"] == "disk full"
    assert "checkpoint" not in done and "tree_clean" not in done, "no workspace: the tree is not asked"
    assert json.loads((s / checkpoints.PAUSED).read_text())["checkpoint_error"] == "disk full"
    assert not (s / checkpoints.PAUSE).exists()


def test_a_pause_on_a_tree_git_cannot_read_records_the_error(tmp_path, monkeypatch):
    from arbor.execute import workspace as ws
    s = _session(tmp_path)

    def git(*a, **k):
        raise RuntimeError("not a git repository")
    monkeypatch.setattr(ws, "git", git)
    monkeypatch.setattr(checkpoints.pausing, "write", lambda *a, **k: None)
    done = checkpoints.pause_now(checkpoints.Of({"docker_container": "@host", "workspace_root": "/ws"}, s), 3)
    assert done["tree_clean"] is None and done["tree_error"] == "not a git repository" and "server" not in done


# ── arbor restore ─────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def restore(monkeypatch, tmp_path):
    from arbor import master
    from arbor import pack
    s = _session(tmp_path)
    monkeypatch.setattr(master, "_find_arbor_root", lambda p: tmp_path)
    monkeypatch.setattr(pack, "load_campaign", lambda cfg, root: SimpleNamespace(session_root=str(s), config={}))
    return s


@pytest.mark.parametrize("raised,rc,said", [
    (checkpoints.Refused("another image"), 2, "[arbor] restore refused: another image\n"),
    (KeyError("tree"), 1, "[arbor] restore failed: 'tree'\n"),
])
def test_a_restore_refused_or_failed_says_why_and_records_nothing(restore, steered, monkeypatch, capsys, raised, rc,
                                                                    said):
    def fail(*a, **k):
        raise raised
    monkeypatch.setattr(checkpoints, "restore_into", fail)
    assert checkpoints.main_restore(["--config", "c.json"]) == rc
    assert capsys.readouterr().err == said and steered == []


def test_a_restore_says_what_it_did_and_exits_1_when_the_tree_differs(restore, steered, monkeypatch, capsys):
    done = {"checkpoint": 2, "iteration": 2, "action": "rebuilt", "head_before": "a" * 40, "head_after": "b" * 40,
            "exact": True, "dossier": "kept"}
    got = []
    monkeypatch.setattr(checkpoints, "restore_into", lambda *a, **k: got.append((a, k)) or dict(done))
    assert checkpoints.main_restore(["--config", "c.json", "--checkpoint", "latest", "--dossier", "checkpoint"]) == 0
    of, number, force = got[0][0]
    assert (of.config, of.session_dir, of.campaign.session_root) == ({}, str(restore), str(restore))
    assert number is None and force is False and got[0][1] == {"dossier": "checkpoint"}
    assert capsys.readouterr().out == (f"[arbor] checkpoint 0002 (iteration 2): rebuilt; HEAD {'a' * 12} -> "
                                       f"{'b' * 12}; exact; kept\n")
    monkeypatch.setattr(checkpoints, "restore_into", lambda *a, **k: {**done, "verified": False, "exact": False})
    assert checkpoints.main_restore(["--config", "c.json", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["verified"] is False
    assert steered == [(str(restore), "restore")] * 2, "recorded once laid, also when the tree then differs"


# ── the session lock ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_who_holds_the_session_is_read_without_waiting(tmp_path):
    s = _session(tmp_path)
    assert checkpoints.driver_holding(s) is None, "no lock file: nobody"
    held: dict = {}
    assert checkpoints.hold_session(s, held) is None
    try:
        holder = checkpoints.driver_holding(s)
        assert holder.endswith(f" {os.getpid()} driver")
    finally:
        checkpoints.release_session(held)
    assert checkpoints.driver_holding(s) is None and held == {}


def test_a_filesystem_without_locks_goes_on_unlocked_and_says_so(monkeypatch, capsys):
    import fcntl

    def no_locks(fd, flags):
        raise OSError(38, "Function not implemented")
    monkeypatch.setattr(fcntl, "flock", no_locks)
    assert checkpoints._flock(0, exclusive=True, wait=False) is True
    assert "session lock not taken ([Errno 38] Function not implemented); going on without it" in \
        capsys.readouterr().err


# ── what a fork copies ────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_fork_copies_the_parent_s_session_as_of_its_checkpoint(tmp_path):
    src = _written(tmp_path)
    for i in (1, 2, 3):
        (src / f"iter_{i}").mkdir()
        (src / f"iter_{i}" / "bench_output.json").write_text("{}")
    (src / "ledger.jsonl").write_text('{"id": "f1"}\n{"id": "f2, after"}\n')   # appended after the checkpoint
    (src / "notes.md").write_text("before\n")
    (src / "later.md").write_text("after\n")
    (src / "STOP").write_text("x")
    (src / ".hidden").write_text("x")
    (src / "evidence").mkdir()
    (src / "evidence" / "old.txt").write_text("old")
    (src / "evidence" / "new.txt").write_text("new")
    doc = checkpoints.load(src, 2)[1]
    past = time.time() - 3600
    for p in (src / "notes.md", src / "evidence" / "old.txt"):
        os.utime(p, (past, past))
    doc = {**doc, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(past + 60))}

    got = checkpoints._copy_session(src, tmp_path / "fork", doc, 2)

    dst = tmp_path / "fork"
    assert sorted(got["skipped"]) == ["iter_3", "later.md"]
    assert (dst / "ledger.jsonl").read_text() == '{"id": "f1"}\n', "the log cut back to its length then"
    assert json.loads((dst / "session.json").read_text())["best_metric"] == 110.0
    assert (dst / "iter_2" / "bench_output.json").exists() and not (dst / "iter_3").exists()
    assert (dst / "notes.md").exists() and not (dst / "STOP").exists() and not (dst / ".hidden").exists()
    assert (dst / "evidence" / "old.txt").exists() and not (dst / "evidence" / "new.txt").exists()


def test_a_fork_leaves_out_the_parent_s_run_and_marks_the_forges_it_carried(tmp_path):
    """A session a launcher ran, forked: the fork's master handed out the parent job's work order, whose hand-off
    time had passed, and the fork's deadline was the parent's first start plus the budget. And the forges'
    workspaces, which no checkpoint records, came as the parent had them, cut by file date."""
    s = _session(tmp_path)
    state = json.loads((s / "session.json").read_text())
    (s / "session.json").write_text(json.dumps({**state, "start_epoch": 1700000000.0}))
    (s / "work_order.json").write_text(json.dumps({"handoff": "2026-01-01T00:00:00Z"}))
    (s / "worker_report.json").write_text(json.dumps({"keeps": 0}))
    checkpoints.write(checkpoints.Of({}, s), 2, name="kept")
    for name in ("component.json", "handover.json"):
        (s / name).write_text("{}")
    for folder in ("launcher", "roles"):
        (s / folder).mkdir()
        (s / folder / "kept.json").write_text("{}")
    home, pinned = s / "forge" / "m-x.s1", s / "forge" / "m-x.c.s2"
    (home / "workspace" / ".git").mkdir(parents=True)
    (home / "workspace" / "kernel.py").write_text("k")
    (home / "task").mkdir()
    pinned.mkdir()
    (pinned / "report.json").write_text("{}")
    past = time.time() - 3600
    for p in s.rglob("*"):
        if p.is_file() and "checkpoints" not in p.parts:
            os.utime(p, (past, past))
    doc = checkpoints.load(s, 2)[1]
    assert "work_order.json" in doc["state"], "a restore of the session itself still gets the order"
    doc = {**doc, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(past + 60))}

    dst = tmp_path / "fork"
    got = checkpoints._copy_session(s, dst, doc, 2)

    left = ["component.json", "handover.json", "launcher", "roles", "work_order.json", "worker_report.json"]
    assert got["left_out"] == left and not any((dst / name).exists() for name in left)
    assert all((s / name).exists() for name in left), "the parent is as it was"
    forked = json.loads((dst / "session.json").read_text())
    assert "start_epoch" not in forked and got["first_start"] == 1700000000.0, "its first start is its own"
    assert forked["best_metric"] == 110.0
    assert got["forge"] == ["m-x.s1"], "the directory with a workspace; a pinned report's is not one"
    mark = json.loads((dst / "forge" / "m-x.s1" / checkpoints.FORGE_CARRIED).read_text())
    assert (mark["schema"], mark["parent"], mark["checkpoint"]) == (checkpoints.FORGE_CARRIED_SCHEMA, str(s), 2)
    assert (dst / "forge" / "m-x.c.s2" / "report.json").exists()
    assert not (dst / "forge" / "m-x.c.s2" / checkpoints.FORGE_CARRIED).exists()
    assert not (s / "forge" / "m-x.s1" / checkpoints.FORGE_CARRIED).exists(), "the mark is the fork's"

    says = checkpoints.fork_says({"session": str(dst), "left_out": got["left_out"],
                                  "carried": {"forge": got["forge"]}})
    assert "left out, as the parent's run and not the checkpoint's: component.json, " in says[0]
    assert "its time counts from its own first start" in says[0]
    assert "no forge starts from one" in says[1] and says[1].endswith(f"rm -rf {dst}/forge/m-x.s1")
    assert checkpoints.fork_says({"left_out": [], "carried": {"forge": []}}) == []


def test_a_fork_may_be_taken_up_by_the_runs_its_parent_may_be_taken_up_by(tmp_path):
    """The fork's session.json records the mode its parent last ran in, and whether such a session may change hands
    is read from component.json. Left out whole, a fork of a session the launcher ran was refused to every run
    that is not the launcher ("a session keeps its mode"), where its parent may change hands."""
    from arbor import component
    s = _session(tmp_path)
    state = json.loads((s / "session.json").read_text())
    (s / "session.json").write_text(json.dumps({**state, "mode": component.COMPONENT, "start_epoch": 1700000000.0}))
    checkpoints.write(checkpoints.Of({}, s), 2, name="kept")
    (s / "component.json").write_text(json.dumps({
        "mode": component.COMPONENT, "host": component.LAUNCHER_HOST, "keeps": component.KEEPS_CAMPAIGN,
        "first_start": 1700000000.0, "deadline_epoch": 1700003600.0, "handoff_epoch": 1700003000.0}))
    doc = checkpoints.load(s, 2)[1]

    dst = tmp_path / "fork"
    got = checkpoints._copy_session(s, dst, doc, 2)

    kept = {"host": component.LAUNCHER_HOST, "keeps": component.KEEPS_CAMPAIGN}
    assert json.loads((dst / "component.json").read_text()) == kept == got["hands"], "whose the KEEPs were, no more"
    assert "component.json" in got["left_out"], "the parent's run is left out, and said so"
    mine = {"session_root": str(dst)}                         # the person's own config: standalone
    assert component.changing_from(mine, dst) == component.COMPONENT, "it changes hands, as its parent may"
    assert not [why for why in component.refusals(mine, session_dir=dst) if "keeps its mode" in why]
    # Its clock is its own: no first start, deadline or hand-off time came with the two keys.
    assert component.deadline_of(dst) is None and component.handoff_of(dst) is None
    host = {"mode": component.COMPONENT, "component": {"seconds": 3600, "host": component.LAUNCHER_HOST}}
    assert component.resolve_deadline(host, dst, now=1800000000.0)["first_start"] == 1800000000.0
    says = checkpoints.fork_says({"session": str(dst), "left_out": got["left_out"], "parent": got["hands"],
                                  "carried": {"forge": []}})
    assert "Of component.json it keeps whose the session's KEEPs were (host, keeps)" in says[0]
    # A session a gating host started stays that host's, in a fork as in its parent.
    (s / "component.json").write_text(json.dumps({"host": "a-host", "keeps": component.KEEPS_HOST,
                                                  "first_start": 1700000000.0}))
    other = tmp_path / "fork-of-a-host-s"
    checkpoints._copy_session(s, other, doc, 2)
    assert component.changing_from({"session_root": str(other)}, other) is None
    assert [why for why in component.refusals({"session_root": str(other)}, session_dir=other)
            if "keeps its mode" in why]


def test_an_order_written_after_the_checkpoint_is_the_parent_s_run_too(tmp_path):
    """The order and the report are left out through the checkpoint's own list. One the checkpoint does not hold
    (written in the minute after it, at a job's end) was copied as any file, and was the fork's open order."""
    s = _written(tmp_path)
    doc = checkpoints.load(s, 2)[1]
    assert "work_order.json" not in doc["state"]
    for name in checkpoints.FORK_LEAVES_STATE:
        (s / name).write_text("{}")
    got = checkpoints._copy_session(s, tmp_path / "fork", doc, 2)
    assert got["left_out"] == sorted(checkpoints.FORK_LEAVES_STATE)
    assert not any((tmp_path / "fork" / name).exists() for name in checkpoints.FORK_LEAVES_STATE)


def test_a_fork_of_a_session_no_launcher_ran_says_nothing_and_still_starts_its_own_clock(tmp_path):
    s = _written(tmp_path)
    doc = checkpoints.load(s, 2)[1]
    got = checkpoints._copy_session(s, tmp_path / "fork", doc, 2)
    assert got["left_out"] == [] and got["forge"] == [] and got["first_start"] is None
    assert checkpoints.fork_says({"session": "x", **got, "carried": {"forge": got["forge"]}}) == []


def test_a_fork_refuses_a_parent_whose_log_was_cut_or_whose_state_is_gone(tmp_path):
    src = _written(tmp_path)
    doc = checkpoints.load(src, 2)[1]
    (src / "ledger.jsonl").write_text("")
    with pytest.raises(checkpoints.Refused, match="ledger.jsonl is 0 bytes, shorter than the checkpoint's"):
        checkpoints._copy_session(src, tmp_path / "a", doc, 2)
    bad = {**doc, "state": {"session.json": "0" * 64}}
    with pytest.raises(checkpoints.Refused, match="state/session.json: object 000000000000 is missing or altered"):
        checkpoints._copy_session(src, tmp_path / "b", bad, 2)


# ── a revisit put back ───────────────────────────────────────────────────────────────────────────────────────────────

def _arm(s: Path, accepted=True, of=3, at=7) -> None:
    (s / revisit.FILE).write_text(json.dumps({"iteration": at, "of": of, "accepted": accepted, "change": "c"}))
    (s / kept.INVALIDS).write_text(json.dumps([{"iteration": of, "change": "c"}]))


def test_a_revisit_not_armed_for_this_iteration_or_not_accepted_puts_nothing_back(tmp_path):
    s = _session(tmp_path)
    assert revisit.apply("@host", {}, s, 7) is None
    _arm(s, accepted=False)
    assert revisit.apply("@host", {}, s, 7) is None and revisit.apply("@host", {}, s, 8) is None
    assert (s / revisit.FILE).exists()


def test_a_revisit_whose_entry_is_gone_is_disarmed(tmp_path):
    s = _session(tmp_path)
    _arm(s, of=3)
    (s / kept.INVALIDS).write_text(json.dumps([{"iteration": 4}]))
    assert revisit.apply("@host", {}, s, 7) is None and not (s / revisit.FILE).exists()


def test_a_revisit_that_no_longer_applies_cleans_every_tree_and_closes_its_entry(tmp_path, monkeypatch):
    s = _session(tmp_path)
    _arm(s)
    monkeypatch.setattr(revisit, "_patches", lambda where, e: [("/ws", b"p1"), ("/pkg", b"p2")])
    monkeypatch.setattr(revisit, "_apply", lambda c, repo, patch, check: "conflict in a.py" if repo == "/pkg" else None)
    cleaned = []
    monkeypatch.setattr(_trees, "_git", lambda c, repo, *args, check=True: cleaned.append((repo, args)))
    closed = []
    monkeypatch.setattr(revisit, "_close_entry", lambda sd, of, row: closed.append((of, row)))
    with pytest.raises(RuntimeError, match="iteration 3's change did not apply in /pkg: conflict in a.py"):
        revisit.apply("@host", {"workspace_root": "/ws"}, s, 7)
    assert cleaned == [("/ws", ("checkout", "--", ".")), ("/ws", ("clean", "-fdq")),
                       ("/pkg", ("checkout", "--", ".")), ("/pkg", ("clean", "-fdq"))]
    assert closed == [(3, {"iteration": 7, "decision": "not revisited",
                           "reason": "it did not apply in /pkg: conflict in a.py"})]
    assert not (s / revisit.FILE).exists()


def test_a_revisit_s_patch_is_the_one_its_note_kept_else_its_commit_s(tmp_path, monkeypatch):
    (tmp_path / "p.patch").write_bytes(b"saved\r\n\xff")
    monkeypatch.setattr(kept, "change_patch", lambda c, repo, sha, cfg: b"from the commit " + sha.encode())
    entry = {"patches": {"/ws": "p.patch", "/gone": "missing.patch"}}
    assert revisit._patch(revisit.Where("@host", {}, tmp_path), entry, "/ws", "abc") == b"saved\r\n\xff"
    assert revisit._patch(revisit.Where("@host", {}, tmp_path), entry, "/gone", "abc") == b"from the commit abc"
    assert revisit._patch(revisit.Where("@host", {}, tmp_path), {}, "/ws", "def") == b"from the commit def"
