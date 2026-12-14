# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from hyperloom_multibranch.inspector import artifacts
from hyperloom_multibranch.inspector import server as server_mod
from hyperloom_multibranch.inspector import watcher as watcher_mod
from hyperloom_multibranch.inspector.server import InspectorServer, ServeOptions
from hyperloom_multibranch.inspector.session import RunSession
from hyperloom_multibranch.inspector.tests.conftest import FAKE_KEY, copy_of
from hyperloom_multibranch.inspector.watcher import (
    BOARD_PENDING,
    DECISION,
    NO_CLAIMS_IN_REPLAY,
    Clock,
    Stream,
    Watcher,
    WatchOptions,
)
from hyperloom_multibranch.scheduling.layout import SessionLayout

SAMPLES = 8


def _live(session: Path) -> Watcher:
    watcher = Watcher(session)
    watcher.poll()
    return watcher


def _replay_at(session: Path, t: float) -> Watcher:
    watcher = Watcher(session, WatchOptions(replay=True))
    watcher.poll()
    watcher.clock.seek(t, paused=True)
    watcher.poll()
    return watcher


def _shown_times(snap: dict) -> list[float]:
    """Every time a snapshot shows something happening at."""
    tests = snap["tests"]
    times = [d["at"] for d in snap["streams"][DECISION]] + [c["at"] for c in snap["judge_calls"]]
    times += [t["requested_at"] for t in tests]
    times += [t[key] for t in tests for key in ("measured_at", "judged_at", "withdrawn_at") if t[key] is not None]
    return times


def test_a_replay_shows_nothing_later_than_its_clock_and_the_report_once_the_session_closed(ran_session):
    closed_at = json.loads(SessionLayout(ran_session).report.read_text(encoding="utf-8"))["closed_at"]
    watcher = _replay_at(ran_session, 0.0)
    start, end = watcher.clock.start, watcher.clock.end
    counts = []
    for clock in [start + (end - start) * k / SAMPLES for k in range(SAMPLES + 1)] + [closed_at - 0.001]:
        watcher.clock.seek(clock, paused=True)
        watcher.poll()
        snap = watcher.snapshot()
        assert max(_shown_times(snap), default=clock) <= clock
        assert (snap["run"]["report"] is None) == (clock < closed_at), clock
        assert snap["claims"] is None and {"level": "info", "text": NO_CLAIMS_IN_REPLAY} in snap["badges"]
        counts.append(len(snap["tests"]))
    assert counts[0] < counts[SAMPLES] == len(_live(ran_session).snapshot()["tests"])


def test_a_replay_of_a_session_without_a_report_ends_at_its_last_blackboard_entry(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    layout = SessionLayout(session)
    layout.report.unlink()
    last_measured = max(t["measured_at"] for t in _live(session).snapshot()["tests"] if t["measured_at"] is not None)
    for log in (layout.decisions, layout.judge):
        rows = [row for row in log.read_text(encoding="utf-8").splitlines() if json.loads(row)["at"] < last_measured]
        log.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")
    live = _live(session).snapshot()

    replay = _replay_at(session, float("inf")).snapshot()

    assert replay["tests"] == live["tests"]
    assert replay["summary"]["gpu_hours"] == live["summary"]["gpu_hours"]
    assert replay["clock"]["now"] == replay["clock"]["end"] >= last_measured


def test_a_report_is_hidden_live_and_in_replay_while_a_resumed_leg_records_after_its_close(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    layout = SessionLayout(session)
    report = json.loads(layout.report.read_text(encoding="utf-8"))
    resumed = report["closed_at"] + 60
    last = json.loads(layout.decisions.read_text(encoding="utf-8").splitlines()[-1])
    with layout.decisions.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**last, "kind": "phase", "reason": "resume", "at": resumed}) + "\n")
    live = _live(session)

    assert live.snapshot()["run"]["report"] is None
    assert _replay_at(session, resumed - 1).snapshot()["run"]["report"] == report
    assert _replay_at(session, resumed).snapshot()["run"]["report"] is None

    closed_again = {**report, "closed_at": resumed + 60}
    layout.report.write_text(json.dumps(closed_again), encoding="utf-8")
    live.poll()
    assert live.snapshot()["run"]["report"] == closed_again


def test_a_replay_seek_back_shows_no_blackboard_until_the_watcher_has_read_it_at_the_clock(ran_session):
    watcher = _replay_at(ran_session, float("inf"))
    watcher.clock.seek(watcher.clock.start, paused=True)

    pending = watcher.snapshot()
    watcher.poll()

    assert (pending["tests"], pending["summary"]["llm_usd"]) == ([], None)
    assert {"level": "info", "text": BOARD_PENDING} in pending["badges"]
    assert BOARD_PENDING not in str(watcher.snapshot()["badges"])


def test_the_phase_is_the_one_the_session_last_entered_by_the_clock(ran_session):
    rows = SessionLayout(ran_session).decisions.read_text(encoding="utf-8").splitlines()
    phases = [(float(r["at"]), r["reason"]) for r in map(json.loads, rows) if r["kind"] == "phase"]
    assert phases[-1][1] == "close"

    assert _live(ran_session).snapshot()["summary"]["phase"] == "close"
    watcher = _replay_at(ran_session, phases[0][0])
    for at in sorted({at for at, _ in phases}):
        watcher.clock.seek(at, paused=True)
        watcher.poll()
        assert watcher.snapshot()["summary"]["phase"] == [phase for t, phase in phases if t <= at][-1], at


def _tree(root: Path) -> list[tuple[str, int | None, int]]:
    out = []
    for dirpath, dirs, files in os.walk(root):
        for name in [*dirs, *files]:
            path = Path(dirpath) / name
            st = path.lstat()
            out.append((path.relative_to(root).as_posix(), None if name in dirs else st.st_size, st.st_mtime_ns))
    return sorted(out) + [(".", None, root.stat().st_mtime_ns)]


def test_the_inspector_changes_nothing_in_the_session(ran_session, tmp_path, monkeypatch):
    session = copy_of(ran_session, tmp_path)
    before = _tree(session)
    monkeypatch.setattr(InspectorServer, "serve_forever", lambda self, poll_interval=0.5: None)

    server_mod.serve(session, ServeOptions(port=0))
    for replay in (False, True):
        watcher = _live(session) if not replay else _replay_at(session, 0.0)
        for clock in (float("inf"), 0.0, watcher.clock.end):
            watcher.clock.seek(clock, paused=True)
            watcher.poll()
            watcher.snapshot()
            watcher.conversation("0")

    assert _tree(session) == before


def test_a_judge_call_is_served_by_its_number_masked_and_not_before_the_replay_clock_reaches_it(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    judge = SessionLayout(session).judge
    [first, *_] = [json.loads(line) for line in judge.read_text(encoding="utf-8").splitlines()]
    with judge.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**first, "prompt": f"key {FAKE_KEY}"}) + "\n")
    live = _live(session)
    last = str(len(live.judge_calls) - 1)

    assert FAKE_KEY not in live.conversation(last)["prompt"]
    assert live.conversation(str(len(live.judge_calls))) is None
    assert live.conversation("0")["reply"] == first["reply"]
    assert _replay_at(session, first["at"] - 0.001).conversation("0") is None
    assert _replay_at(session, first["at"]).conversation("0")["at"] == first["at"]


def test_replay_delta_releases_decisions_and_resets_on_rewind(ran_session):
    watcher = _replay_at(ran_session, 0.0)
    times = sorted(set(watcher.streams[DECISION].times))
    watcher.clock.seek(times[1], paused=True)
    cursors: dict[str, int] = {}
    first = watcher.delta(cursors)
    assert {d["at"] for d in first["items"][DECISION]} == set(times[:2])
    watcher.clock.seek(times[2])
    assert {d["at"] for d in watcher.delta(cursors)["items"][DECISION]} == {times[2]}
    watcher.clock.seek(times[0])
    assert watcher.delta(cursors)["reset"] is True


def test_delta_sends_each_released_decision_once(ran_session):
    watcher = _live(ran_session)
    cursors: dict[str, int] = {}
    first = watcher.delta(cursors)["items"]
    assert first[DECISION] and cursors[DECISION] == len(first[DECISION])
    assert watcher.delta(cursors)["items"] == {}
    watcher.streams[DECISION].add({"kind": "late"}, time.time())
    assert [d["kind"] for d in watcher.delta(cursors)["items"][DECISION]] == ["late"]


def test_snapshot_says_where_the_artifact_list_is_cut(ran_session, monkeypatch):
    assert _live(ran_session).snapshot()["artifacts_cut_at"] is None
    monkeypatch.setattr(artifacts, "MAX_FILES", 2)
    snap = _live(ran_session).snapshot()
    assert (snap["artifact_count"], snap["artifacts_cut_at"]) == (2, 2)


def test_a_file_written_inside_the_index_window_is_listed_by_the_first_poll_after_it(
    ran_session, tmp_path, monkeypatch
):
    session = copy_of(ran_session, tmp_path)
    watcher = _live(session)
    decisions = SessionLayout(session).decisions
    last = decisions.read_text(encoding="utf-8").splitlines()[-1]
    with decisions.open("a", encoding="utf-8") as handle:
        handle.write(last + "\n")
    (session / "late.json").write_text("{}", encoding="utf-8")
    watcher.poll()
    assert "late.json" not in [a["path"] for a in watcher.artifacts_at()]

    monkeypatch.setattr(watcher_mod, "_INDEX_EVERY_SEC", 0.0)
    watcher.poll()

    assert "late.json" in [a["path"] for a in watcher.artifacts_at()]


def test_a_file_written_just_after_a_rebuild_on_a_change_is_listed_by_the_next_rebuild(
    ran_session, tmp_path, monkeypatch
):
    session = copy_of(ran_session, tmp_path)
    watcher = _live(session)
    monkeypatch.setattr(watcher_mod, "_INDEX_EVERY_SEC", 0.0)
    decisions = SessionLayout(session).decisions
    last = decisions.read_text(encoding="utf-8").splitlines()[-1]
    with decisions.open("a", encoding="utf-8") as handle:
        handle.write(last + "\n")
    watcher.poll()
    (session / "late.md").write_text("# report\n", encoding="utf-8")

    watcher.poll()

    assert "late.md" in [a["path"] for a in watcher.artifacts_at()]


def test_a_poll_that_fails_is_logged_once_and_shown_until_one_succeeds(ran_session, caplog, monkeypatch):
    watcher = _live(ran_session)

    def unreadable():
        raise PermissionError(13, "Permission denied", "MB-decisions.jsonl")

    monkeypatch.setattr(watcher.session, "new_decisions", unreadable)
    watcher._tick()
    watcher._tick()
    snap = watcher.snapshot(include_streams=False)
    error = snap["run"]["watcher_error"]
    assert error and "PermissionError" in error and {"level": "error", "text": error} in snap["badges"]
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and r.exc_info]
    assert len(warned) == 1, "logged with its traceback once, not on every tick"
    monkeypatch.undo()
    watcher._tick()
    assert watcher.snapshot(include_streams=False)["run"]["watcher_error"] is None


def test_a_first_poll_that_fails_is_a_badge_of_a_server_that_starts(ran_session, monkeypatch):
    def unreadable(self):
        raise PermissionError(13, "Permission denied", "MB-decisions.jsonl")

    served: list[dict] = []
    monkeypatch.setattr(RunSession, "new_decisions", unreadable)
    monkeypatch.setattr(
        InspectorServer,
        "serve_forever",
        lambda self, poll_interval=0.5: served.append(self.watcher.snapshot(include_streams=False)),
    )

    server_mod.serve(ran_session, ServeOptions(port=0))

    [snap] = served
    error = snap["run"]["watcher_error"]
    assert "PermissionError" in error and {"level": "error", "text": error} in snap["badges"]


def test_clock_range_speed_and_pause():
    clock = Clock(replay=True, speed=10.0)
    clock.set_range(100.0, 200.0)
    clock.seek(150.0, paused=True)
    assert clock.now() == 150.0
    clock.seek(500.0)
    assert clock.now() == 200.0
    assert Clock().info()["mode"] == "live"


def test_stream_keeps_time_order_for_late_items():
    s = Stream()
    s.add({"n": 2}, 2.0)
    s.add({"n": 1}, 1.0)
    s.add({"n": 3}, None)
    assert [i["n"] for i in s.items] == [1, 2, 3]
    assert s.released(1.5) == 1


def test_trimmed_stream_keeps_absolute_cursors():
    s = Stream()
    for i in range(5):
        s.add({"n": i}, float(i))
    s.trim(3)
    assert s.dropped == 2 and [i["n"] for i in s.items] == [2, 3, 4]
    assert s.released(10.0) == 5
    # A client holding cursor 4 gets exactly the one item it hasn't seen.
    assert [i["n"] for i in s.between(4, 5)] == [4]
    s.add({"n": 5}, 5.0)
    s.trim(3)
    assert s.released(10.0) == 6 and [i["n"] for i in s.between(5, 6)] == [5]
    assert [i["n"] for i in s.upto(4)] == [3]
