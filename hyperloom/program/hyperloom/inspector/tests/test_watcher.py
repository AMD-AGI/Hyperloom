# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from hyperloom.blackboard.tests.factories import FakeClock, intent, request, result
from hyperloom.blackboard.tests.sessions import Writers
from hyperloom.common.owner_scope import local_owner_scope
from hyperloom.contracts.blackboard import Role
from hyperloom.contracts.blackboard.records import RESOURCES_RELATIVE_PATH
from hyperloom.inspector import artifacts, host
from hyperloom.inspector import server as server_mod
from hyperloom.inspector import watcher as watcher_mod
from hyperloom.inspector.server import InspectorServer, ServeOptions
from hyperloom.inspector.session import RunSession
from hyperloom.inspector.tests.conftest import FAKE_KEY, copy_of
from hyperloom.inspector.watcher import (
    BOARD_PENDING,
    DECISION,
    METRICS,
    NO_CLAIMS_IN_REPLAY,
    Clock,
    Stream,
    Watcher,
    WatchOptions,
)
from hyperloom.session.layout import SessionLayout
from hyperloom.session.processes import SCHEDULER_BRANCH, ProcessRecord
from hyperloom_common import amd_smi
from hyperloom_common.amd_smi import AmdSmiError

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
    assert "late.json" not in [a["path"] for a in watcher.artifacts_at(watcher.clock.now())]

    monkeypatch.setattr(watcher_mod, "_INDEX_EVERY_SEC", 0.0)
    watcher.poll()

    assert "late.json" in [a["path"] for a in watcher.artifacts_at(watcher.clock.now())]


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

    assert "late.md" in [a["path"] for a in watcher.artifacts_at(watcher.clock.now())]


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


#: An ownership scope of a pod that is gone: another boot, so none of its pids is a process of this environment.
ANOTHER_POD = "0" * 32 + ":1:1"


def record_scheduler(session: Path, pid: int, started_at: float, scope: str | None = None) -> None:
    """Record a scheduler in the session's pid file as a leg of the run does."""
    scope = local_owner_scope() if scope is None else scope
    record = ProcessRecord(pid, pid, started_at, SCHEDULER_BRANCH, ("hyperloom", "run"), scope)
    with SessionLayout(session).pids.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record)) + "\n")


def _stop_session(session: Path, at: float) -> None:
    stop = {"at": at, "kind": "session_stop", "reason": "deadline", "branch": "", "detail": {}}
    with SessionLayout(session).decisions.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(stop) + "\n")


def test_a_resumed_leg_runs_on_past_the_first_leg_s_stop_and_ends_with_its_own(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    watcher = _live(session)
    assert watcher.snapshot()["run"]["end"]["recorded"], "the first leg stopped and closed"

    second_leg = time.time()
    record_scheduler(session, os.getpid(), second_leg)
    watcher.poll()
    run = watcher.snapshot()["run"]
    assert run["scheduler"] == {"started_at": second_leg, "state": "running"} and run["end"] is None

    _stop_session(session, second_leg + 1)
    watcher.poll()
    assert watcher.snapshot()["run"]["end"] == {"at": second_leg + 1, "recorded": True}


def test_a_scheduler_that_exited_without_a_stop_or_report_ended_the_run_at_no_recorded_time(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    exited = subprocess.Popen(["true"])
    exited.wait()
    started = time.time()
    record_scheduler(session, exited.pid, started)
    phase = {"at": started + 5, "kind": "phase", "reason": "explore", "branch": "", "detail": {}}
    with SessionLayout(session).decisions.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(phase) + "\n")
    judge = SessionLayout(session).judge
    [first, *_] = [json.loads(line) for line in judge.read_text(encoding="utf-8").splitlines()]
    with judge.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**first, "at": started + 8}) + "\n")

    run = _live(session).snapshot()["run"]

    assert run["scheduler"] == {"started_at": started, "state": "ended"}
    assert run["end"] == {"at": started + 8, "recorded": False}, (
        "a judge call after its last decision is its last activity"
    )


LATE = "late"


def _close_then_request_late(session: Path, scheduler_pid: int) -> Writers:
    """Record a scheduler of *scheduler_pid* started now, close the report just after, and request :data:`LATE` just
    after the close, as the concurrency sweep after the close or a ``conc-sweep`` started from a second process does.
    The writers returned write on from there."""
    started = time.time()
    record_scheduler(session, scheduler_pid, started)
    layout = SessionLayout(session)
    report = json.loads(layout.report.read_text(encoding="utf-8"))
    layout.report.write_text(json.dumps({**report, "closed_at": started + 0.01}), encoding="utf-8")
    writers = Writers(layout.blackboard, FakeClock(started + 0.02))
    asyncio.run(writers.as_role(Role.TOOLBOX).write_request(request(LATE, intent("b01", "c1"))))
    return writers


def _late(snap: dict) -> tuple[dict, dict]:
    [test] = [t for t in snap["tests"] if t["request_id"] == LATE]
    [bar] = [b for b in snap["timeline"]["bars"] if b["request_id"] == LATE]
    return test, bar


def test_a_test_requested_after_the_close_keeps_a_running_scheduler_s_run_going_and_its_result_ends_it(
    ran_session, tmp_path
):
    session = copy_of(ran_session, tmp_path)
    scheduler = subprocess.Popen(["sleep", "600"])
    try:
        writers = _close_then_request_late(session, scheduler.pid)
        watcher = _live(session)
        snap = watcher.snapshot()
        assert snap["run"]["scheduler"]["state"] == "running" and snap["run"]["end"] is None
        assert _late(snap)[0]["health"] == "in_flight"

        writers.clock.advance(60)
        asyncio.run(writers.as_role(Role.TOOLBOX).write_result(result(LATE)))
    finally:
        scheduler.kill()
        scheduler.wait()
    watcher.poll()
    snap = watcher.snapshot()

    test, _ = _late(snap)
    assert test["health"] == "ok"
    assert snap["run"]["end"] == {"at": test["measured_at"], "recorded": True}, "the run ends once its last test did"


def test_a_test_requested_after_the_run_ended_stays_in_flight_and_its_bar_runs_to_the_clock(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    exited = subprocess.Popen(["true"])
    exited.wait()
    _close_then_request_late(session, exited.pid)
    closed_at = json.loads(SessionLayout(session).report.read_text(encoding="utf-8"))["closed_at"]

    watcher = _live(session)
    before = time.time()
    snap = watcher.snapshot()

    assert snap["run"]["end"] == {"at": closed_at, "recorded": True}
    test, bar = _late(snap)
    assert test["health"] == "in_flight" and before <= bar["end"] <= time.time()
    replay = _replay_at(session, float("inf")).snapshot()
    test, bar = _late(replay)
    assert replay["run"]["report"] is not None and test["health"] == "in_flight"
    assert bar["end"] == replay["clock"]["now"]


def test_a_scheduler_of_another_environment_ends_the_run_only_at_a_report_after_its_start_and_is_not_sampled(
    ran_session, tmp_path, monkeypatch
):
    session = copy_of(ran_session, tmp_path)
    closed_at = json.loads(SessionLayout(session).report.read_text(encoding="utf-8"))["closed_at"]
    record_scheduler(session, os.getpid(), closed_at - 0.5, ANOTHER_POD)
    monkeypatch.setattr(host, "read_host", lambda: pytest.fail("sampled this machine for a run elsewhere"))

    watcher = _live(session)

    run = watcher.snapshot()["run"]
    assert run["scheduler"] == {"started_at": closed_at - 0.5, "state": "unknown: other environment"}
    assert run["end"] == {"at": closed_at, "recorded": True} and watcher.streams[METRICS].items == []

    record_scheduler(session, os.getpid(), closed_at + 10, ANOTHER_POD)
    watcher.poll()
    assert watcher.snapshot()["run"]["end"] is None, "a leg with no stop or report after its start ends nothing"


def test_a_failing_amd_smi_is_logged_once_and_shown_as_a_badge_until_it_answers(ran_session, monkeypatch, caplog):
    failure = "amd-smi exited 1: driver not loaded"

    def failing():
        raise AmdSmiError(failure)

    monkeypatch.setattr(host, "gpu_metrics", failing)
    watcher = Watcher(ran_session)
    with caplog.at_level(logging.WARNING):
        watcher.poll()
        watcher._last_sample = 0.0
        watcher.poll()
    assert len([r for r in caplog.records if failure in r.getMessage()]) == 1
    assert {"level": "warning", "text": f"GPU metrics unavailable: {failure}"} in watcher.snapshot()["badges"]
    assert [m["gpus"] for m in watcher.streams[METRICS].items] == [[], []]

    monkeypatch.setattr(host, "gpu_metrics", tuple)
    watcher._last_sample = 0.0
    watcher.poll()
    assert "GPU metrics" not in str(watcher.snapshot()["badges"])


@pytest.mark.parametrize("unread", ["usage", "mem_usage"])
def test_a_card_whose_amd_smi_section_reads_n_a_lacks_those_figures_and_the_sample_is_kept(monkeypatch, unread):
    card = {
        "gpu": 0,
        "usage": {"gfx_activity": {"value": 37, "unit": "%"}},
        "mem_usage": {"used_vram": {"value": 1024, "unit": "MB"}, "total_vram": {"value": 196592, "unit": "MB"}},
    }
    answer = json.dumps([card, {**card, "gpu": 1, unread: "N/A"}])
    monkeypatch.setattr(host.shutil, "which", lambda name: f"/opt/rocm/bin/{name}")
    monkeypatch.setattr(amd_smi.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, answer, ""))

    sample = host.read_host()

    read = host.GpuReading(37.0, 1024.0, 196592.0)
    partial = host.GpuReading(None, 1024.0, 196592.0) if unread == "usage" else host.GpuReading(37.0, None, None)
    assert sample.gpu_problem is None and sample.gpus == (read, partial)


def test_a_page_request_does_not_wait_for_amd_smi(ran_session, monkeypatch):
    running, release = threading.Event(), threading.Event()

    def slow():
        running.set()
        release.wait(10)
        return ()

    monkeypatch.setattr(host, "gpu_metrics", slow)
    watcher = Watcher(ran_session)
    poller = threading.Thread(target=watcher.poll)
    poller.start()
    try:
        assert running.wait(10)
        assert watcher.lock.acquire(timeout=1), "the watcher lock is held while amd-smi runs"
        watcher.lock.release()
    finally:
        release.set()
        poller.join(10)
    assert len(watcher.streams[METRICS].items) == 1


def test_the_agent_runner_s_rows_are_shown_and_a_replay_shows_none_written_after_its_clock(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    replay = _replay_at(session, 0.0)
    middle = (replay.clock.start + replay.clock.end) / 2
    specialist = {"kind": "specialist_resources", "task_id": "b01", "peak_rss_bytes": 7, "ts_unix": middle}
    container = {"kind": "container_resources", "oom_kill": 0, "ts_unix": replay.clock.end}
    rows = SessionLayout(session).logs / RESOURCES_RELATIVE_PATH
    rows.parent.mkdir(parents=True, exist_ok=True)
    rows.write_text("".join(json.dumps(row) + "\n" for row in (specialist, container)), encoding="utf-8")

    def shown(watcher, clock):
        watcher.clock.seek(clock, paused=True)
        watcher.poll()
        return watcher.snapshot()["agent_resources"]

    none = {"unreadable": None}
    assert shown(replay, middle - 1) == {"specialists": [], "container": None, **none}
    assert shown(replay, middle) == {"specialists": [specialist], "container": None, **none}
    live = _live(session).snapshot()["agent_resources"]
    assert live == {"specialists": [specialist], "container": container, **none}


def test_a_runner_file_the_inspector_cannot_open_is_an_error_badge_naming_it_until_it_can(ran_session, tmp_path):
    session = copy_of(ran_session, tmp_path)
    rows = SessionLayout(session).logs / RESOURCES_RELATIVE_PATH
    rows.parent.mkdir(parents=True, exist_ok=True)
    # A directory in the file's place: no account, root included, can open it as a file.
    rows.mkdir()
    watcher = _live(session)

    snap = watcher.snapshot()
    [badge] = [b for b in snap["badges"] if b["level"] == "error" and str(rows) in b["text"]]
    assert "Is a directory" in badge["text"] and snap["tests"], "the rest of the session is shown"
    assert snap["agent_resources"] == {"specialists": [], "container": None, "unreadable": badge["text"]}
    rows.rmdir()
    rows.write_text("", encoding="utf-8")
    watcher.poll()
    snap = watcher.snapshot()
    assert snap["agent_resources"] == {"specialists": [], "container": None, "unreadable": None}
    assert badge not in snap["badges"]
