# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The harness's marks in the session's trace (arbor/cli/iterate.py ``_trace_mark``): made in the driver's own
process, on a thread of its own, so that a mark costs no start of an interpreter and is not lost where one is slow.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import arbor
from arbor.cli import iterate

ROOT = Path(arbor.__file__).resolve().parents[1]


@pytest.fixture
def trace(tmp_path, monkeypatch):
    """A session whose trace the tracer writes to, and the rows of its events file."""
    session = tmp_path / "session"
    (session / "reports" / "trace").mkdir(parents=True)
    monkeypatch.setenv("ARBOR_SESSION_DIR", str(session))
    events = session / "reports" / "trace" / "events.jsonl"

    def rows() -> list[dict]:
        return [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []

    return events, rows


def test_each_mark_of_an_iteration_is_recorded_with_no_process_started_and_nothing_said(trace, monkeypatch, capsys):
    """Run as a process, a mark was lost wherever an interpreter took longer to start than the mark was given.
    The marks of an iteration start no process at all. (The one at a session's start still asks git for the
    checkout's commit, as it did inside that process.)"""
    _events, rows = trace

    def no_process(*a, **k):
        raise AssertionError("a mark of an iteration starts no process")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    iterate._trace_mark(ROOT, ["branch", "--iter", "3", "--tier", "config", "--hypothesis", "a wider batch"])
    iterate._trace_mark(ROOT, ["gate", "--iter", "3", "--decision", "KEEP", "--metric-value", "2.5"])
    iterate._trace_mark(ROOT, ["escalation", "--iter", "4", "--null-streak", "2"])

    got = rows()
    assert [(row["event"], row["kind"], row["iteration"]) for row in got] == [
        ("mark", "branch", 3),
        ("mark", "gate", 3),
        ("mark", "escalation", 4),
    ]
    assert (got[0]["tier"], got[0]["hypothesis"]) == ("config", "a wider batch")
    assert (got[1]["decision"], got[1]["tput"], got[2]["null_streak"]) == ("KEEP", 2.5, 2)
    said = capsys.readouterr()
    assert said.out == "" and said.err == "", "the tracer's own lines are said to nobody, as when it was a process"


def test_a_mark_the_tracer_refuses_or_cannot_make_never_fails_the_caller(trace, tmp_path, caplog, capsys):
    _events, rows = trace
    with caplog.at_level(logging.DEBUG, logger=iterate.__name__):
        iterate._trace_mark(ROOT, ["branch", "--tier", "no-such-tier"])  # the tracer's parser exits on it
        iterate._trace_mark(tmp_path / "no-checkout", ["branch", "--iter", "1"])  # no tracer there to load
    capsys.readouterr()  # the parser's own words on standard error

    assert rows() == []
    lost = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG and r.getMessage().startswith("the session tracer's mark was not recorded: ")
    ]
    assert [said.split(": ", 1)[1].splitlines()[0] for said in lost] == ["SystemExit", "FileNotFoundError"]
    assert all("  File " in said for said in lost), "each with the frames the error passed through"


def test_a_mark_that_fails_records_the_error_s_type_and_its_frames_and_none_of_its_words(
    trace, monkeypatch, caplog, capsys
):
    """A mark is given what a turn wrote (a hypothesis, a change's description) before the tracer redacts it, and
    an error raised on it can quote it. So the record of a mark that failed holds the error's type and where it
    came from, never its words. Here the redaction itself fails, with the text it was given in its error's words."""
    _events, rows = trace
    planted = "PLANTED-words-of-a-turn"

    def raising(text):
        raise ValueError(f"could not handle: {text}")

    monkeypatch.setattr(iterate._tracer(ROOT), "redact", raising)
    with caplog.at_level(logging.DEBUG, logger=iterate.__name__):
        iterate._trace_mark(ROOT, ["branch", "--iter", "3", "--tier", "config", "--hypothesis", f"try {planted}"])

    assert rows() == []
    said = capsys.readouterr()
    assert planted not in caplog.text + said.out + said.err
    (lost,) = [r for r in caplog.records if r.getMessage().startswith("the session tracer's mark was not recorded")]
    assert "ValueError" in lost.getMessage() and "handle_mark" in lost.getMessage(), "its type and its frames"
    assert not lost.exc_info, "no traceback rides the record: its last line is the error with its words"


def test_a_mark_that_waits_for_the_trace_file_s_lock_holds_the_caller_no_longer_than_its_bound(
    trace, monkeypatch, caplog
):
    """The tracer writes under the file's lock. A mark that waits for it is left to end by itself, and its row
    carries the time the mark was made."""
    events, rows = trace
    events.write_text("")
    monkeypatch.setattr(iterate, "MARK_SECONDS", 0.3)
    lock, stamped = {"held": True}, []

    def stamp() -> str:  # the tracer's clock: notes whether the lock was held when the mark's time was taken
        stamped.append(lock["held"])
        return "2026-01-01T00:00:00+00:00"

    monkeypatch.setattr(iterate._tracer(ROOT), "now_iso", stamp)
    with open(events, "a") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        began = time.monotonic()
        with caplog.at_level(logging.DEBUG, logger=iterate.__name__):
            iterate._trace_mark(ROOT, ["branch", "--iter", "7"])
        waited = time.monotonic() - began
        assert 0.3 <= waited < 5, "the caller went on at the bound"
        assert rows() == [] and any("had not ended" in r.getMessage() for r in caplog.records)
        lock["held"] = False
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
    deadline = time.monotonic() + 10
    while not rows() and time.monotonic() < deadline:
        time.sleep(0.05)

    (row,) = rows()
    assert (row["kind"], row["iteration"]) == ("branch", 7)
    assert stamped == [True], "the row's time is the time the mark was made, not the time it was written"


#: A driver that makes one mark and ends: the mark's bound is short, so the driver is at its end while the mark waits.
DRIVER = (
    "import sys; from pathlib import Path; from arbor.cli import iterate; "
    "iterate.MARK_SECONDS = 0.3; iterate._trace_mark(Path(sys.argv[1]), ['branch', '--iter', '7'])"
)


def test_a_driver_whose_mark_still_waits_for_the_lock_ends_all_the_same(trace):
    """The mark's thread is a daemon: a process that is done does not wait for a mark that waits for the trace
    file's lock. That mark is lost, as one was whose process was ended at its bound."""
    events, rows = trace
    events.write_text("")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])))
    with open(events, "a") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        ended = subprocess.run(  # raises when the driver has not ended in the time given, the lock still held
            [sys.executable, "-c", DRIVER, str(ROOT)], cwd=ROOT, env=env, timeout=60, capture_output=True, text=True
        )
        assert ended.returncode == 0, ended.stderr
        assert rows() == [], "the lock was held to the driver's end, so its mark was not written"
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
