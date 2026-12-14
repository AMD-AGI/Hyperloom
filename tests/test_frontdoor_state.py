# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom session state``: the lines Hyperloom 1.x printed, filled from the engine's records.

The sessions here are made by hand in the shape the engine leaves one, as the deliverables' tests make theirs. The
figures are invented.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from hyperloom import cli
from hyperloom.frontdoor import deliver, session, state

#: The keys Hyperloom 1.x printed, in its order (its ``read_optimizer_state``), with ``session_id`` and
#: ``session_dir`` before them.
ONE_X_KEYS = [
    "session_id", "session_dir", "stop_reason", "baseline_tput", "cumulative_gain_validated", "current_best",
    "last_trace_analyze", "explore_last_round", "phase",
]  # fmt: skip


def _bench(per_gpu: float, gpus: int = 2) -> dict:
    return {"output_throughput": per_gpu, "output_throughput_total": per_gpu * gpus, "status": "ok"}


def _row(iteration: int, decision: str, metric: float) -> dict:
    """A row as the engine writes one: every value is text."""
    return {"iteration": str(iteration), "decision": decision, "metric": str(metric), "change": f"change {iteration}"}


def _event(seq: int, name: str, **more) -> dict:
    return {"schema": "arbor.event/1", "seq": seq, "at": "2027-01-15T00:10:00Z", "kind": "event", "name": name, **more}


def _write(files: dict) -> None:
    for path, document in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document if isinstance(document, str) else json.dumps(document))


def _session(tmp_path: Path) -> Path:
    """A session the front door made and the engine has written nothing into yet."""
    session_dir = tmp_path / "workspace" / "my-model" / "20270115T000000Z-abcd1234"
    _write({session_dir / "manifest.json": {
        "schema": session.MANIFEST_SCHEMA, "session_id": session_dir.name,
        "campaign": {"model": "/models/my-model", "framework": "vllm", "tp": 2, "max_hours": 1.5},
        "extended": [{"utc": "20270115T010000Z", "hours": 0.5}]}})  # fmt: skip
    return session_dir


def _measured(tmp_path: Path) -> Path:
    """The same session once the engine has a baseline, two kept changes of three, and a journal."""
    session_dir = _session(tmp_path)
    engine = session_dir / "engine"
    journal = [
        _event(1, "session_start", iteration=None),
        _event(2, "iteration_start", iteration=1),
        _event(3, "keep", iteration=2, metric=1100.0),
        _event(4, "revert", iteration=3, metric=1090.0),
        {**_event(5, "measure", iteration=None), "kind": "chapter", "status": "ok"},
        _event(6, "keep", iteration=5, metric=1200.0),
    ]
    _write({
        engine / "session.json": {"baseline": 1000.0, "iteration": 5, "lessons": [
            _row(0, "BASELINE", 1000.0), _row(2, "KEEP", 1100.0), _row(3, "REVERT", 1090.0), _row(5, "KEEP", 1200.0)]},
        engine / "root_baseline" / "bench_output.json": _bench(1000.0),
        engine / "iter_2" / "bench_output.json": _bench(1100.0),
        engine / "iter_5" / "bench_output.json": _bench(1200.0),
        engine / "baseline_accuracy.json": {"score": 0.88},
        engine / "iter_5" / "accuracy" / "accuracy.json": {"score": 0.87},
        engine / state.JOURNAL: "".join(json.dumps(entry) + "\n" for entry in journal),
    })  # fmt: skip
    return session_dir


def _finished(tmp_path: Path) -> Path:
    session_dir = _measured(tmp_path)
    engine = session_dir / "engine"
    end = {**_event(7, "end", iteration=5, reason="deadline", code=0), "outcome": "finished",
           "detail": "the campaign's time is up"}  # fmt: skip
    with (engine / state.JOURNAL).open("a") as journal:
        journal.write(json.dumps(end) + "\n")
    _write({
        engine / "exit.json": {"schema": "arbor.exit/1", "reason": "deadline", "outcome": "finished", "iteration": 5},
        engine / "launcher" / "launcher.json": {"launches": [
            {"n": 1, "started": "2027-01-15T00:00:00Z", "ended": "2027-01-15T01:30:00Z"}]},
    })  # fmt: skip
    return session_dir


def _keys(lines: list[str]) -> list[str]:
    """The keys of the ``key: value`` lines, up to the blank line before the journal."""
    return [line.split(":", 1)[0] for line in lines[: lines.index("")]]


def test_a_finished_session_is_said_in_1x_s_lines_and_order(tmp_path, capsys):
    session_dir = _finished(tmp_path)
    assert cli.main(["session", "state", str(session_dir), "--lifecycle-limit", "3"]) == 0
    out = capsys.readouterr()
    lines = out.out.rstrip("\n").split("\n")
    assert out.err == ""
    assert _keys(lines)[: len(ONE_X_KEYS)] == ONE_X_KEYS, "1.x's keys first, in 1.x's order"
    assert lines[:9] == [
        f"session_id: {session_dir.name}",
        f"session_dir: {session_dir}",
        "stop_reason: deadline",
        "baseline_tput: 2000.0",
        "cumulative_gain_validated: None",
        "current_best: {'throughput': 2400.0, 'accuracy': 0.87, 'gain_pct': 20.0}",
        "last_trace_analyze: None",
        "explore_last_round: None",
        "phase: CLOSED",
    ]
    assert lines[9:13] == ["run: ended", "outcome: finished", "iteration: 5", "keeps: 2"]
    assert lines[13:15] == ["hours_run: 1.50", "hours_left: 0.50"], "of the two hours the campaign was given"
    assert lines[15:17] == ["", "--- lifecycle (last 3 of 7) ---"]
    assert lines[17:] == [
        "#5 measure [chapter] ok",
        "#6 keep [event] - -> iteration=5 metric=1200.0",
        "#7 end [event] finished [the campaign's time is up] -> iteration=5 reason=deadline code=0",
    ]


def test_a_session_whose_job_still_runs_says_its_phase_and_no_end(tmp_path, capsys):
    session_dir = _measured(tmp_path)
    engine = session_dir / "engine"
    _write({
        engine / "heartbeat.json": {"epoch": time.time(), "phase": "bench", "iteration": 6},
        engine / "launcher" / "launcher.json": {"launches": [{"n": 1, "started": "2027-01-15T00:00:00Z"}]},
    })  # fmt: skip
    assert state.main([str(session_dir)]) == 0
    said = dict(
        line.split(": ", 1) for line in capsys.readouterr().out.split("\n") if ": " in line and not line.startswith("#")
    )
    assert (said["stop_reason"], said["outcome"], said["phase"], said["run"]) == ("None", "None", "bench", "running")
    assert said["iteration"] == "5", "the last iteration with a row; the heartbeat's is the one in flight"


def test_an_end_one_of_a_running_job_s_commands_wrote_does_not_close_the_session(tmp_path, capsys):
    """A job runs several of the engine's commands, and each writes its end before the next starts."""
    session_dir = _measured(tmp_path)
    engine = session_dir / "engine"
    _write({
        engine / "exit.json": {"schema": "arbor.exit/1", "reason": "ordered", "outcome": "handed_over", "iteration": 5},
        engine / "heartbeat.json": {"epoch": time.time(), "phase": "agent", "iteration": 6},
        engine / "launcher" / "launcher.json": {"launches": [{"n": 1, "started": "2027-01-15T00:00:00Z"}]},
    })  # fmt: skip
    assert state.main([str(session_dir)]) == 0
    said = dict(
        line.split(": ", 1) for line in capsys.readouterr().out.split("\n") if ": " in line and not line.startswith("#")
    )
    assert (said["stop_reason"], said["outcome"], said["phase"], said["run"]) == ("None", "None", "agent", "running")


def test_a_job_that_wrote_nothing_for_long_is_gone(tmp_path, capsys):
    session_dir = _measured(tmp_path)
    engine = session_dir / "engine"
    record = engine / "launcher" / "launcher.json"
    _write({engine / "heartbeat.json": {"epoch": time.time() - 3600, "phase": "bench", "iteration": 6},
            record: {"launches": [{"n": 1, "started": "2027-01-15T00:00:00Z"}]}})  # fmt: skip
    import os

    os.utime(record, (time.time() - 3600, time.time() - 3600))
    assert state.main([str(session_dir)]) == 0
    assert "run: gone\n" in capsys.readouterr().out


def test_a_session_the_engine_has_not_written_yet_prints_none_as_1x_did_for_a_missing_value(tmp_path, capsys):
    session_dir = _session(tmp_path)
    assert state.main([str(session_dir)]) == 0
    lines = capsys.readouterr().out.rstrip("\n").split("\n")
    assert _keys(lines)[: len(ONE_X_KEYS)] == ONE_X_KEYS
    assert [line.split(": ", 1)[1] for line in lines[2:13]] == ["None"] * 10 + ["0"], "nothing is known, and no keep"
    assert lines[13:15] == ["hours_run: 0.00", "hours_left: 2.00"], "its --max-hours and what it was given since"
    assert lines[-1] == "--- lifecycle (last 0 of 0) ---"


def test_a_directory_that_holds_no_session_is_refused_in_one_line(tmp_path, capsys):
    assert cli.main(["session", "state", str(tmp_path)]) == 2
    out = capsys.readouterr()
    assert out.out == "" and out.err == f"hyperloom session state: {tmp_path} holds no session (no manifest.json)\n"


def test_without_a_directory_1x_s_pin_names_the_session_and_else_it_is_asked_for(tmp_path, capsys, monkeypatch):
    session_dir = _finished(tmp_path)
    monkeypatch.delenv(deliver.ENV_SESSION, raising=False)
    assert cli.main(["session", "state"]) == 2
    out = capsys.readouterr()
    assert out.out == "" and out.err.count("\n") == 1 and deliver.ENV_SESSION in out.err
    monkeypatch.setenv(deliver.ENV_SESSION, f" {session_dir}\n")
    assert cli.main(["session", "state"]) == 0
    assert f"session_dir: {session_dir}\n" in capsys.readouterr().out


def test_the_journal_s_tail_is_as_long_as_asked_and_a_half_written_line_is_passed_over(tmp_path, capsys):
    session_dir = _finished(tmp_path)
    with (session_dir / "engine" / state.JOURNAL).open("a") as journal:
        journal.write('{"schema": "arbor.event/1", "seq": 8, "na')
    assert len(state.journal(session_dir / "engine")) == 7
    for limit, shown in ((0, 0), (-4, 0), (2, 2), (100, 7)):
        assert state.main([str(session_dir), "--lifecycle-limit", str(limit)]) == 0
        lines = capsys.readouterr().out.rstrip("\n").split("\n")
        at = lines.index(f"--- lifecycle (last {shown} of 7) ---")
        assert len(lines) - at - 1 == shown


def test_it_reads_and_writes_nothing(tmp_path, capsys):
    session_dir = _finished(tmp_path)

    def snapshot() -> dict:
        return {str(p.relative_to(session_dir)): p.read_bytes() for p in sorted(session_dir.rglob("*")) if p.is_file()}

    before = snapshot()
    assert state.main([str(session_dir)]) == 0
    capsys.readouterr()
    assert snapshot() == before
