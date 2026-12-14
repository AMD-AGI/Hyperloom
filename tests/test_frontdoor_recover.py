# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom recover``: Hyperloom 1.x's command and lines, on the engine's records.

The sessions here are made by hand in the shape the engine leaves one, as the deliverables' tests make theirs. The
figures are invented.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from hyperloom import cli
from hyperloom.frontdoor import deliver, recover, session

DELIVERABLES = ["session_breakdown.json", "reports/final.json", "reports/final.md", "current_setting.sh"]


def _bench(per_gpu: float, gpus: int = 2) -> dict:
    return {"output_throughput": per_gpu, "output_throughput_total": per_gpu * gpus, "status": "ok"}


def _row(iteration: int, decision: str, metric: float) -> dict:
    """A row as the engine writes one: every value is text."""
    return {"iteration": str(iteration), "decision": decision, "metric": str(metric), "change": f"change {iteration}"}


def _stamp(epoch: float) -> str:
    """A time as the engine writes one."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _write(files: dict) -> None:
    for path, document in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document if isinstance(document, str) else json.dumps(document))


def _prepared(tmp_path: Path) -> Path:
    """A session the front door made, which no job has run yet."""
    session_dir = (tmp_path / "workspace" / "my-model" / "20270115T000000Z-abcd1234").resolve()
    _write({
        session_dir / "manifest.json": {
            "schema": session.MANIFEST_SCHEMA, "session_id": session_dir.name, "created_utc": "20270115T000000Z",
            "hyperloom_version": "2.0.0.dev0", "model": "/models/my-model", "framework": "vllm", "gpu_type": "a-gpu",
            "campaign": {"model": "/models/my-model", "framework": "vllm", "tp": 2, "conc": 8, "isl": 1024,
                         "osl": 512, "max_hours": 1.5, "target_tput": None, "max_model_len": 8192},
            "recorded": {}, "noted": [], "user_data_path": str(tmp_path / "workspace"),
            "engine": {"root": "/engine", "commit": "0123abcd"},
            "starts": [{"utc": "20270115T000000Z", "pid": 4242, "argv": []}]},
        session_dir / "engine_config.json": {
            "model_name": "my-model", "server_flags": "--max-num-seqs 256", "server_env": {"A": "1"}},
    })  # fmt: skip
    return session_dir


def _measured(tmp_path: Path) -> Path:
    """The same session once a job, started two hours ago, has measured a baseline and kept one change of two.
    The job has not ended."""
    session_dir = _prepared(tmp_path)
    engine = session_dir / "engine"
    _write({
        engine / "session.json": {"baseline": 1000.0, "best_metric": 1100.0, "metric_name": "output_throughput",
                                  "metric_direction": "max", "iteration": 3, "start_epoch": 1799971200.0, "lessons": [
            _row(0, "BASELINE", 1000.0), _row(2, "KEEP", 1100.0), _row(3, "REVERT", 1090.0)]},
        engine / "root_baseline" / "bench_output.json": _bench(1000.0),
        engine / "iter_2" / "bench_output.json": _bench(1100.0),
        engine / "workspace_config.json": {"workspace_config": {
            "server_flags": "--max-num-seqs 256 --block-size 32", "server_env": {"A": "2"}}},
        engine / "launcher" / "launcher.json": {"launches": [{"n": 1, "started": _stamp(time.time() - 7200)}]},
    })  # fmt: skip
    return session_dir


def _killed(tmp_path: Path) -> Path:
    """Its job was killed an hour ago, an hour into its run: no end was written, and nothing since."""
    session_dir = _measured(tmp_path)
    engine = session_dir / "engine"
    _write({engine / "heartbeat.json": {"epoch": time.time() - 3600, "phase": "bench", "iteration": 4}})
    os.utime(engine / "launcher" / "launcher.json", (time.time() - 3600, time.time() - 3600))
    return session_dir


def _ended(tmp_path: Path, outcome: str = "finished", reason: str = "deadline") -> Path:
    """Its job ended after an hour and a half, all the campaign's hours, and the engine wrote how. The front door
    has written no report."""
    session_dir = _measured(tmp_path)
    engine = session_dir / "engine"
    _write({
        engine / "exit.json": {"schema": "arbor.exit/1", "reason": reason, "outcome": outcome, "iteration": 3},
        engine / "launcher" / "launcher.json": {"launches": [
            {"n": 1, "started": "2027-01-15T00:00:00Z", "ended": "2027-01-15T01:30:00Z"}]},
    })  # fmt: skip
    return session_dir


def _finished(tmp_path: Path) -> Path:
    """A campaign that ended as it should, with its reports written after its end."""
    session_dir = _ended(tmp_path)
    deliver.write(session_dir)
    return session_dir


def _snapshot(session_dir: Path) -> dict:
    return {str(p.relative_to(session_dir)): p.read_bytes() for p in sorted(session_dir.rglob("*")) if p.is_file()}


def _lines(capsys) -> list[str]:
    out = capsys.readouterr()
    assert out.err == ""
    return out.out.rstrip("\n").split("\n")


def test_a_session_that_looks_complete_is_left_as_it_is_in_1x_s_lines(tmp_path, capsys):
    session_dir = _finished(tmp_path)
    before = _snapshot(session_dir)
    assert cli.main(["recover", "--session-dir", str(session_dir)]) == 0
    assert _lines(capsys) == [
        f"recover           : {session_dir}",
        "  close_sequence_done=True breakdown_exists=True",
        "  -> already complete (close sequence done and breakdown built); pass --force to rebuild anyway.",
        "  campaign          : ended: finished (deadline)",
        "  its hours         : 1.5 run of 1.5, 0.0 left",
    ]
    assert _snapshot(session_dir) == before, "nothing is written"


def test_force_rebuilds_a_complete_session_through_the_front_door_s_writer(tmp_path, capsys):
    session_dir = _finished(tmp_path)
    (session_dir / "reports" / "final.md").unlink()
    assert cli.main(["recover", "--session-dir", str(session_dir), "--force", "-v"]) == 0
    assert _lines(capsys) == [
        f"recover           : {session_dir}",
        "  close_sequence_done=True breakdown_exists=True",
        f"  rebuilt breakdown : {session_dir / 'session_breakdown.json'}",
        *(f"  wrote             : {session_dir / name}" for name in DELIVERABLES[1:]),
        "  campaign          : ended: finished (deadline)",
        "  its hours         : 1.5 run of 1.5, 0.0 left",
    ]
    assert (session_dir / "reports" / "final.md").is_file()


def test_a_session_whose_job_was_killed_gets_its_reports_and_the_command_that_carries_it_on(tmp_path, capsys):
    session_dir = _killed(tmp_path)
    assert recover.main(["--session-dir", str(session_dir)]) == 0
    lines = _lines(capsys)
    assert lines[:3] == [
        f"recover           : {session_dir}",
        "  close_sequence_done=False breakdown_exists=False",
        f"  rebuilt breakdown : {session_dir / 'session_breakdown.json'}",
    ]
    assert lines[-3:] == [
        "  campaign          : its last job is gone: it wrote no end, and nothing for 15 minutes",
        "  its hours         : 1.0 run of 1.5, 0.5 left",
        f"  to carry it on    : hyperloom optimize --resume-from {session_dir}",
    ]
    assert all((session_dir / name).is_file() for name in DELIVERABLES)
    document = json.loads((session_dir / "session_breakdown.json").read_text())
    assert document["outcome"]["variants"]["kept"] == 1, "what the killed job had kept is in the report"


def test_an_end_the_reports_do_not_have_yet_is_rebuilt_without_force(tmp_path, capsys):
    """The engine wrote its end and the front door was killed before it wrote the reports: the breakdown that is
    there is an earlier job's."""
    session_dir = _finished(tmp_path)
    earlier = time.time() - 600
    os.utime(session_dir / "session_breakdown.json", (earlier, earlier))
    assert recover.main(["--session-dir", str(session_dir)]) == 0
    lines = _lines(capsys)
    assert lines[1:3] == [
        "  close_sequence_done=True breakdown_exists=True",
        f"  rebuilt breakdown : {session_dir / 'session_breakdown.json'}",
    ]
    assert (session_dir / "session_breakdown.json").stat().st_mtime > earlier + 300


def test_an_end_with_no_report_at_all_is_rebuilt_and_a_broken_end_can_be_carried_on(tmp_path, capsys):
    session_dir = _ended(tmp_path, outcome="broken", reason="aborted")
    assert recover.main(["--session-dir", str(session_dir)]) == 0
    lines = _lines(capsys)
    assert lines[1] == "  close_sequence_done=True breakdown_exists=False"
    assert lines[-3:] == [
        "  campaign          : ended: broken (aborted)",
        "  its hours         : 1.5 run of 1.5, 0.0 left; --extend-hours H on a resume gives it more",
        f"  to carry it on    : hyperloom optimize --resume-from {session_dir}",
    ]
    assert all((session_dir / name).is_file() for name in DELIVERABLES)


def test_a_session_whose_job_still_runs_is_left_to_that_job_unless_forced(tmp_path, capsys):
    session_dir = _measured(tmp_path)
    _write({session_dir / "engine" / "heartbeat.json": {"epoch": time.time(), "phase": "bench", "iteration": 4}})
    before = _snapshot(session_dir)
    assert recover.main(["--session-dir", str(session_dir)]) == 0
    lines = _lines(capsys)
    assert lines[2].startswith("  -> its job still runs") and "--force" in lines[2]
    assert lines[3:] == ["  campaign          : its job still runs", "  its hours         : 2.0 run of 1.5, 0.0 left"]
    assert _snapshot(session_dir) == before
    assert recover.main(["--session-dir", str(session_dir), "--force"]) == 0
    assert _lines(capsys)[2] == f"  rebuilt breakdown : {session_dir / 'session_breakdown.json'}"


def test_an_end_one_of_a_running_job_s_commands_wrote_is_not_the_session_s_close(tmp_path, capsys):
    """A job runs several of the engine's commands, and each writes its end before the next starts."""
    session_dir = _measured(tmp_path)
    engine = session_dir / "engine"
    _write({
        engine / "exit.json": {"schema": "arbor.exit/1", "reason": "ordered", "outcome": "handed_over", "iteration": 3},
        engine / "heartbeat.json": {"epoch": time.time(), "phase": "agent", "iteration": 4},
    })  # fmt: skip
    deliver.write(session_dir)
    before = _snapshot(session_dir)
    assert recover.main(["--session-dir", str(session_dir)]) == 0
    lines = _lines(capsys)
    assert lines[1] == "  close_sequence_done=False breakdown_exists=True"
    assert lines[2].startswith("  -> its job still runs") and lines[3] == "  campaign          : its job still runs"
    assert _snapshot(session_dir) == before


def test_a_handed_over_campaign_is_said_to_be_carried_on_by_the_next_job(tmp_path, capsys):
    session_dir = _ended(tmp_path, outcome="handed_over", reason="handover")
    launcher = session_dir / "engine" / "launcher"
    _write({
        launcher / "launcher.json": {"launches": [{
            "n": 1, "started": "2027-01-15T00:00:00Z", "ended": "2027-01-15T01:30:00Z", "handed_over": {"at": "x"}}]},
        launcher / "handover.json": {"checkpoint": "c1"},
    })  # fmt: skip
    deliver.write(session_dir)
    assert recover.main(["--session-dir", str(session_dir)]) == 0
    assert _lines(capsys)[2:] == [
        recover.COMPLETE,
        "  campaign          : handed over, not ended: the next job carries it on",
        "  its hours         : 1.5 run of 1.5, 0.0 left; --extend-hours H on a resume gives it more",
        f"  to carry it on    : hyperloom optimize --resume-from {session_dir}",
    ]


def test_a_session_no_job_has_run_says_so(tmp_path, capsys):
    session_dir = _prepared(tmp_path)
    assert recover.main(["--session-dir", str(session_dir)]) == 0
    assert _lines(capsys)[-3:] == [
        "  campaign          : not started: no job of it has run",
        "  its hours         : 0.0 run of 1.5, 1.5 left",
        f"  to carry it on    : hyperloom optimize --resume-from {session_dir}",
    ]


def test_a_rebuild_that_fails_exits_1_and_still_says_how_the_campaign_stands(tmp_path, capsys, monkeypatch):
    session_dir = _killed(tmp_path)

    def fails(_session_dir):
        raise OSError("no space left on device")

    monkeypatch.setattr(deliver, "write", fails)
    assert cli.main(["recover", "--session-dir", str(session_dir)]) == 1
    out = capsys.readouterr()
    assert out.err == "ERROR: OSError: no space left on device\n"
    assert "rebuilt breakdown" not in out.out
    assert out.out.endswith(f"  to carry it on    : hyperloom optimize --resume-from {session_dir}\n")


@pytest.mark.parametrize(
    ("options", "named"),
    [
        (["--confirm-stopped", "t1"], "--confirm-stopped is not"),
        (["--confirm-scope-gone", "boot:1"], "--confirm-scope-gone is not"),
        (["--confirmation-reason", "the node was lost"], "--confirmation-reason is not"),
        (
            ["--confirm-stopped", "t1", "--confirmation-reason", "x"],
            "--confirm-stopped and --confirmation-reason are not",
        ),
        (
            ["--confirm-scope-gone", "s", "--confirm-stopped", "t", "--confirmation-reason", "x"],
            "--confirm-stopped, --confirm-scope-gone and --confirmation-reason are not",
        ),
    ],
)
def test_1x_s_confirmations_are_refused_by_name_in_one_line_before_anything_is_read(options, named, tmp_path, capsys):
    """2.0 keeps no task ledger. Nothing is looked at: the directory need not be there."""
    for session_dir in (tmp_path / "no-such-session", _killed(tmp_path)):
        before = _snapshot(session_dir) if session_dir.is_dir() else None
        assert cli.main(["recover", "--session-dir", str(session_dir), *options]) == 2
        out = capsys.readouterr()
        assert out.out == "" and out.err.count("\n") == 1
        assert out.err.startswith(f"hyperloom recover: {named} in Hyperloom 2.0, which keeps no task ledger")
        assert "15 minutes" in out.err and "hyperloom optimize --resume-from" in out.err
        assert before is None or _snapshot(session_dir) == before


def test_a_directory_that_is_not_there_or_holds_no_session_is_refused(tmp_path, capsys, monkeypatch):
    missing = (tmp_path / "no-such-session").resolve()
    assert cli.main(["recover", "--session-dir", str(missing)]) == 2
    assert capsys.readouterr().err == f"ERROR: session dir not found: {missing}\n"
    assert cli.main(["recover", "--session-dir", str(tmp_path)]) == 2
    assert capsys.readouterr().err == f"ERROR: {tmp_path.resolve()} holds no session (no manifest.json)\n"
    monkeypatch.delenv(deliver.ENV_SESSION, raising=False)
    assert cli.main(["recover"]) == 2
    out = capsys.readouterr()
    assert out.out == "" and out.err.count("\n") == 1 and deliver.ENV_SESSION in out.err


def test_without_session_dir_1x_s_pin_names_the_session(tmp_path, capsys, monkeypatch):
    session_dir = _finished(tmp_path)
    monkeypatch.setenv(deliver.ENV_SESSION, str(session_dir))
    assert cli.main(["recover"]) == 0
    assert _lines(capsys)[0] == f"recover           : {session_dir}"
