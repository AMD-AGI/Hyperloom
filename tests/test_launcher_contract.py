# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a launcher relies on, held in one place: the launch line, the launch-info file and the exit codes.

A launcher is a script that starts ``hyperloom optimize`` detached, reads which process it started and which
session that process serves, and acts on the process's exit code. Hyperloom 1.x promised these three things in its
operations reference. 2.0 keeps them, with one exit code of its own, 75: handed over, not ended.

Each part is also tested where it is built. This file holds the contract together, against 1.x's own text and
against the front door's page, so that a change to any part of it shows here. ``hyperloom recover``'s exit codes
are part of 1.x's contract too, and are held in ``tests/test_frontdoor_recover.py``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from hyperloom.frontdoor import engine, launch_info, optimize

from frontdoor_run import argv as _argv
from frontdoor_run import session_of as _session

ROOT = Path(__file__).resolve().parent.parent
ONE_X_REFERENCE = ROOT / "hyperloom-1.0" / "docs" / "reference" / "operations.md"
PAGE = ROOT / "hyperloom" / "frontdoor" / "README.md"

PREFIX = "HYPERLOOM_LAUNCH "
#: The keys of the line and of the file, in the order 1.x gives them.
KEYS = ["event", "pid", "session_dir", "session_id", "run_log", "manifest", "gpu_type", "framework", "model"]
#: 2.0's exit codes: 1.x's 0 to 3 with 1.x's meanings, and 75.
CODES = {0, 1, 2, 3, 75}


def _info(session_dir: Path, **changes: object) -> launch_info.LaunchInfo:
    fields = {
        "pid": 12345, "session_dir": session_dir, "session_id": "sess-xyz", "run_log": "/tmp/run.log",
        "manifest": session_dir / "manifest.json", "gpu_type": "a-gpu", "framework": "vllm", "model": "/models/my-model",
    }  # fmt: skip
    return launch_info.LaunchInfo(**{**fields, **changes})


def _launch_lines(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(PREFIX)]


def _pairs(line: str) -> dict[str, str]:
    return dict(word.split("=", 1) for word in shlex.split(line)[1:])


def _codes_of(page: Path, heading: str) -> list[int]:
    """The codes in the first column of the table under ``heading`` in ``page``."""
    section = page.read_text(encoding="utf-8").split(f"\n{heading}\n", 1)[1].split("\n#", 1)[0]
    return [int(found) for found in re.findall(r"^\| (\d+) \|", section, flags=re.MULTILINE)]


# -- the launch line ---------------------------------------------------------------------------------------------------


def test_the_launch_line_is_the_one_1x_s_reference_shows(tmp_path, capsys):
    launch_info.emit(_info(tmp_path), launch_info_file=None)
    assert capsys.readouterr().out == (
        f"HYPERLOOM_LAUNCH event=launch pid=12345 session_dir={tmp_path} session_id=sess-xyz run_log=/tmp/run.log"
        f" manifest={tmp_path}/manifest.json gpu_type=a-gpu framework=vllm model=/models/my-model\n"
    )
    (shown,) = [line for line in ONE_X_REFERENCE.read_text(encoding="utf-8").splitlines() if line.startswith(PREFIX)]
    assert [word.split("=", 1)[0] for word in shown.split()[1:]] == KEYS, "the keys 1.x documents, in its order"


def test_a_shell_restores_each_value_whatever_it_holds(tmp_path, capsys):
    """The line is made for ``eval``: a value with spaces, quotes or a ``$`` comes back as it was."""
    session_dir = tmp_path / "my model's runs"
    model = 'org/a "quoted" $HOME model; echo no'
    launch_info.emit(_info(session_dir, model=model, run_log=""), launch_info_file=None)
    (line,) = _launch_lines(capsys.readouterr().out)
    pairs = _pairs(line)
    assert list(pairs) == KEYS
    assert (pairs["session_dir"], pairs["model"], pairs["run_log"]) == (str(session_dir), model, "")
    script = 'eval "$1"; printf "%s\\n" "$event" "$pid" "$session_dir" "$manifest" "$model" "[$run_log]"'
    done = subprocess.run(["sh", "-c", script, "sh", line[len(PREFIX) :]], capture_output=True, text=True, check=True)
    assert done.stdout.split("\n")[:-1] == [
        "launch", "12345", str(session_dir), str(session_dir / "manifest.json"), model, "[]",
    ]  # fmt: skip
    assert done.stderr == ""


def test_the_file_holds_the_line_s_keys_as_json_and_its_folder_is_made(tmp_path, capsys):
    target = tmp_path / "a" / "folder" / "launch.json"
    launch_info.emit(_info(tmp_path, pid=7777), launch_info_file=str(target))
    out = capsys.readouterr().out
    written = json.loads(target.read_text())
    assert list(written) == KEYS and written["pid"] == 7777, "the pid is a number in the file"
    (line,) = _launch_lines(out)
    assert {key: str(value) for key, value in written.items()} == _pairs(line)
    assert out.splitlines()[-1] == f"Launch info file: {target}"


# -- what a run prints -------------------------------------------------------------------------------------------------


def test_a_run_prints_the_line_once_when_its_session_is_made_and_before_the_engine_starts(
    tmp_path, served, environ, capfd
):
    target = tmp_path / "out" / "launch.json"
    assert optimize.main(_argv(served, "--launch-info-file", str(target))) == 0
    out = capfd.readouterr().out
    session_dir = _session(tmp_path)
    (line,) = _launch_lines(out)
    assert out.index(line) < out.index("stand-in engine: started"), "a launcher has it while the campaign runs"
    pairs = _pairs(line)
    assert list(pairs) == KEYS
    assert (pairs["event"], pairs["pid"]) == ("launch", str(os.getpid()))
    assert (pairs["session_dir"], pairs["session_id"]) == (str(session_dir), session_dir.name)
    assert pairs["manifest"] == str(session_dir / "manifest.json") and Path(pairs["manifest"]).is_file()
    # 1.x left run_log empty. 2.0 names the file this start's engine output is in.
    assert pairs["run_log"] == str(session_dir / "optimizer_runs" / "engine-001.log")
    assert "stand-in engine: started" in Path(pairs["run_log"]).read_text()
    assert {key: str(value) for key, value in json.loads(target.read_text()).items()} == pairs


def test_a_resume_prints_the_line_again_for_the_same_session_and_this_start_s_log(
    tmp_path, served, environ, monkeypatch, capfd
):
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    assert optimize.main(_argv(served)) == 1
    (first,) = _launch_lines(capfd.readouterr().out)
    session_dir = _session(tmp_path)
    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    (second,) = _launch_lines(capfd.readouterr().out)
    one, two = _pairs(first), _pairs(second)
    assert list(two) == KEYS
    for key in ("event", "pid", "session_dir", "session_id", "manifest", "gpu_type", "framework", "model"):
        assert two[key] == one[key], key
    assert one["run_log"].endswith("engine-001.log") and two["run_log"].endswith("engine-002.log")


def test_a_run_that_is_refused_prints_no_line_and_makes_no_file(tmp_path, served, environ, capfd):
    target = tmp_path / "launch.json"
    assert optimize.main(_argv(served, "--quantize", "int8", "--launch-info-file", str(target))) == 2
    captured = capfd.readouterr()
    assert _launch_lines(captured.out) == [] and not target.exists()
    assert "--quantize is refused" in captured.err


# -- the exit codes ----------------------------------------------------------------------------------------------------


def test_the_exit_codes_are_1x_s_0_to_3_and_75(tmp_path):
    assert {engine.COMPLETED, engine.FAILED, engine.INVALID, engine.HELD, engine.HANDED_OVER} == CODES
    assert (engine.COMPLETED, engine.FAILED, engine.INVALID, engine.HELD, engine.HANDED_OVER) == (0, 1, 2, 3, 75)
    assert sorted(_codes_of(PAGE, "## Exit codes")) == sorted(CODES), "the front door's page lists each, and no other"
    # 1.x's 4 was a failed quantization before the run. 2.0 refuses --quantize on the command line: that is a 2.
    assert _codes_of(ONE_X_REFERENCE, "### Exit codes") == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ("engine_code", "outcome", "expected", "said"),
    [
        ("0", "finished", 0, "the campaign ended: finished"),
        ("0", "none", 1, "to carry it on: hyperloom optimize --resume-from"),  # it ended and said nothing of how
        ("1", "none", 1, "to carry it on: hyperloom optimize --resume-from"),
        ("-15", "none", 1, "to carry it on: hyperloom optimize --resume-from"),  # stopped by a signal
        ("2", "refused", 2, "the campaign ended: refused"),
        ("73", "none", 3, "the campaign ended"),  # another process holds the session
        ("75", "handed_over", 75, "the campaign is handed over, not ended"),
    ],
)
def test_each_exit_code_a_launcher_may_meet(
    tmp_path, served, environ, monkeypatch, capfd, engine_code, outcome, expected, said
):
    monkeypatch.setenv("STAND_IN_CODE", engine_code)
    monkeypatch.setenv("STAND_IN_OUTCOME", outcome)
    assert optimize.main(_argv(served)) == expected
    out = capfd.readouterr().out
    assert expected in CODES and said in out
    assert len(_launch_lines(out)) == 1, "whatever the end, the session was made and the line printed"
    # Only a hand-over and a failure can be carried on, and each says the command.
    assert ("hyperloom optimize --resume-from" in out) == (expected in (1, 75))
