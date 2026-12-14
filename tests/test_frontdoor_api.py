# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One campaign as a call: what code that arranges campaigns gets back."""

from __future__ import annotations

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, session


def test_a_campaign_returns_its_session_and_how_it_ended(tmp_path, served, environ, capfd):
    run = api.campaign(_argv(served, "--conc", "8"))
    assert (run.exit_code, run.finished, run.refused) == (0, True, ())
    assert run.session_dir is not None and run.session_dir.parent == tmp_path / "workspace" / "my-model"
    assert (run.session_dir / session.MANIFEST).is_file()
    result = run.result()
    assert result["status"] == "completed" and result["session_id"] == run.session_dir.name
    assert run.breakdown()["schema_version"] == "hyperloom.session_breakdown.v6.1"
    assert "HYPERLOOM_LAUNCH" in capfd.readouterr().out


def test_a_campaign_that_ended_badly_still_names_its_session_and_can_be_resumed(served, environ, monkeypatch):
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    run = api.campaign(_argv(served))
    assert (run.exit_code, run.finished) == (1, False) and run.session_dir is not None
    assert run.result()["status"] == "aborted"
    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    again = api.campaign(["--resume-from", str(run.session_dir)])
    assert again.finished and again.session_dir == run.session_dir


def test_a_run_gives_its_lessons_and_its_directions_and_a_refused_one_gives_none(served, environ):
    run = api.campaign(_argv(served))
    assert run.lessons() == [] and run.directions() == []  # the stand-in engine leaves neither
    (run.session_dir / "engine" / "session.json").write_text(
        '{"lessons": [{"iteration": "1", "decision": "KEEP", "metric": "10.5", "change": "m-x — a change", "tier": "config"}]}'
    )
    (run.session_dir / "engine" / "directions.json").write_text(
        '{"directions": [{"id": "m-x", "status": "done", "keeps": 1}]}'
    )
    assert [(row["iteration"], row["decision"], row["output_throughput_per_gpu"]) for row in run.lessons()] == [
        (1, "KEEP", 10.5)
    ]
    assert [(d["id"], d["status"], d["keeps"]) for d in run.directions()] == [("m-x", "done", 1)]
    refused = api.campaign(_argv(served, "--quantize", "int8"))
    assert refused.lessons() == [] and refused.directions() == []


def test_whether_a_directory_holds_a_session(tmp_path, served, environ):
    target = tmp_path / "workspace" / "flow" / "one"
    assert not api.has_session(target)
    run = api.campaign(_argv(served, "--session-dir", str(target)))
    assert run.session_dir == target and api.has_session(target) and api.has_session(str(target))
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / session.MANIFEST).write_text('{"session_id": "a session of another Hyperloom"}')
    assert not api.has_session(tmp_path / "old")


def test_a_refused_run_is_a_result_with_its_lines_and_no_session(tmp_path, served, environ):
    run = api.campaign(_argv(served, "--quantize", "int8", "--max-latency-ms", "100"))
    assert (run.exit_code, run.session_dir, run.finished) == (2, None, False)
    assert [line.split()[0] for line in run.refused] == ["--quantize", "--max-latency-ms"]
    assert run.result() is None and run.breakdown() is None
    assert not (tmp_path / "workspace").exists()


def test_a_command_line_the_parser_does_not_take_is_a_result_too(served, environ, capfd):
    run = api.campaign(["--no-such-flag"])
    assert (run.exit_code, run.session_dir, run.refused) == (2, None, ("the command line was not understood",))
    assert "hyperloom optimize" in capfd.readouterr().err


def test_the_environment_can_be_given(tmp_path, served, environ, stand_in):
    given = {**environ, "PATH": "/usr/bin:/bin", "USER_DATA_PATH": str(tmp_path / "elsewhere")}
    run = api.campaign(_argv(served), given)
    assert run.finished and run.session_dir.is_relative_to(tmp_path / "elsewhere")
