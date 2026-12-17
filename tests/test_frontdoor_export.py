# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The export of what a finished campaign kept: asked of the engine once, at the campaign's close, on the stand-in
engine of ``tests/conftest.py``. The front door reads nothing of an export; its manifest keeps how it went."""

from __future__ import annotations

import json

import pytest

from hyperloom.frontdoor import export, jobs, optimize

from frontdoor_run import argv as _argv
from frontdoor_run import session_of as _session


def _manifest(tmp_path) -> dict:
    return json.loads((_session(tmp_path) / "manifest.json").read_text())


def _asked(tmp_path) -> list[str]:
    """The engine's records of each export it was asked for."""
    return sorted(path.name for path in (_session(tmp_path) / "engine").glob("export-*.json"))


def test_a_finished_campaign_s_export_is_asked_once_after_the_engine_and_before_what_follows(
    tmp_path, served, environ, monkeypatch, capfd
):
    seen = {}
    follows = optimize._followed

    def followed(session_dir, document, env):
        seen["state"] = (document.get(export.KEY) or {}).get("state")
        seen["asked"] = len(list((session_dir / "engine").glob("export-*.json")))
        return follows(session_dir, document, env)

    monkeypatch.setattr(optimize, "_followed", followed)
    monkeypatch.setattr(jobs, "kept_commit", lambda engine_session: "the-kept-commit")
    assert optimize.main(_argv(served)) == 0

    session_dir = _session(tmp_path)
    assert _asked(tmp_path) == ["export-1.json"]
    asked = json.loads((session_dir / "engine" / "export-1.json").read_text())
    # The engine's own config, after its one launch had ended; no image is named when the session was told none.
    assert asked["argv"] == ["export", "--config", str(session_dir / "engine_config.json")] and asked["launches"] == 1
    mark = _manifest(tmp_path)["export"]
    assert (mark["state"], mark["engine_exit"], mark["kept"]) == ("written", 0, "the-kept-commit")
    # What follows the campaign found the export asked and booked.
    assert seen == {"state": "written", "asked": 1}
    assert "stand-in engine: export written" in (session_dir / "optimizer_runs" / "export-001.log").read_text()
    assert "wrote no export" not in capfd.readouterr().out


def test_the_export_is_told_the_serving_image_the_session_was_told(tmp_path, served, environ):
    assert optimize.main(_argv(served, "--docker-image", "registry/serving:tag")) == 0

    asked = json.loads((_session(tmp_path) / "engine" / "export-1.json").read_text())
    assert asked["argv"][-2:] == ["--image", "registry/serving:tag"]


@pytest.mark.parametrize(
    ("ended", "expected"),
    [
        ({"STAND_IN_CODE": "1", "STAND_IN_OUTCOME": "none"}, 1),  # it failed, or was stopped before its end
        ({"STAND_IN_CODE": "75", "STAND_IN_OUTCOME": "handed_off"}, 75),  # handed over: it has not ended
        ({"STAND_IN_NOTHING": "1"}, 1),  # it finished and measured no baseline: it kept nothing to carry
    ],
    ids=["failed", "handed-over", "no-baseline"],
)
def test_a_campaign_that_did_not_finish_with_a_result_is_asked_for_no_export(
    tmp_path, served, environ, monkeypatch, ended, expected
):
    for name, value in ended.items():
        monkeypatch.setenv(name, value)
    assert optimize.main(_argv(served)) == expected

    assert _asked(tmp_path) == [] and "export" not in _manifest(tmp_path)


@pytest.mark.parametrize("code", ["2", "1"], ids=["refused", "failed"])
def test_an_export_the_engine_does_not_write_takes_nothing_from_the_campaign(
    tmp_path, served, environ, monkeypatch, capfd, code
):
    monkeypatch.setenv("STAND_IN_EXPORT_CODE", code)
    assert optimize.main(_argv(served)) == 0  # the campaign's own exit

    mark = _manifest(tmp_path)["export"]
    assert (mark["state"], mark["engine_exit"]) == ("not written", int(code))
    said = capfd.readouterr().out
    assert f"the engine wrote no export of what this campaign kept (it exited {code}" in said
    assert "a merge or a campaign that starts from this session will be refused" in said


def test_a_resume_that_runs_the_engine_again_takes_the_mark_away_and_its_finished_end_asks_again(
    tmp_path, served, environ, monkeypatch
):
    assert optimize.main(_argv(served)) == 0
    session_dir = _session(tmp_path)
    first = _manifest(tmp_path)["export"]

    # Carried on, and stopped before its end: what it has kept by now is exported by nothing, and the manifest
    # no longer says an export is written.
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    assert optimize.main(["--resume-from", str(session_dir)]) == 1
    assert _asked(tmp_path) == ["export-1.json"] and "export" not in _manifest(tmp_path)

    # Carried on to its end: asked again, for what the campaign keeps now.
    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert _asked(tmp_path) == ["export-1.json", "export-2.json"]
    again = _manifest(tmp_path)["export"]
    assert again["state"] == "written" and again.keys() == first.keys()
    assert (session_dir / "optimizer_runs" / "export-003.log").is_file()  # named for the session's third start


def test_a_resume_that_only_carries_on_what_follows_the_campaign_asks_for_no_export(
    tmp_path, served, environ, monkeypatch
):
    assert optimize.main(_argv(served)) == 0
    session_dir = _session(tmp_path)
    written = _manifest(tmp_path)["export"]
    # The campaign finished in that job, and its sweep was handed over to the next.
    document = _manifest(tmp_path)
    document["conc_sweep"] = {"asked": True, "concs": [], "state": optimize.HANDED}
    (session_dir / "manifest.json").write_text(json.dumps(document))
    monkeypatch.setattr(optimize, "_followed", lambda session_dir, document, env: 0)

    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert not (session_dir / "engine" / "seen-2.json").exists()  # the engine was not started again
    assert _asked(tmp_path) == ["export-1.json"] and _manifest(tmp_path)["export"] == written
