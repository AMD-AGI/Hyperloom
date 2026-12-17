# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom optimize --start-from``: a new campaign that begins on what another session kept, or on the tree as
installed, on the stand-in engine of ``tests/conftest.py``."""

from __future__ import annotations

import json
import subprocess

import pytest
from frontdoor_run import argv as _argv

from hyperloom.frontdoor import api, begin, optimize, tree


def _json(path) -> dict:
    return json.loads(path.read_text())


def _head(served) -> str:
    return subprocess.run(
        ["git", "-C", str(served), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def first(tmp_path, served, environ, monkeypatch):
    """A finished campaign that kept a launch and left an export: the session a later campaign starts from."""
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("STAND_IN_KEPT", "--of-the-first 1")
    assert optimize.main(_argv(served, "--session-dir", str(workspace / "first"))) == 0
    monkeypatch.delenv("STAND_IN_KEPT")
    return (workspace / "first").resolve(), workspace


def test_a_campaign_started_from_a_session_begins_on_its_kept_tree_with_its_kept_launch(first, served, capfd):
    began, workspace = first
    line = _argv(served, "--conc", "16", "--start-from", str(began), "--session-dir", str(workspace / "second"))
    assert optimize.main(line) == 0

    second = (workspace / "second").resolve()
    # The engine was asked to lay the first session's kept tree, once, before the campaign's first start.
    (record,) = sorted((second / "engine").glob("lay-*.json"))
    laid = _json(record)
    assert laid["argv"][-2:] == ["--from", str(began / "engine")] and laid["repository"] is True
    assert laid["launches"] == 0 and laid["head"] == _head(served)
    # The campaign begins with the launch the first kept, and is given no commit to begin on: the engine has its own.
    started = _json(second / "engine" / "seen-1.json")["config"]
    assert "--of-the-first 1" in started["server_flags"] and started["concurrency"] == 16
    assert "root" not in (started.get("component") or {})
    assert _json(second / "base_launch.json") == _json(began / "base_launch.json")
    manifest = _json(second / "manifest.json")
    where = _json(second / "engine" / "start.json")
    assert manifest["started_from"] == {"from": str(began), "head": where["head"], "tree": where["tree"]}
    assert (manifest["tree_commit"], manifest["tree"]) == (where["head"], where["tree"])
    assert manifest["launch"]["kind"] == begin.KEY
    assert f"the campaign begins on what the session {began} kept" in capfd.readouterr().out


def test_server_args_and_extra_env_go_after_the_kept_launch(first, served):
    began, workspace = first
    line = _argv(served, "--start-from", str(began), "--session-dir", str(workspace / "second"))
    assert optimize.main([*line, "--extra-env", "MY_KNOB=1"]) == 0

    started = _json(workspace / "second" / "engine" / "seen-1.json")["config"]
    # The command line's own --server-args are given again after what the first campaign kept.
    assert started["server_flags"].endswith("--of-the-first 1 --max-num-seqs 256")
    assert started["server_env"]["MY_KNOB"] == "1"


def test_the_word_installed_puts_the_tree_back_where_it_was_installed(first, served, environ, capfd):
    began, workspace = first
    installed = tree.first_commit(served)
    (served / "left_by_a_campaign.py").write_text("# what an earlier campaign left\n")
    tree.commit_as_it_stands(served, environ)
    assert _head(served) != installed

    line = _argv(served, "--start-from", "installed", "--session-dir", str(workspace / "second"))
    assert optimize.main(line) == 0
    second = workspace / "second"
    laid = _json(second / "engine" / "lay-1.json")
    assert laid["argv"][-2:] == ["--from", "installed"] and laid["head"] == installed
    assert not (served / "left_by_a_campaign.py").exists()
    manifest = _json(second / "manifest.json")
    assert manifest["started_from"]["from"] == "installed" and manifest["tree_commit"] == installed
    # It began on the same tree as the first campaign, which a merge of the two asks for.
    assert manifest["tree"] == _json(began / "manifest.json")["tree"]
    # Its launch is resolved as any new campaign's: nothing of the first campaign's kept launch is in it.
    assert "--of-the-first" not in _json(second / "engine" / "seen-1.json")["config"]["server_flags"]
    assert "the campaign begins on the tree as installed" in capfd.readouterr().out


def test_a_campaign_with_no_start_begins_on_the_tree_as_it_stands_and_asks_for_no_lay(first, served):
    _, workspace = first
    assert optimize.main(_argv(served, "--session-dir", str(workspace / "second"))) == 0

    second = workspace / "second"
    assert not list((second / "engine").glob("lay-*.json")) and "started_from" not in _json(second / "manifest.json")


def _no_export(document):
    del document["export"]


def _another_model(document):
    document["model"] = "/models/another"


@pytest.mark.parametrize(
    ("change", "said"),
    [(_no_export, "has no export of what its campaign kept"), (_another_model, "differ in the model")],
    ids=["no-export", "another-model"],
)
def test_a_session_a_campaign_cannot_start_from_is_refused_before_anything_is_made(first, served, capfd, change, said):
    began, workspace = first
    document = _json(began / "manifest.json")
    change(document)
    (began / "manifest.json").write_text(json.dumps(document))
    head = _head(served)

    line = _argv(served, "--start-from", str(began), "--session-dir", str(workspace / "second"))
    assert optimize.main(line) == 2
    assert said in capfd.readouterr().err
    assert not (workspace / "second").exists() and _head(served) == head


def test_what_goes_with_a_start_and_what_does_not(first, served, tmp_path, capfd):
    began, workspace = first
    assert optimize.main(["--resume-from", str(began), "--start-from", "installed"]) == 2
    assert "a session that is resumed has its start" in capfd.readouterr().err

    frozen = tmp_path / "base_launch.json"
    frozen.write_text((began / "base_launch.json").read_text())
    line = _argv(served, "--start-from", str(began), "--reference-script", str(frozen))
    assert optimize.main(line) == 2
    assert "the campaign's launch is the one the session in DIR kept" in capfd.readouterr().err

    assert optimize.main(_argv(served, "--start-from", str(workspace / "none"))) == 2
    assert "holds no Hyperloom 2.0 session" in capfd.readouterr().err


@pytest.mark.parametrize("code", ["2", "1"], ids=["refused", "failed-and-put-back"])
def test_a_lay_that_did_not_lay_leaves_no_session(first, served, monkeypatch, capfd, code):
    began, workspace = first
    monkeypatch.setenv("STAND_IN_LAY_CODE", code)
    line = _argv(served, "--start-from", str(began), "--session-dir", str(workspace / "second"))

    assert optimize.main(line) == 2
    said = capfd.readouterr().err
    assert f"the engine did not lay what the campaign begins on (it exited {code})" in said
    assert "stand-in engine: lay refused" in said  # the engine's own words
    assert not (workspace / "second").exists()
    # The same line then starts a campaign, once the engine lays.
    monkeypatch.delenv("STAND_IN_LAY_CODE")
    assert optimize.main(line) == 0


def test_a_lay_that_could_not_put_the_tree_back_leaves_the_session_and_nothing_is_begun_there(
    first, served, monkeypatch, capfd
):
    began, workspace = first
    monkeypatch.setenv("STAND_IN_LAY_CODE", "3")
    line = _argv(served, "--start-from", str(began), "--session-dir", str(workspace / "second"))

    assert optimize.main(line) == 2
    assert "the served tree could not be put back: it needs a person" in capfd.readouterr().err
    second = workspace / "second"
    assert _json(second / "manifest.json")["started_from"]["state"] == begin.UNSAFE
    assert not list((second / "engine").glob("seen-*.json"))  # no campaign was started
    monkeypatch.delenv("STAND_IN_LAY_CODE")
    assert optimize.main(["--resume-from", str(second)]) == 2
    assert "nothing was begun here" in capfd.readouterr().err


def test_a_lay_that_finds_the_session_held_takes_nothing_away(first, served, monkeypatch, capfd):
    began, workspace = first
    monkeypatch.setenv("STAND_IN_LAY_CODE", "73")
    line = _argv(served, "--start-from", str(began), "--session-dir", str(workspace / "second"))

    assert optimize.main(line) == 2
    assert "another process holds the session; the session is left as it is" in capfd.readouterr().err
    second = workspace / "second"
    assert _json(second / "manifest.json")["started_from"]["state"] == begin.HELD
    assert not list((second / "engine").glob("seen-*.json"))  # no campaign was started


def test_a_campaign_that_was_given_its_start_is_resumed_with_no_flag_and_laid_once(first, served, monkeypatch):
    began, workspace = first
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    line = _argv(served, "--start-from", str(began), "--session-dir", str(workspace / "second"))
    assert optimize.main(line) == 1

    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    second = workspace / "second"
    assert optimize.main(["--resume-from", str(second)]) == 0
    assert len(list((second / "engine").glob("lay-*.json"))) == 1 and (second / "engine" / "seen-2.json").is_file()


def test_a_campaign_starts_from_a_merge_s_session_as_from_a_campaign_s(first, served, monkeypatch):
    began, workspace = first
    monkeypatch.setenv("STAND_IN_KEPT", "--of-the-second 2")
    assert optimize.main(_argv(served, "--conc", "16", "--session-dir", str(workspace / "second"))) == 0
    monkeypatch.delenv("STAND_IN_KEPT")
    merged = api.merge(began, workspace / "second", session_dir=workspace / "merge-1")
    assert merged.finished, merged.refused

    line = _argv(served, "--start-from", str(merged.session_dir), "--session-dir", str(workspace / "third"))
    assert optimize.main(line) == 0
    third = workspace / "third"
    assert _json(third / "engine" / "lay-1.json")["argv"][-2:] == ["--from", str(merged.session_dir / "engine")]
    # The campaign begins with the merged launch: what both campaigns kept.
    began_with = _json(third / "engine" / "seen-1.json")["config"]["server_flags"]
    assert "--of-the-first 1" in began_with and "--of-the-second 2" in began_with
    assert _json(third / "manifest.json")["started_from"]["from"] == str(merged.session_dir)
