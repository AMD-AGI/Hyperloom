# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``api.merge``: what one finished campaign kept, merged onto what another kept, in a session of its own, on the
stand-in engine of ``tests/conftest.py``. Two campaigns are run first, each with a kept launch and an export."""

from __future__ import annotations

import json

import pytest

from hyperloom.frontdoor import api, optimize, reading, tree

from frontdoor_run import MERGES
from frontdoor_run import argv as _argv


def _json(path) -> dict:
    return json.loads(path.read_text())


@pytest.fixture
def two(tmp_path, served, environ, monkeypatch):
    """Two finished campaigns from one start, at two concurrencies: the base, and an addition that kept another
    flag. Each left an export. Returns their sessions and the workspace."""
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("STAND_IN_KEPT", "--of-the-base 1")
    assert optimize.main(_argv(served, "--session-dir", str(workspace / "c64"))) == 0
    monkeypatch.setenv("STAND_IN_KEPT", "--of-the-addition 2")
    assert optimize.main(_argv(served, "--conc", "16", "--session-dir", str(workspace / "c16"))) == 0
    monkeypatch.delenv("STAND_IN_KEPT")
    return (workspace / "c64").resolve(), (workspace / "c16").resolve(), workspace


def _edit(session_dir, change) -> None:
    document = _json(session_dir / "manifest.json")
    change(document)
    (session_dir / "manifest.json").write_text(json.dumps(document))


def test_a_campaign_s_manifest_names_the_tree_it_began_on_by_its_hash(two, served):
    onto, add, _ = two
    began = [_json(session_dir / "manifest.json") for session_dir in (onto, add)]
    assert began[0]["tree"] == tree.tree_hash(served, began[0]["tree_commit"]) != ""
    assert began[0]["tree"] == began[1]["tree"]  # the second campaign changed nothing of the first's tree


def test_a_merge_runs_the_engine_once_on_the_three_sessions_and_leaves_a_session_a_campaign_s_readers_take(
    two, served, capfd
):
    onto, add, workspace = two
    got = api.merge(onto, add, session_dir=workspace / "merge-1")

    merged = (workspace / "merge-1").resolve()
    assert (got.exit_code, got.session_dir, got.refused) == (0, merged, ())
    assert got.finished and not got.handed_over and not got.unsafe
    assert got.outcome["outcome"] == "kept" and got.outcome["ab"]["gain_pct"] == 10.0
    # The engine was asked once, with its own sessions of the base and the addition, no start, and no deadline.
    (record,) = sorted((merged / "engine").glob("merge-*.json"))
    asked = _json(record)
    assert (asked["onto"], asked["add"], asked["start"]) == (str(onto / "engine"), str(add / "engine"), None)
    assert asked["argv"][:3] == ["merge", "--config", str(merged / "engine_config.json")]
    assert asked["argv"][-2:] == ["--deadline", "none"] and asked["repository"] is True
    # The merge begins with the launch the base kept, at the addition's point.
    assert asked["config"]["server_flags"].endswith("--of-the-base 1") and asked["config"]["concurrency"] == 16
    assert asked["config"]["session_root"] == str(merged / "engine")

    manifest = _json(merged / "manifest.json")
    held = manifest["merge"]
    assert (held["onto"], held["add"], held["start"], held["state"]) == (str(onto), str(add), None, "ended")
    assert held["outcome"] == got.outcome and held["began"] == _json(onto / "manifest.json")["tree"]
    assert manifest["campaign"]["conc"] == 16 and manifest["export"]["state"] == "written"
    # Where the session began is the base as the engine laid it, by its commit and by its tree.
    began = _json(merged / "engine" / "start.json")
    assert (manifest["tree_commit"], manifest["tree"]) == (began["head"], began["tree"])
    # A campaign's readers take the session: its start launch is the base's kept one, its kept launch the merged.
    assert api.has_session(merged)
    records = reading.records(merged)
    assert records["engine_config"]["server_flags"].endswith("--of-the-base 1")
    assert records["kept"]["server_flags"].endswith("--of-the-base 1 --of-the-addition 2")
    assert "the merge ended: the engine exited 0; the addition: kept" in capfd.readouterr().out


@pytest.mark.parametrize("became", [word for word in MERGES if word != "kept"])
def test_a_merge_ends_with_0_whatever_became_of_the_addition_and_says_what(two, became, monkeypatch):
    onto, add, workspace = two
    monkeypatch.setenv("STAND_IN_MERGE", became)
    got = api.merge(onto, add, session_dir=workspace / "merge-1")

    assert got.exit_code == 0 and got.finished and got.outcome["outcome"] == became
    # What is left is the base's: its kept launch, and an export a later step can take.
    assert reading.records(got.session_dir)["kept"]["server_flags"].endswith("--of-the-base 1")
    assert _json(got.session_dir / "manifest.json")["export"]["state"] == "written"


def test_the_point_and_the_job_s_hand_off_time_are_passed_on(two, monkeypatch):
    onto, add, workspace = two
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", "1900000000")
    got = api.merge(onto, add, session_dir=workspace / "merge-1", conc=32)

    asked = _json(got.session_dir / "engine" / "merge-1.json")
    assert asked["config"]["concurrency"] == 32 and asked["argv"][-2:] == ["--deadline", "1900000000"]
    assert _json(got.session_dir / "manifest.json")["merge"]["point"] == {"conc": 32}


def test_a_start_is_named_to_the_engine_by_its_own_session(two):
    onto, add, workspace = two
    got = api.merge(onto, add, session_dir=workspace / "merge-1", start=onto)

    asked = _json(got.session_dir / "engine" / "merge-1.json")
    assert got.exit_code == 0 and asked["start"] == str(onto / "engine")


def _no_export(document):
    del document["export"]


def _another_size(document):
    document["campaign"]["tp"] = 2


def _another_tree(document):
    document["tree"] = "0" * 40


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (_no_export, "has no export of what its campaign kept"),
        (_another_size, "differ in the tensor-parallel size"),
        (_another_tree, "began on different trees"),
    ],
    ids=["no-export", "another-size", "another-tree"],
)
def test_a_merge_of_sessions_that_do_not_go_together_is_refused_before_anything_is_made(two, change, said):
    onto, add, workspace = two
    _edit(add, change)
    got = api.merge(onto, add, session_dir=workspace / "merge-1")

    assert got.exit_code == 2 and got.session_dir is None and got.outcome is None
    assert any(said in line for line in got.refused), got.refused
    assert not (workspace / "merge-1").exists()


def test_what_a_merge_names_is_refused_by_name(two, tmp_path):
    onto, add, workspace = two

    def refused(*args, **kwargs):
        got = api.merge(*args, **kwargs)
        assert got.exit_code == 2 and got.session_dir is None
        return " ".join(got.refused)

    assert "holds no Hyperloom 2.0 session" in refused(workspace / "none", add, session_dir=workspace / "m")
    assert "holds no Hyperloom 2.0 session" in refused(onto, add, session_dir=workspace / "m", start=workspace / "none")
    assert "a tree is not added to itself" in refused(onto, onto, session_dir=workspace / "m")
    assert "is not an absolute path" in refused(onto, add, session_dir="m")
    assert "is not a directory below" in refused(onto, add, session_dir=tmp_path / "elsewhere" / "m")
    assert "already holds a session that is no merge" in refused(onto, add, session_dir=onto)
    assert "gives `conc` as '8'" in refused(onto, add, session_dir=workspace / "m", conc="8")
    assert "gives `isl` as 0" in refused(onto, add, session_dir=workspace / "m", isl=0)
    assert not (workspace / "m").exists() and not (tmp_path / "elsewhere").exists()
    # A session carried on since its export: the engine's record of what it kept has moved.
    (onto / "engine" / "kept.json").write_text(json.dumps({"workspace": "a-later-commit"}))
    assert "was carried on since its export was written" in refused(onto, add, session_dir=workspace / "m")


@pytest.mark.parametrize(("engine_code", "expected"), [("2", 2), ("3", 4), ("73", 3), ("75", 75), ("1", 1)])
def test_the_engine_s_exit_becomes_the_merge_s(two, monkeypatch, engine_code, expected):
    onto, add, workspace = two
    monkeypatch.setenv("STAND_IN_MERGE_CODE", engine_code)
    got = api.merge(onto, add, session_dir=workspace / "merge-1")

    assert got.exit_code == expected and got.outcome is None and got.session_dir is not None
    assert (got.unsafe, got.handed_over, got.finished) == (expected == 4, expected == 75, False)
    manifest = _json(got.session_dir / "manifest.json")
    assert manifest["merge"]["state"] == "not ended" and "export" not in manifest


def test_a_merge_that_was_cut_is_taken_up_by_the_same_call_and_another_merge_there_is_refused(two, monkeypatch):
    onto, add, workspace = two
    monkeypatch.setenv("STAND_IN_MERGE_CODE", "75")
    assert api.merge(onto, add, session_dir=workspace / "merge-1").handed_over

    monkeypatch.delenv("STAND_IN_MERGE_CODE")
    swapped = api.merge(add, onto, session_dir=workspace / "merge-1")
    assert swapped.exit_code == 2 and "holds another merge" in " ".join(swapped.refused)

    got = api.merge(onto, add, session_dir=workspace / "merge-1")
    assert got.finished and got.outcome["outcome"] == "kept"
    asked = sorted(path.name for path in (got.session_dir / "engine").glob("merge-*.json"))
    assert asked == ["merge-1.json", "merge-2.json"]  # the engine was run again, in the same session
    assert len(_json(got.session_dir / "manifest.json")["starts"]) == 2


def test_a_merge_s_session_is_no_campaign_to_resume_and_is_one_to_merge_onto(two, capfd):
    onto, add, workspace = two
    first = api.merge(onto, add, session_dir=workspace / "merge-1")

    assert optimize.main(["--resume-from", str(first.session_dir)]) == 2
    assert "is the session of a merge, which holds no campaign to carry on" in capfd.readouterr().err
    # The merge's session counts as begun where its base began: a campaign from that start is added onto it.
    again = api.merge(first.session_dir, add, session_dir=workspace / "merge-2")
    assert again.exit_code == 0, again.refused
    assert _json(again.session_dir / "engine" / "merge-1.json")["onto"] == str(first.session_dir / "engine")
