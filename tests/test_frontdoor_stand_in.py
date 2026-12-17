# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The stand-in engine's own commands for a merge (``tests/frontdoor_run.py``): what each leaves, and how it
exits, so that the tests which rest on it can."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from hyperloom.frontdoor import tree
from tests.frontdoor_run import MERGES


@pytest.fixture
def stand(tmp_path, served, environ):
    """Run the stand-in on a session of its own: ``stand(name, command, *words, **environment)`` gives its exit
    code and the session. The served tree is a repository, as the front door makes it before the engine runs."""
    tree.make_repository(served, environ)
    env = {**environ, **tree.identity(served, environ), "PYTHONPATH": environ["HYPERLOOM_ENGINE_ROOT"]}

    def run(name, command, *words, flags="--max-num-seqs 256", **more):
        session = tmp_path / "sessions" / name
        config = tmp_path / f"{name}.json"
        config.write_text(
            json.dumps({"session_root": str(session), "workspace_root": str(served), "server_flags": flags})
        )
        done = subprocess.run(
            [sys.executable, "-m", "arbor", command, "--config", str(config), *words],
            env={**env, **more}, capture_output=True, text=True, check=False,
        )  # fmt: skip
        return done.returncode, session

    return run


def _read(path):
    return json.loads(path.read_text())


def _head(served, what="HEAD"):
    return subprocess.run(
        ["git", "-C", str(served), "rev-parse", what], capture_output=True, text=True, check=True
    ).stdout.strip()


def _tree(served):
    return _head(served, "HEAD^{tree}")


def test_an_export_is_recorded_with_the_commit_it_was_asked_at_and_a_refused_one_leaves_none(stand, served):
    code, session = stand("c8", "export")
    assert code == 0
    assert _read(session / "export-1.json")["head"] == _head(served) == _read(session / "export.json")["head"]

    code, refused = stand("c64", "export", STAND_IN_EXPORT_CODE="2")
    assert code == 2 and (refused / "export-1.json").is_file() and not (refused / "export.json").exists()


def test_a_lay_puts_the_tree_on_its_first_commit_and_a_named_start_on_top_of_it(stand, served, environ):
    first = _head(served)
    (served / "campaign.py").write_text("# what a campaign left\n")
    tree.commit_as_it_stands(served, environ)
    assert _head(served) != first

    code, session = stand("c8", "lay")
    assert code == 0 and _head(served) == first and not (served / "campaign.py").exists()
    assert _read(session / "lay-1.json") == {
        "argv": ["lay", "--config", str(session.parent.parent / "c8.json")],
        "repository": True, "from": None, "launches": 0, "head": first,
    }  # fmt: skip

    code, session = stand("c8-2", "lay", "--from", "/sessions/merge-1/engine")
    assert code == 0 and (served / "laid_from.py").is_file()
    laid = _read(session / "lay-1.json")
    assert laid["from"] == "/sessions/merge-1/engine" and laid["head"] == _head(served) != first
    # Where the session began is in its own record, by the commit and by the tree, which is the same anywhere.
    assert _read(session / "start.json") == {"head": _head(served), "tree": _tree(served)}

    code, session = stand("c8-3", "lay", STAND_IN_LAY_CODE="2")
    assert code == 2 and "head" not in _read(session / "lay-1.json")


def test_a_lay_refuses_a_tree_that_is_no_repository(stand, served, environ):
    tree.unmake(served)
    code, session = stand("c8", "lay")
    assert code == 2 and _read(session / "lay-1.json")["repository"] is False


def _two_campaigns(stand):
    """Two finished campaigns with an export each: the base, and an addition that kept one more flag."""
    _, onto = stand("c8", "export")
    (onto / "workspace_config.json").write_text(
        json.dumps({"workspace_config": {"server_flags": "--max-num-seqs 256 --of-the-base 1", "server_env": {}}})
    )
    _, add = stand("c64", "export")
    (add / "seen-1.json").write_text(json.dumps({"config": {"server_flags": "--max-num-seqs 256"}}))
    (add / "workspace_config.json").write_text(
        json.dumps({"workspace_config": {"server_flags": "--max-num-seqs 256 --of-the-addition 2", "server_env": {}}})
    )
    return onto, add


@pytest.mark.parametrize("became", MERGES)
def test_a_merge_leaves_its_session_as_a_campaign_s_at_its_end_and_says_what_became_of_the_addition(
    stand, served, became
):
    onto, add = _two_campaigns(stand)
    before = _head(served)
    code, session = stand("merge-1", "merge", "--onto", str(onto), "--add", str(add), STAND_IN_MERGE=became)
    assert code == 0
    asked = _read(session / "merge-1.json")
    assert (asked["onto"], asked["add"], asked["start"], asked["repository"]) == (str(onto), str(add), None, True)

    outcome = _read(session / "merge.json")
    kept = _read(session / "workspace_config.json")["workspace_config"]["server_flags"]
    record = _read(session / "session.json")
    assert _read(session / "exit.json")["outcome"] == "finished"
    assert _read(session / "kept.json")["workspace"] == _head(served) == _read(session / "export.json")["head"]
    assert (session / "checkpoints" / "LATEST").is_file()
    assert (outcome["outcome"], outcome["onto"], outcome["add"], outcome["head"]) == (
        became, str(onto), str(add), _head(served)
    )  # fmt: skip
    # The session began on the base, whatever became of the addition.
    assert _read(session / "start.json")["head"] == before
    if became == "kept":
        assert outcome["ab"]["gain_pct"] == 10.0 and not outcome["reason"]
        assert kept == "--max-num-seqs 256 --of-the-base 1 --of-the-addition 2"
        assert _head(served) != before and (served / "merged.py").is_file()
        assert [row["decision"] for row in record["lessons"]] == ["BASELINE", "KEEP"]
        assert (record["baseline"], record["best_metric"]) == (1000.0, 1100.0)
        return
    # An addition that was not kept leaves the base's launch and the base's tree.
    assert kept == "--max-num-seqs 256 --of-the-base 1" and _head(served) == before
    if became == "dropped":
        assert outcome["reason"] and outcome["ab"]["gain_pct"] == 0.0
        assert [row["decision"] for row in record["lessons"]] == ["BASELINE", "REVERT"]
        assert (record["baseline"], record["best_metric"]) == (1000.0, 1000.0)
        return
    # The two trees were not measured: the session holds no baseline, and the record says why.
    assert record == {"lessons": []} and outcome["ab"] is None
    if became == "conflict":
        assert outcome["reason"] and outcome["paths"] and outcome["keys"]
    if became == "not_integrated":
        assert outcome["reason"] and outcome["package"]


@pytest.mark.parametrize("asked", [2, 3, 73, 75])
def test_a_merge_that_exits_another_way_writes_nothing_of_an_end(stand, asked):
    onto, add = _two_campaigns(stand)
    code, session = stand(
        "merge-1", "merge", "--onto", str(onto), "--add", str(add), "--start", str(onto), STAND_IN_MERGE_CODE=str(asked)
    )
    assert code == asked and _read(session / "merge-1.json")["start"] == str(onto)
    assert not (session / "exit.json").exists() and not (session / "merge.json").exists()


def test_a_merge_refuses_a_session_that_has_no_export(stand, tmp_path):
    onto, add = _two_campaigns(stand)
    (add / "export.json").unlink()
    code, session = stand("merge-1", "merge", "--onto", str(onto), "--add", str(add))
    assert code == 2 and not (session / "exit.json").exists()
