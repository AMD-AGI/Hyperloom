# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An A/B's arm is every tree the server runs (arbor/execute/arms.py): each editable package's commit, with the
libraries its sources are built into."""

from __future__ import annotations

import pytest

from arbor.execute import arms, builds, kept, trees
from arbor.execute.workspace import HOST
from arbor.tests.test_builds import _build, _change, _git, _lib, _meta_change, _wheel, _world
from arbor.tests.test_builds import _identity  # noqa: F401 - the fixture


def _kept_change(tmp_path):
    """A campaign that kept one change to a compiled package: its source edited and its library built from it."""
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n", built="built from iteration 1")
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    return config, tree, session


def _source(tree):
    return (tree / "csrc" / "gemm.cu").read_text()


def test_the_base_arm_has_the_package_s_base_sources_and_builds_its_own_library(tmp_path):
    config, tree, session = _kept_change(tmp_path)

    said = arms.enter(HOST, config, session, "base", arms.base(session))

    assert _source(tree) == "base\n", "the base arm does not hold the campaign's KEEP in the package"
    assert not (tree / "aiter" / "jit" / "module_gemm.so").exists(), "nor its library: the arm builds its own"
    assert said["built_anew"] == [str(tree)] and said["missing"] == [] and arms.pending(session)


def test_each_arm_keeps_its_own_library_across_rounds_and_the_current_arm_s_is_the_kept_point_s(tmp_path):
    config, tree, session = _kept_change(tmp_path)
    arms.enter(HOST, config, session, "base", arms.base(session))
    _build(tree, "aiter/jit/module_gemm.so", "built by the base arm")          # its server's first start
    arms.leave(HOST, config, session, "base")

    said = arms.enter(HOST, config, session, "current", None)
    assert (_source(tree), _lib(tree)) == ("faster\n", "built from iteration 1"), "the kept binary, not a rebuild"
    assert said["placed"] == [str(tree)] and said["built_anew"] == []
    arms.leave(HOST, config, session, "current")

    said = arms.enter(HOST, config, session, "base", arms.base(session))        # the next round: C B, then B C
    assert (_source(tree), _lib(tree)) == ("base\n", "built by the base arm"), "built once, then put in place"
    assert said["placed"] == [str(tree)] and said["built_anew"] == []


def test_the_trees_and_the_libraries_are_put_back_where_the_a_b_started(tmp_path):
    config, tree, session = _kept_change(tmp_path)
    before = builds.built(HOST, str(tree))
    head = _git(tree, "rev-parse", "HEAD")
    arms.enter(HOST, config, session, "base", arms.base(session))
    _build(tree, "aiter/jit/module_gemm.so", "built by the base arm")
    _build(tree, "aiter/jit/module_only_base.so", "a module only the base arm loads")
    arms.leave(HOST, config, session, "base")

    assert arms.restore(HOST, config, session) == []

    assert (_source(tree), _lib(tree)) == ("faster\n", "built from iteration 1")
    assert _git(tree, "rev-parse", "HEAD") == head and _git(tree, "symbolic-ref", "--short", "HEAD")
    assert builds.built(HOST, str(tree)) == before, "the same files, by size, time and inode"
    assert not (session / arms.FILE).exists() and not (tree / ".git" / arms.DIR).exists()
    assert not arms.pending(session) and arms.restore(HOST, config, session) == []


def test_an_a_b_killed_in_the_base_arm_is_put_back_by_the_next_pass_s_start(tmp_path, capsys):
    config, tree, session = _kept_change(tmp_path)
    arms.enter(HOST, config, session, "base", arms.base(session))
    assert arms.pending(session) and _source(tree) == "base\n"

    kept.refresh(HOST, config, session, 2)             # the next pass's start, before anything reads the trees

    assert (_source(tree), _lib(tree)) == ("faster\n", "built from iteration 1") and not arms.pending(session)
    assert "an A/B's arms were still in the editable trees" in capsys.readouterr().out
    assert kept.load(session)["trees"][str(tree)] == _git(tree, "rev-parse", "HEAD"), "the kept point did not move"


def test_a_package_built_into_another_s_tree_takes_that_tree_s_libraries_with_its_arm(tmp_path):
    config, lib, meta, session = _wheel(tmp_path)
    _meta_change(meta, session, 1, "faster\n")
    _build(lib, "jit/module_gemm.so", "built from iteration 1")
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})

    said = arms.enter(HOST, config, session, "base", arms.base(session))
    assert (meta / "csrc" / "gemm.cu").read_text() == "base\n" and said["built_anew"] == [str(lib)]
    assert not (lib / "jit" / "module_gemm.so").exists()
    assert arms.restore(HOST, config, session) == []
    assert (lib / "jit" / "module_gemm.so").read_text() == "built from iteration 1"


def test_a_base_taken_in_a_later_container_is_said_since_it_is_not_the_campaign_s_start(tmp_path, monkeypatch):
    import json
    config, tree, session = _kept_change(tmp_path)
    record = json.loads((session / trees.FILE).read_text())
    assert record[trees.STARTED_IN] == record["container"] and trees.rebased(session) is False
    assert arms.enter(HOST, config, session, "base", arms.base(session))["rebased"] == []
    assert arms.restore(HOST, config, session) == []

    # A resume in a new container: the trees get new baselines there, which hold the earlier KEEP.
    monkeypatch.setattr(trees, "_container_id", lambda container: "a-later-container")
    trees.ensure(HOST, config, session)
    record = json.loads((session / trees.FILE).read_text())
    assert record["container"] == "a-later-container" and record[trees.STARTED_IN] != "a-later-container"
    assert trees.rebased(session) is True and _source(tree) == "faster\n"

    said = arms.enter(HOST, config, session, "base", arms.base(session))
    assert said["rebased"] == [str(tree)] and said["missing"] == [], "the commit is there, and is not the start"
    assert arms.enter(HOST, config, session, "current", None)["rebased"] == [], "only an arm set to a baseline"
    assert arms.restore(HOST, config, session) == []

    # A record written before the first container was kept says nothing until the container changes.
    (session / trees.FILE).write_text(json.dumps({"container": "a-later-container", "trees": arms.base(session)}))
    assert trees.rebased(session) is None
    trees.ensure(HOST, config, session)
    assert trees.rebased(session) is None, "the same container: still not known"


def test_a_base_commit_that_is_gone_leaves_the_tree_as_it_is_and_is_said(tmp_path):
    config, tree, session = _kept_change(tmp_path)
    said = arms.enter(HOST, config, session, "base", {str(tree): "0" * 40})
    assert said["missing"] == [str(tree)] and said["built_anew"] == []
    assert (_source(tree), _lib(tree)) == ("faster\n", "built from iteration 1"), "nothing of the package's gain"
    assert arms.restore(HOST, config, session) == []


def test_a_tree_with_uncommitted_changes_is_refused_before_anything_moves(tmp_path):
    config, tree, session = _kept_change(tmp_path)
    (tree / "csrc" / "gemm.cu").write_text("half an edit\n")
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        arms.enter(HOST, config, session, "base", arms.base(session))
    assert _source(tree) == "half an edit\n" and not arms.pending(session)


def test_without_editable_trees_an_arm_is_the_workspace_alone(tmp_path):
    config, _tree, session = _kept_change(tmp_path)
    bare = {**config, "editable_packages": []}
    assert arms.begin(HOST, bare, session) == {} and arms.enter(HOST, bare, session, "base", {}) == {}
    assert not arms.pending(session) and arms.restore(HOST, bare, session) == []
    assert trees.paths(bare) == []


def test_an_arm_names_as_built_anew_only_a_tree_whose_libraries_it_removed(tmp_path):
    """A package of Python alone has no library. Its arm was said to have built it anew, on a node, where nothing
    was built: the list is of the trees whose libraries were removed for the arm."""
    config, tree, session = _kept_change(tmp_path)
    (tree / "aiter" / "jit" / "module_gemm.so").unlink()          # the tree holds no library when the A/B begins
    said = arms.enter(HOST, config, session, "base", arms.base(session))
    assert _source(tree) == "base\n" and said["built_anew"] == [] and said["placed"] == []
