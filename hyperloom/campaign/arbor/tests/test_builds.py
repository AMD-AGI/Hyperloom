# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What an editable tree was built into goes back with its sources (arbor/execute/builds.py)."""

from __future__ import annotations

import json
import os
import shutil

import pytest

from arbor.execute import builds, kept, trees
from arbor.execute.workspace import HOST
from arbor.tests.test_kept import _git, _identity  # noqa: F401 - _identity: the fixture


def _build(tree, name, text, at=None):
    """A library as a build writes it: a new file in the old one's place."""
    lib = tree / name
    lib.parent.mkdir(parents=True, exist_ok=True)
    fresh = lib.with_suffix(".so.tmp")
    fresh.write_text(text)
    if at:
        os.utime(fresh, (at, at))
    os.replace(fresh, lib)
    return lib


def _ensured(tmp_path, files, *packages):
    """The workspace ``tmp_path / "vllm"`` committed at its base once ``files`` are written (a tree and a name
    each), a session, and the config that names the workspace and then ``packages`` as editable, the trees
    ensured: (config, session)."""
    ws = tmp_path / "vllm"
    for repo, name in files:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("base\n")
    _git(ws, "init", "-q")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "base")
    session = tmp_path / "sessions" / "s"
    session.mkdir(parents=True)
    config = {
        "docker_container": HOST,
        "workspace_root": str(ws),
        "session_root": str(session),
        "editable_packages": [{"name": "vllm", "path": str(ws)}, *packages],
    }
    trees.ensure(HOST, config, session)
    return config, session


def _world(tmp_path):
    """A workspace and an editable package with one library built from its source, the kept point at the start."""
    ws, tree = tmp_path / "vllm", tmp_path / "aiter"
    config, session = _ensured(
        tmp_path, ((ws, "serve.py"), (tree, "csrc/gemm.cu")), {"name": "aiter", "path": str(tree)}
    )
    _build(tree, "aiter/jit/module_gemm.so", "built from base", at=1_000_000)
    kept.ensure(HOST, config, session)
    return config, ws, tree, session


def _change(tree, session, n, text, built=None):
    """Iteration ``n`` edits the package's source, builds it (or not), and commits, as the loop does."""
    (tree / "csrc" / "gemm.cu").write_text(text)
    if built:
        _build(tree, "aiter/jit/module_gemm.so", built)
    iter_dir = session / f"iter_{n}"
    iter_dir.mkdir(exist_ok=True)
    trees.commit(HOST, [str(tree)], f"iter-{n}: gemm", iter_dir)


def _lib(tree):
    return (tree / "aiter" / "jit" / "module_gemm.so").read_text()


def test_a_kept_point_notes_what_its_trees_were_built_into_and_the_libraries_are_in_no_commit(tmp_path):
    config, _ws, tree, session = _world(tmp_path)
    doc = json.loads((session / builds.FILE).read_text())
    assert list(doc["trees"][str(tree)]) == ["aiter/jit/module_gemm.so"]
    assert (tree / ".git" / builds.KEPT_DIR / "aiter" / "jit" / "module_gemm.so").read_text() == "built from base"
    assert _git(tree, "ls-files") == "csrc/gemm.cu" and _git(tree, "status", "--porcelain") == ""


def test_a_restore_puts_back_the_library_the_kept_sources_were_built_into(tmp_path, capsys):
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n", built="built from iteration 1")
    assert _lib(tree) == "built from iteration 1"

    kept.restore(HOST, config, session, 1, "reverted")

    assert (tree / "csrc" / "gemm.cu").read_text() == "base\n" and _lib(tree) == "built from base"
    assert "1 put back as the kept point had it" in capsys.readouterr().out
    assert json.loads((session / builds.FILE).read_text())["taken"] == {"1": {str(tree): ["aiter/jit/module_gemm.so"]}}


def test_a_revert_that_already_undid_the_commit_still_takes_the_library_back(tmp_path):
    # A REVERT reverts the iteration's own commit first, so the restore finds the sources as kept: the trees the
    # iteration committed are what says the change touched them.
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n", built="built from iteration 1")
    assert trees.revert(HOST, [str(tree)], "iter-1: gemm") == [str(tree)]

    assert kept.restore(HOST, config, session, 1, "reverted") == []
    assert _lib(tree) == "built from base"


def test_a_library_first_built_by_the_change_is_removed_and_one_rewritten_in_place_too(tmp_path, capsys):
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n")
    _build(tree, "aiter/jit/module_new.so", "a module only the change has")
    (tree / "aiter" / "jit" / "module_gemm.so").write_text("rewritten where it stood")  # the link changes with it

    kept.restore(HOST, config, session, 1, "not measured")

    assert not (tree / "aiter" / "jit" / "module_new.so").exists()
    assert not (tree / "aiter" / "jit" / "module_gemm.so").exists(), "not the kept one, and not left to be served"
    out = capsys.readouterr().out
    assert "1 built since removed" in out and "1 rewritten in place and removed" in out


def test_a_tree_the_change_did_not_touch_keeps_what_was_built_in_it_meanwhile(tmp_path, capsys):
    # A change to the workspace alone: the package's sources are the kept ones, so a module the server built from
    # them during the iteration is theirs, and joins the kept point's list instead of being built at every start.
    config, ws, tree, session = _world(tmp_path)
    (ws / "serve.py").write_text("changed\n")
    _git(ws, "commit", "-qam", "iter-1: serve")
    (session / "iter_1").mkdir()
    _build(tree, "aiter/jit/module_lazy.so", "built from the kept sources")

    assert kept.restore(HOST, config, session, 1, "reverted") == [str(ws)]

    assert (tree / "aiter" / "jit" / "module_lazy.so").read_text() == "built from the kept sources"
    assert "builds:" not in capsys.readouterr().out
    assert "aiter/jit/module_lazy.so" in json.loads((session / builds.FILE).read_text())["trees"][str(tree)]


def test_a_keep_s_libraries_are_the_next_kept_point_s(tmp_path):
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n", built="built from iteration 1")
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    _change(tree, session, 2, "faster still\n", built="built from iteration 2")

    kept.after_pass(HOST, config, session, 2, {"decision": "REVERT"})

    assert (tree / "csrc" / "gemm.cu").read_text() == "faster\n" and _lib(tree) == "built from iteration 1"


def test_a_library_built_again_with_no_change_to_its_sources_goes_back_at_the_kept_point(tmp_path, capsys):
    # A probe that changed no tracked file ran the package's own tool, which built one of its libraries again: a
    # new file in the old one's place. Taken as the kept point's, it was what the next change's server loaded.
    config, _ws, tree, session = _world(tmp_path)
    listed = json.loads((session / builds.FILE).read_text())["trees"][str(tree)]["aiter/jit/module_gemm.so"]
    _build(tree, "aiter/jit/module_gemm.so", "built again by a tool")
    _build(tree, "aiter/jit/module_lazy.so", "first built during the probe")

    kept.after_pass(HOST, config, session, 3, {"decision": "PROBE"})

    assert _lib(tree) == "built from base", "the kept point's own, from its link"
    assert (tree / "aiter" / "jit" / "module_lazy.so").read_text() == "first built during the probe"
    out = capsys.readouterr().out
    assert "1 put back as the kept point had it" in out and "(iteration 3)" in out
    doc = json.loads((session / builds.FILE).read_text())
    assert sorted(doc["trees"][str(tree)]) == ["aiter/jit/module_gemm.so", "aiter/jit/module_lazy.so"]
    assert doc["trees"][str(tree)]["aiter/jit/module_gemm.so"] == listed
    assert doc["put_back"] == {"3": {str(tree): {"back": ["aiter/jit/module_gemm.so"], "refused": []}}}


def test_a_library_that_went_missing_with_no_change_to_its_sources_goes_back_at_the_kept_point(tmp_path, capsys):
    # Left missing, it is built alone when the package next needs it, beside the ones built before it.
    config, _ws, tree, session = _world(tmp_path)
    (tree / "aiter" / "jit" / "module_gemm.so").unlink()

    kept.after_pass(HOST, config, session, 3, {"decision": "PROBE"})

    assert _lib(tree) == "built from base"
    assert "1 put back as the kept point had it" in capsys.readouterr().out
    doc = json.loads((session / builds.FILE).read_text())
    assert list(doc["trees"][str(tree)]) == ["aiter/jit/module_gemm.so"]
    assert doc["put_back"] == {"3": {str(tree): {"back": ["aiter/jit/module_gemm.so"], "refused": []}}}


def test_a_library_rewritten_where_it_stood_is_left_and_the_kept_point_s_list_refuses_it(tmp_path, capsys):
    # Its link changed with it, so nothing holds the kept one. It is not removed at a kept point, where nothing
    # says the package builds a missing library again, and it is not taken as the kept point's either: the list
    # keeps its own entry, and the next change to the tree that is taken back removes the file, as a sweep does.
    config, _ws, tree, session = _world(tmp_path)
    listed = json.loads((session / builds.FILE).read_text())["trees"][str(tree)]
    (tree / "aiter" / "jit" / "module_gemm.so").write_text("rewritten where it stood")  # the link changes with it

    kept.after_pass(HOST, config, session, 3, {"decision": "PROBE"})

    assert _lib(tree) == "rewritten where it stood", "left as it is"
    out = capsys.readouterr().out
    assert "1 rewritten in place and left as it is" in out and "put back" not in out
    doc = json.loads((session / builds.FILE).read_text())
    assert doc["put_back"] == {"3": {str(tree): {"back": [], "refused": ["aiter/jit/module_gemm.so"]}}}
    assert doc["trees"][str(tree)] == listed, "the kept point's entry, not the rewritten file's"

    _change(tree, session, 4, "faster\n")
    kept.restore(HOST, config, session, 4, "reverted")

    assert not (tree / "aiter" / "jit" / "module_gemm.so").exists(), "not the kept point's: it goes with the change"
    assert "1 rewritten in place and removed" in capsys.readouterr().out


def test_a_library_built_again_in_a_tree_a_taken_back_change_did_not_touch_goes_back_too(tmp_path, capsys):
    # The same fault by the other path: a change to the workspace alone is taken back, and during its iteration
    # something built the package's library again. The restore's own note took it as the kept point's.
    config, ws, tree, session = _world(tmp_path)
    (ws / "serve.py").write_text("changed\n")
    _git(ws, "commit", "-qam", "iter-1: serve")
    (session / "iter_1").mkdir()
    _build(tree, "aiter/jit/module_gemm.so", "built again during the iteration")

    assert kept.restore(HOST, config, session, 1, "reverted") == [str(ws)]

    assert _lib(tree) == "built from base"
    out = capsys.readouterr().out
    assert "1 put back as the kept point had it" in out and "(iteration 1)" in out
    doc = json.loads((session / builds.FILE).read_text())
    assert doc["put_back"] == {"1": {str(tree): {"back": ["aiter/jit/module_gemm.so"], "refused": []}}}
    assert doc["taken"] == {}, "no change to the package was taken back: its revisit has nothing to build again"


def test_a_session_in_which_no_library_was_put_back_or_refused_records_neither(tmp_path, capsys):
    # A start, a kept finding whose change was built, a library first built under the kept sources and a KEEP
    # with no change, a REVERT: every library is its sources', and nothing is said or recorded of a put-back.
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n", built="built from iteration 1")
    kept.after_pass(HOST, config, session, 1, {"decision": "PROBE"})
    _build(tree, "aiter/jit/module_lazy.so", "first built under the kept sources")
    kept.after_pass(HOST, config, session, 2, {"decision": "KEEP"})
    _change(tree, session, 3, "faster still\n", built="built from iteration 3")
    kept.after_pass(HOST, config, session, 3, {"decision": "REVERT"})

    assert _lib(tree) == "built from iteration 1"
    doc = json.loads((session / builds.FILE).read_text())
    assert set(doc) == {"container", "trees", "sources", "taken", "ts"}, "no put_back, and no refused"
    assert doc["sources"] == {str(tree): _git(tree, "rev-parse", "HEAD^{tree}")}, "what the list was made from"
    assert "the kept point's still" not in capsys.readouterr().out, "the line of a library put back or refused"


def test_a_keep_keeps_a_library_built_again_with_no_change_to_its_sources_and_says_so(tmp_path, capsys):
    # The KEEP's gate measured the server on the library as it stands (a compile flag the change set in the
    # server's environment, say): the kept tree is what was measured, so the list takes it, and the log says it.
    config, ws, tree, session = _world(tmp_path)
    listed = json.loads((session / builds.FILE).read_text())["trees"][str(tree)]["aiter/jit/module_gemm.so"]
    (ws / "serve.py").write_text("changed\n")
    _git(ws, "commit", "-qam", "iter-1: serve")
    _build(tree, "aiter/jit/module_gemm.so", "built again under the change")

    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})

    assert _lib(tree) == "built again under the change"
    out = capsys.readouterr().out
    assert "1 kept as it is with this KEEP" in out and "(iteration 1)" in out and "put back" not in out
    doc = json.loads((session / builds.FILE).read_text())
    assert doc["put_back"] == {"1": {str(tree): {"back": [], "refused": [], "kept": ["aiter/jit/module_gemm.so"]}}}
    assert doc["trees"][str(tree)]["aiter/jit/module_gemm.so"] != listed, "the list takes the file that stands"
    # It is the kept point's from here on: a later change to the package that is taken back gives way to it.
    _change(tree, session, 2, "faster\n", built="built from iteration 2")
    kept.after_pass(HOST, config, session, 2, {"decision": "REVERT"})
    assert _lib(tree) == "built again under the change"


def test_a_kept_point_recorded_again_at_a_pass_start_does_not_keep_what_was_rewritten_since(tmp_path, capsys):
    config, ws, tree, session = _world(tmp_path)
    (ws / "serve.py").write_text("changed\n")
    _git(ws, "commit", "-qam", "iter-1: serve")
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    listed = json.loads((session / builds.FILE).read_text())["trees"][str(tree)]["aiter/jit/module_gemm.so"]
    # Iteration 2 committed to the workspace and was never kept (its restore never ran); meanwhile the package's
    # library was rewritten where it stood, with no change to the package's sources.
    (ws / "serve.py").write_text("changed again\n")
    _git(ws, "commit", "-qam", "iter-2: serve")
    (tree / "aiter" / "jit" / "module_gemm.so").write_text("rewritten where it stood, after the KEEP")
    capsys.readouterr()

    kept.refresh(HOST, config, session, 3)

    # The pass start takes iteration 2 back and records the KEEP's point again, under its own name. Its gate ran
    # before the file was rewritten: the file is refused, as at any kept point that is not a KEEP, and said once.
    point = kept.load(session)
    assert (point["iteration"], point["verdict"]) == (1, "keep")
    out, doc = capsys.readouterr().out, json.loads((session / builds.FILE).read_text())
    assert out.count("1 rewritten in place and left as it is") == 1 and "(iteration 2)" in out
    assert "kept as it is with this KEEP" not in out, "no gate measured the server on the rewritten file"
    assert doc["trees"][str(tree)]["aiter/jit/module_gemm.so"] == listed, "the list keeps the kept point's own entry"
    assert doc["refused"] == {str(tree): builds.built(HOST, str(tree))}, "the file as it stands"
    assert doc["put_back"] == {"2": {str(tree): {"back": [], "refused": ["aiter/jit/module_gemm.so"]}}}


def test_a_library_built_again_since_a_keep_goes_back_at_the_pass_start_that_records_it_again(tmp_path, capsys):
    # A new file in the old one's place, built after the KEEP's gate ran: not what the KEEP measured. The sweep's
    # closing note puts it back, under the iteration that is taken back, before the point is recorded again.
    config, ws, tree, session = _world(tmp_path)
    (ws / "serve.py").write_text("changed\n")
    _git(ws, "commit", "-qam", "iter-1: serve")
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    (ws / "serve.py").write_text("changed again\n")
    _git(ws, "commit", "-qam", "iter-2: serve")
    _build(tree, "aiter/jit/module_gemm.so", "built again after the KEEP")
    capsys.readouterr()

    kept.refresh(HOST, config, session, 3)

    assert _lib(tree) == "built from base" and kept.load(session)["verdict"] == "keep"
    out, doc = capsys.readouterr().out, json.loads((session / builds.FILE).read_text())
    assert out.count("1 put back as the kept point had it") == 1 and "(iteration 2)" in out
    assert "with this KEEP" not in out
    assert doc["put_back"] == {"2": {str(tree): {"back": ["aiter/jit/module_gemm.so"], "refused": []}}}


def test_a_kept_point_moved_by_an_integration_does_not_keep_what_was_rewritten_either(tmp_path, capsys):
    # The master's integration moves the kept point to a keep's commits, under the verdict KEEP, once its A/B's
    # arms are put back, and does so again when a round is taken up after a kill: no gate has just measured the
    # server on what stands then.
    from arbor.launcher import integrate

    config, _ws, tree, session = _world(tmp_path)
    listed = json.loads((session / builds.FILE).read_text())["trees"][str(tree)]
    (tree / "aiter" / "jit" / "module_gemm.so").write_text("rewritten where it stood")
    capsys.readouterr()

    integrate._move_kept(HOST, config, session, 1, {"iteration": 4, "order": "a"})

    point = kept.load(session)
    assert (point["iteration"], point["verdict"], point["label"]) == (4, "KEEP", "integrate round 1, order a")
    out, doc = capsys.readouterr().out, json.loads((session / builds.FILE).read_text())
    assert "1 rewritten in place and left as it is" in out and "with this KEEP" not in out
    assert doc["trees"][str(tree)] == listed, "the list keeps the kept point's own entry"
    assert doc["put_back"] == {"4": {str(tree): {"back": [], "refused": ["aiter/jit/module_gemm.so"]}}}


def test_a_refused_library_is_said_once_for_as_long_as_it_is_the_same_file(tmp_path, capsys):
    config, _ws, tree, session = _world(tmp_path)
    listed = json.loads((session / builds.FILE).read_text())["trees"][str(tree)]
    (tree / "aiter" / "jit" / "module_gemm.so").write_text("rewritten where it stood")
    kept.after_pass(HOST, config, session, 3, {"decision": "PROBE"})

    kept.after_pass(HOST, config, session, 4, {"decision": "PROBE"})

    assert capsys.readouterr().out.count("rewritten in place and left") == 1, "two kept points, one line"
    doc = json.loads((session / builds.FILE).read_text())
    assert list(doc["put_back"]) == ["3"] and doc["trees"][str(tree)] == listed, "still refused by the list"
    assert doc["refused"] == {str(tree): builds.built(HOST, str(tree))}, "the file as it was refused"
    # Rewritten once more it is another file, and is said again.
    (tree / "aiter" / "jit" / "module_gemm.so").write_text("rewritten where it stood, a second time")
    kept.after_pass(HOST, config, session, 5, {"decision": "PROBE"})
    assert "1 rewritten in place and left as it is" in capsys.readouterr().out
    assert list(json.loads((session / builds.FILE).read_text())["put_back"]) == ["3", "5"]


def test_a_kept_point_whose_list_was_never_made_does_not_bring_the_one_before_it_back(tmp_path, monkeypatch, capsys):
    # A process cut between a kept point's two files: kept.json has the KEEP's commits, and the list and its links
    # are still those of the kept point before it. By the commits the tree did not change at the next kept point;
    # by the sources recorded with the list it did, so the list's library is not its sources'.
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n", built="built from iteration 1")
    with monkeypatch.context() as cut:
        cut.setattr(builds, "note", lambda *args, **kwargs: {})
        kept.record(HOST, config, session, kept.Point(1, "keep"))
    assert kept.load(session)["iteration"] == 1, "the kept point is recorded, and its list was not made"

    kept.after_pass(HOST, config, session, 2, {"decision": "PROBE"})

    assert _lib(tree) == "built from iteration 1", "built from the sources that stand: nothing older comes back"
    assert "the kept point's still" not in capsys.readouterr().out
    doc = json.loads((session / builds.FILE).read_text())
    assert "put_back" not in doc and doc["sources"] == {str(tree): _git(tree, "rev-parse", "HEAD^{tree}")}
    # The list is made now, from these sources: the next library built again with no change does go back.
    _build(tree, "aiter/jit/module_gemm.so", "built again by a tool")
    kept.after_pass(HOST, config, session, 3, {"decision": "PROBE"})
    assert _lib(tree) == "built from iteration 1"


def test_a_tree_the_harness_moved_keeps_its_library_when_another_s_commit_is_taken_back_at_a_pass_start(tmp_path):
    # A pass start finds a commit never kept in the workspace, and the package moved by the harness's own commit
    # since its list was made (what the harness committed between passes stays). The sweep of the first does not
    # touch the package; its sources are not the list's any more, so the library built from them is left.
    config, ws, tree, session = _world(tmp_path)
    (session / "session.json").write_text(
        json.dumps({"lessons": [{"iteration": 1, "decision": "REVERT", "verdict": "REVERT"}]})
    )
    (ws / "serve.py").write_text("changed\n")
    _git(ws, "commit", "-qam", "iter-1: serve")
    (tree / "csrc" / "gemm.cu").write_text("integrated\n")
    _git(tree, "commit", "-qam", "integrate a worker's KEEP")
    _build(tree, "aiter/jit/module_gemm.so", "built from the integrated sources")

    moved = kept.refresh(HOST, config, session, 2)

    assert moved and "never kept" in moved["line"] and (ws / "serve.py").read_text() == "base\n"
    assert (tree / "csrc" / "gemm.cu").read_text() == "integrated\n"
    assert _lib(tree) == "built from the integrated sources", "not the library of the sources before the commit"
    doc = json.loads((session / builds.FILE).read_text())
    assert "put_back" not in doc and doc["sources"] == {str(tree): _git(tree, "rev-parse", "HEAD^{tree}")}


def test_a_list_with_no_sources_recorded_takes_what_stands_and_records_them(tmp_path, capsys):
    # A record made before lists said what they were built from: nothing tells whether the tree changed since.
    config, _ws, tree, session = _world(tmp_path)
    doc = json.loads((session / builds.FILE).read_text())
    (session / builds.FILE).write_text(json.dumps({k: v for k, v in doc.items() if k != "sources"}))
    _build(tree, "aiter/jit/module_gemm.so", "built since, from who knows what")

    kept.after_pass(HOST, config, session, 1, {"decision": "PROBE"})

    assert _lib(tree) == "built since, from who knows what"
    assert "the kept point's still" not in capsys.readouterr().out
    assert json.loads((session / builds.FILE).read_text())["sources"] == {
        str(tree): _git(tree, "rev-parse", "HEAD^{tree}")
    }
    # From then on the list says what it was made from: the next library built again with no change goes back.
    _build(tree, "aiter/jit/module_gemm.so", "built again by a tool")
    kept.after_pass(HOST, config, session, 2, {"decision": "PROBE"})
    assert _lib(tree) == "built since, from who knows what"


def test_a_revisit_has_the_package_build_its_whole_set_not_the_one_library_that_differed(tmp_path):
    # A serving image's prebuilt libraries did not take one of them rebuilt alone: the server failed at its first
    # call. A revisit therefore removes every library of the package the change had built in.
    config, _ws, tree, session = _world(tmp_path)
    _build(tree, "aiter/jit/module_core.so", "the core, built from base", at=1_000_000)
    kept.record(HOST, config, session)
    _change(tree, session, 1, "faster\n", built="built from iteration 1")  # one library of two differs
    kept.restore(HOST, config, session, 1, "not measured")
    assert _lib(tree) == "built from base"

    gone = builds.again(HOST, config, session, 1)

    assert gone == {str(tree): ["aiter/jit/module_core.so", "aiter/jit/module_gemm.so"]}, "the set, not the one"
    assert not list((tree / "aiter" / "jit").glob("*.so"))
    said = builds.prompt_rule(
        {
            **config,
            "editable_packages": [
                config["editable_packages"][0],
                {**config["editable_packages"][1], "sources": ["csrc/*"]},
            ],
        }
    )
    assert "Remove all of them, not the one your change feeds" in said


def test_a_change_put_back_for_a_revisit_is_not_measured_on_the_kept_point_s_library(tmp_path, capsys):
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n", built="built from iteration 1")
    kept.restore(HOST, config, session, 1, "not measured")
    assert _lib(tree) == "built from base"

    assert builds.again(HOST, config, session, 1) == {str(tree): ["aiter/jit/module_gemm.so"]}

    assert not (tree / "aiter" / "jit" / "module_gemm.so").exists(), "built from the change when it is next needed"
    assert "iteration 1's change is in" in capsys.readouterr().out
    assert builds.again(HOST, config, session, 7) == {}


def test_a_restore_s_own_commit_is_not_taken_for_sources_that_moved_without_a_build(tmp_path, capsys):
    # A restore moves a tree's HEAD to a commit of its own and leaves the files the kept ones. The next pass's start
    # said the tree's sources had moved between passes, after every REVERT of a change to an editable package.
    config, _ws, tree, session = _world(tmp_path)
    (session / "session.json").write_text(
        json.dumps({"lessons": [{"iteration": 1, "decision": "REVERT", "verdict": "REVERT"}]})
    )
    _change(tree, session, 1, "faster\n", built="built from iteration 1")
    kept.after_pass(HOST, config, session, 1, {"decision": "REVERT"})
    capsys.readouterr()

    assert kept.refresh(HOST, config, session, 2)["line"] == "moved to the tree at this pass's start"
    assert "moved between passes" not in capsys.readouterr().out, "the same files as the kept point's"

    # A commit that does change the files (the master's integration of a worker's KEEP, say) is still said.
    (tree / "csrc" / "gemm.cu").write_text("integrated\n")
    _git(tree, "commit", "-qam", "integrate a worker's KEEP")
    kept.refresh(HOST, config, session, 3)
    assert "moved between passes" in capsys.readouterr().out


def test_a_pass_start_that_finds_a_commit_never_kept_takes_its_library_back_too(tmp_path):
    # A crash between an iteration's commit and its restore: the next pass's start reverts the commit.
    config, _ws, tree, session = _world(tmp_path)
    (session / "session.json").write_text(
        json.dumps({"lessons": [{"iteration": 1, "decision": "REVERT", "verdict": "REVERT"}]})
    )
    _change(tree, session, 1, "faster\n", built="built from iteration 1")

    moved = kept.refresh(HOST, config, session, 2)

    assert moved and "never kept" in moved["line"]
    assert (tree / "csrc" / "gemm.cu").read_text() == "base\n" and _lib(tree) == "built from base"


def test_a_list_made_in_another_container_is_not_taken_as_this_one_s(tmp_path, capsys):
    config, _ws, tree, session = _world(tmp_path)
    doc = json.loads((session / builds.FILE).read_text())
    (session / builds.FILE).write_text(
        json.dumps({**doc, "container": "another", "taken": {"1": {str(tree): ["aiter/jit/module_gemm.so"]}}})
    )
    taken = builds.TakenBack([str(tree)], [2])
    assert builds.sweep(HOST, config, session, taken) == {}, "nothing is taken back on its word"
    assert "another container than the one the kept point's libraries were listed in" in capsys.readouterr().out
    assert builds.again(HOST, config, session, 1) == {} and _lib(tree) == "built from base"
    assert json.loads((session / builds.FILE).read_text())["container"] != "another", "noted anew, for this one"


def _moved_to_another_container(session, name):
    """The session's record as one made in the container ``name``: this container meets it as a new one does."""
    doc = json.loads((session / builds.FILE).read_text())
    (session / builds.FILE).write_text(json.dumps({**doc, "container": name}))


def test_a_new_container_is_told_which_keep_was_measured_on_a_library_that_is_not_in_it(tmp_path, capsys):
    # A KEEP kept a library built again with no change to its sources. The session goes on in another container
    # (a hand-over, a restore), whose libraries are the image's: the one record that the KEEP was measured that
    # way is not lost with the old container's list, and the new container is told once.
    config, ws, tree, session = _world(tmp_path)
    (ws / "serve.py").write_text("changed\n")
    _git(ws, "commit", "-qam", "iter-1: serve")
    _build(tree, "aiter/jit/module_gemm.so", "built again under the change")
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    kept_there = {"1": {str(tree): {"back": [], "refused": [], "kept": ["aiter/jit/module_gemm.so"]}}}
    assert json.loads((session / builds.FILE).read_text())["put_back"] == kept_there
    _moved_to_another_container(session, "another")
    capsys.readouterr()

    builds.note(HOST, config, session)  # the first note in the new container

    out = capsys.readouterr().out
    assert "another container than the one the kept point's libraries were listed in" in out
    assert out.count("iteration 1's KEEP was measured, in another container, on libraries that were built again") == 1
    assert f"({tree}: aiter/jit/module_gemm.so)" in out and "They are not in this container" in out
    doc = json.loads((session / builds.FILE).read_text())
    assert doc["container"] != "another" and doc["put_back"] == kept_there, "this container's record has it"
    builds.note(HOST, config, session)  # a later note here keeps it and says nothing of it
    assert "KEEP was measured" not in capsys.readouterr().out
    assert json.loads((session / builds.FILE).read_text())["put_back"] == kept_there
    _moved_to_another_container(session, "a third")  # and a container after this one is told again
    builds.note(HOST, config, session)
    assert "iteration 1's KEEP was measured, in another container" in capsys.readouterr().out
    assert json.loads((session / builds.FILE).read_text())["put_back"] == kept_there


def test_what_a_keep_kept_stays_in_the_record_when_its_point_is_noted_again_in_the_same_tree(tmp_path, capsys):
    # The reader's case: the KEEP's own point is noted again in the new container (a pass's start), after a
    # library of that tree was built again there. That note puts the library back, under the KEEP's iteration and
    # the same tree: its entry must not take the KEEP's kept list out, or the container after this one is not told.
    lib = "aiter/jit/module_gemm.so"
    config, ws, tree, session = _world(tmp_path)
    (ws / "serve.py").write_text("changed\n")
    _git(ws, "commit", "-qam", "iter-1: serve")
    _build(tree, lib, "built again under the change")
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    # A new container: the record is carried at its first kept point (the kept point is recorded again there).
    _moved_to_another_container(session, "another")
    _build(tree, lib, "the image's library")
    builds.note(HOST, config, session, same=builds.Same(1))
    assert json.loads((session / builds.FILE).read_text())["put_back"] == {
        "1": {str(tree): {"back": [], "refused": [], "kept": [lib]}}
    }
    # Later in this container: the library is built again with no change, and iteration 1's point is recorded again.
    _build(tree, lib, "built again by a tool, in the new container")
    builds.note(HOST, config, session, same=builds.Same(1))
    assert _lib(tree) == "the image's library", "put back, as at any kept point no gate has just measured"
    assert json.loads((session / builds.FILE).read_text())["put_back"] == {
        "1": {str(tree): {"back": [lib], "refused": [], "kept": [lib]}}
    }
    _moved_to_another_container(session, "a third")
    capsys.readouterr()
    builds.note(HOST, config, session)
    assert "iteration 1's KEEP was measured, in another container" in capsys.readouterr().out


@pytest.mark.parametrize(
    "broken",
    [
        lambda tree: {"1": {tree: {"back": [], "refused": [], "kept": ["aiter/jit/module_gemm.so", 7]}}},
        lambda tree: {"1": {tree: {"back": [], "refused": [], "kept": [{"a": 1}, "aiter/jit/module_gemm.so"]}}},
        lambda tree: {"1": ["a list"]},
        lambda tree: {"1": "a word"},
        lambda tree: {"not a number": {}, "1": {}},
        lambda tree: ["a list"],
    ],
    ids=[
        "a number among the kept",
        "a mapping among the kept",
        "an entry that is a list",
        "an entry that is a word",
        "an iteration that is no number",
        "a list for the whole",
    ],
)
def test_a_record_edited_into_another_shape_does_not_stop_a_kept_point(tmp_path, capsys, broken):
    # note never raises. What stands under put_back in a shape this module does not write (a file edited by
    # hand; the reader's cases) is passed over: the library still goes back, and the record is written.
    config, _ws, tree, session = _world(tmp_path)
    doc = json.loads((session / builds.FILE).read_text())
    (session / builds.FILE).write_text(json.dumps({**doc, "put_back": broken(str(tree))}))
    _build(tree, "aiter/jit/module_gemm.so", "built again by a tool")

    builds.note(HOST, config, session, same=builds.Same(1))

    assert _lib(tree) == "built from base"
    assert "1 put back as the kept point had it" in capsys.readouterr().out
    entry = json.loads((session / builds.FILE).read_text())["put_back"]["1"][str(tree)]
    assert entry["back"] == ["aiter/jit/module_gemm.so"]
    assert all(isinstance(p, str) for p in entry.get("kept", [])), "only names are kept"


def test_a_new_container_is_told_nothing_where_no_keep_kept_a_library_built_again(tmp_path, capsys):
    # What another container put back or refused was its own doing: only what a KEEP kept crosses.
    config, _ws, tree, session = _world(tmp_path)
    _build(tree, "aiter/jit/module_gemm.so", "built again by a tool")
    kept.after_pass(HOST, config, session, 3, {"decision": "PROBE"})
    assert json.loads((session / builds.FILE).read_text())["put_back"] == {
        "3": {str(tree): {"back": ["aiter/jit/module_gemm.so"], "refused": []}}
    }
    _moved_to_another_container(session, "another")
    capsys.readouterr()

    builds.note(HOST, config, session)

    out = capsys.readouterr().out
    assert "another container than the one the kept point's libraries were listed in" in out
    assert "KEEP was measured" not in out
    assert "put_back" not in json.loads((session / builds.FILE).read_text())


def _unbuilt(config, session, tree, n):
    return builds.unbuilt(HOST, config, session, kept.load(session)["trees"], trees.committed(session / f"iter_{n}"))


def test_a_change_to_a_library_s_sources_that_built_nothing_is_seen_and_one_that_built_is_not(tmp_path):
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n")
    assert _unbuilt(config, session, tree, 1) == [{"tree": str(tree), "files": ["csrc/gemm.cu"], "named": False}]
    _build(tree, "aiter/jit/module_gemm.so", "built from iteration 1")
    assert _unbuilt(config, session, tree, 1) == [], "a library differs from the kept point's: it was built"


def test_an_unbuilt_change_s_revisit_removes_the_package_s_libraries_so_that_it_is_built(tmp_path):
    config, _ws, tree, session = _world(tmp_path)
    _change(tree, session, 1, "faster\n")
    builds.build_at_revisit(HOST, session, 1, [str(tree)])
    kept.restore(HOST, config, session, 1, "not measured")
    assert _lib(tree) == "built from base" and (tree / "csrc" / "gemm.cu").read_text() == "base\n"

    (tree / "csrc" / "gemm.cu").write_text("faster\n")  # the revisit puts the change back
    assert builds.again(HOST, config, session, 1) == {str(tree): ["aiter/jit/module_gemm.so"]}
    assert not (tree / "aiter" / "jit" / "module_gemm.so").exists(), "the import builds it from the change"
    _build(tree, "aiter/jit/module_gemm.so", "built from iteration 1")
    kept.restore(HOST, config, session, 1, "reverted")
    assert _lib(tree) == "built from base", "and a REVERT of the revisit puts the kept point's back"


def test_a_package_with_no_library_before_or_after_has_nothing_to_compare_and_is_not_checked(tmp_path):
    config, _ws, tree, session = _world(tmp_path)
    # Nothing built yet: no library, and no link of one (a library that only went missing goes back from its link).
    (tree / "aiter" / "jit" / "module_gemm.so").unlink()
    shutil.rmtree(tree / ".git" / builds.KEPT_DIR)
    kept.record(HOST, config, session)  # the kept point of a package with nothing built yet
    config["editable_packages"][1]["sources"] = ["csrc/*"]
    _change(tree, session, 1, "faster\n")
    assert _unbuilt(config, session, tree, 1) == [], "no kept binary the server could have loaded in its place"
    _build(tree, "aiter/jit/module_gemm.so", "built at first use, from iteration 1")
    assert _unbuilt(config, session, tree, 1) == [], "and one built at first use differs from nothing: built"


def test_the_package_s_own_sources_decide_when_the_config_names_them(tmp_path):
    config, _ws, tree, session = _world(tmp_path)
    (tree / "configs").mkdir()
    (tree / "configs" / "moe.csv").write_text("a tuned table\n")
    (tree / "aiter" / "ops.py").write_text("x = 1\n")
    iter_dir = session / "iter_1"
    iter_dir.mkdir()
    trees.commit(HOST, [str(tree)], "iter-1: a table", iter_dir)
    assert _unbuilt(config, session, tree, 1) == [], "a table and Python are not built: nothing to say"

    config["editable_packages"][1]["sources"] = ["csrc/*", "aiter/jit/optCompilerConfig.json"]
    _change(tree, session, 2, "faster\n")
    assert _unbuilt(config, session, tree, 2) == [{"tree": str(tree), "files": ["csrc/gemm.cu"], "named": True}]
    config["editable_packages"][1]["sources"] = ["hsa/*"]
    assert _unbuilt(config, session, tree, 2) == [], "not among the sources the config names"
    assert builds.unbuilt(HOST, {**config, "editable_packages": []}, session, {}, {}) == []


def test_the_proposing_turn_is_told_to_build_what_it_changes_where_a_package_names_its_sources(tmp_path):
    config, _ws, _tree, _session = _world(tmp_path)
    assert builds.prompt_rule(config) == "" and builds.prompt_rule({}) == "" and builds.prompt_rule(None) == ""
    config["editable_packages"][1]["sources"] = ["csrc/*", "aiter/jit/optCompilerConfig.json"]
    said = builds.prompt_rule(config)
    assert "**Build what you change.**" in said and "`aiter` (`csrc/*`, `aiter/jit/optCompilerConfig.json`)" in said
    assert "the iteration is not measured" in said
    from arbor.policy import claude_loop

    assert claude_loop._build_rule(config).startswith("\n**Build what you change.**")
    assert claude_loop._build_rule({}) == ""


def test_sources_written_as_one_string_are_not_read_letter_by_letter_and_the_config_s_check_says_so():
    assert builds.source_patterns({"sources": "csrc/*"}) == [], "a `*` among its letters would name every file"
    assert builds.source_patterns({"sources": ["csrc/*", " ", 3, "hsa/*.S "]}) == ["csrc/*", "hsa/*.S"]
    assert builds.source_patterns({}) == [] and builds.source_patterns({"sources": None}) == []
    good = {
        "editable_packages": [
            {"name": "aiter", "path": "/ws/aiter", "sources": ["csrc/*"]},
            {"name": "vllm", "path": "/ws/vllm"},
        ]
    }
    assert builds.config_errors(good) == [] and builds.config_errors({}) == [] and builds.config_errors(None) == []
    for bad in ("csrc/*", ["csrc/*", ""], [3], {"a": 1}, None):
        said = builds.config_errors({"editable_packages": [{"name": "aiter", "path": "/ws/aiter", "sources": bad}]})
        assert len(said) == 1 and "aiter" in said[0] and "list of path patterns" in said[0], bad


# ── a package whose libraries are in another package's tree ───────────────────────────────────────────────────────


def _wheel(tmp_path):
    """An installed wheel: ``aiter`` holds the Python and the libraries, ``aiter_meta`` what they are built from."""
    ws, lib, meta = tmp_path / "vllm", tmp_path / "aiter", tmp_path / "aiter_meta"
    config, session = _ensured(
        tmp_path,
        ((ws, "serve.py"), (lib, "ops.py"), (meta, "csrc/gemm.cu")),
        {"name": "aiter", "path": str(lib)},
        {"name": "aiter_meta", "path": str(meta), "sources": ["csrc/*"], "built_into": "aiter"},
    )
    _build(lib, "jit/module_gemm.so", "built from base", at=1_000_000)
    kept.ensure(HOST, config, session)
    return config, lib, meta, session


def _meta_change(meta, session, n, text):
    (meta / "csrc" / "gemm.cu").write_text(text)
    iter_dir = session / f"iter_{n}"
    iter_dir.mkdir(exist_ok=True)
    trees.commit(HOST, [str(meta)], f"iter-{n}: gemm", iter_dir)


def test_a_change_to_one_package_s_sources_takes_back_the_libraries_in_the_package_they_are_built_into(
    tmp_path, capsys
):
    config, lib, meta, session = _wheel(tmp_path)
    assert builds.library_tree(config, str(meta)) == str(lib) and builds.library_tree(config, str(lib)) == str(lib)
    _meta_change(meta, session, 1, "faster\n")
    _build(lib, "jit/module_gemm.so", "built from iteration 1")

    kept.restore(HOST, config, session, 1, "reverted")

    assert (meta / "csrc" / "gemm.cu").read_text() == "base\n"
    assert (lib / "jit" / "module_gemm.so").read_text() == "built from base", "not left built from the reverted change"
    out = capsys.readouterr().out
    assert f"the sources of {meta} went back" in out and f"the libraries built from them in {lib} with them" in out


def test_an_unbuilt_change_is_seen_across_the_two_trees_and_its_revisit_builds_in_the_library_s_tree(tmp_path):
    config, lib, meta, session = _wheel(tmp_path)
    _meta_change(meta, session, 1, "faster\n")
    seen = builds.unbuilt(HOST, config, session, kept.load(session)["trees"], trees.committed(session / "iter_1"))
    assert seen == [{"tree": str(meta), "files": ["csrc/gemm.cu"], "named": True, "libraries": str(lib)}]
    builds.build_at_revisit(HOST, session, 1, [seen[0]["libraries"]])
    kept.restore(HOST, config, session, 1, "not measured")
    assert builds.again(HOST, config, session, 1) == {str(lib): ["jit/module_gemm.so"]}
    assert not (lib / "jit" / "module_gemm.so").exists()

    _build(lib, "jit/module_gemm.so", "built from iteration 1")
    assert (
        builds.unbuilt(HOST, config, session, kept.load(session)["trees"], trees.committed(session / "iter_1")) == []
    ), "built now: a library differs"


@pytest.mark.parametrize("decision", ["KEEP", "PROBE"])
def test_a_change_to_one_package_s_sources_that_is_kept_keeps_the_library_built_from_it_in_the_other_s_tree(
    tmp_path, capsys, decision
):
    # The libraries' tree has no change of its own, and its sources are still not the list's: a package built into
    # it changed. The library built from the change is the kept point's: not put back at a kept finding, and
    # not named at a KEEP as one built again with no change.
    config, lib, meta, session = _wheel(tmp_path)
    _meta_change(meta, session, 1, "faster\n")
    _build(lib, "jit/module_gemm.so", "built from iteration 1")

    kept.after_pass(HOST, config, session, 1, {"decision": decision})

    assert (lib / "jit" / "module_gemm.so").read_text() == "built from iteration 1"
    assert "the kept point's still" not in capsys.readouterr().out
    assert "put_back" not in json.loads((session / builds.FILE).read_text())
    # It is the kept point's from here on: a later change that is taken back gives way to it.
    _meta_change(meta, session, 2, "faster still\n")
    _build(lib, "jit/module_gemm.so", "built from iteration 2")
    kept.after_pass(HOST, config, session, 2, {"decision": "REVERT"})
    assert (lib / "jit" / "module_gemm.so").read_text() == "built from iteration 1"


def test_a_library_built_again_where_another_package_is_built_into_goes_back_when_neither_changed(tmp_path, capsys):
    config, lib, _meta, session = _wheel(tmp_path)
    _build(lib, "jit/module_gemm.so", "built again by a tool")

    kept.after_pass(HOST, config, session, 2, {"decision": "PROBE"})

    assert (lib / "jit" / "module_gemm.so").read_text() == "built from base"
    assert "1 put back as the kept point had it" in capsys.readouterr().out
    assert json.loads((session / builds.FILE).read_text())["put_back"] == {
        "2": {str(lib): {"back": ["jit/module_gemm.so"], "refused": []}}
    }


def test_built_into_names_another_editable_package_and_the_config_s_check_says_when_it_does_not(tmp_path):
    config, lib, meta, _session = _wheel(tmp_path)
    assert builds.config_errors(config) == []
    config["editable_packages"][2]["built_into"] = str(lib)
    assert builds.config_errors(config) == [] and builds.library_tree(config, str(meta)) == str(lib), "by path too"
    for bad in ("aiter_meta", "nothing-installed", ["aiter"], None):
        config["editable_packages"][2]["built_into"] = bad
        said = builds.config_errors(config)
        assert len(said) == 1 and "names another editable package" in said[0], bad
        assert builds.library_tree(config, str(meta)) == str(meta), "read as its own tree"


def test_a_start_says_when_a_package_s_libraries_have_their_sources_somewhere_arbor_does_not_track(tmp_path, capsys):
    # The wheel's two directories with only the first listed: its libraries, and one stray source file.
    ws, lib = tmp_path / "vllm", tmp_path / "aiter"
    config, session = _ensured(
        tmp_path, ((ws, "serve.py"), (lib, "ops.py"), (lib, "jit/stub.cpp")), {"name": "aiter", "path": str(lib)}
    )
    for module in ("gemm", "rmsnorm"):
        _build(lib, f"jit/module_{module}.so", "built")
    kept.ensure(HOST, config, session)
    out = capsys.readouterr().out
    assert "builds: aiter holds 2 built libraries and 1 source files" in out and 'built_into: "aiter"' in out

    # Said once the sources' directory is listed and names where its libraries go: nothing more to say.
    meta = tmp_path / "aiter_meta"
    (meta / "csrc").mkdir(parents=True)
    (meta / "csrc" / "gemm.cu").write_text("base\n")
    config["editable_packages"].append({"name": "aiter_meta", "path": str(meta), "built_into": "aiter"})
    trees.ensure(HOST, config, session)
    assert builds.sources_elsewhere(HOST, config) == []


def test_a_package_built_in_its_own_tree_is_not_said_to_have_its_sources_elsewhere(tmp_path, capsys):
    config, _ws, tree, _session = _world(tmp_path)
    assert builds.sources_elsewhere(HOST, config) == [], "one library, one source file beside it"
    assert "sources are somewhere" not in capsys.readouterr().out


def test_under_a_host_and_without_editable_trees_nothing_is_noted(tmp_path):
    config, _ws, _tree, session = _world(tmp_path)
    (session / builds.FILE).unlink()
    assert builds.note(HOST, {**config, "editable_packages": []}, session) == {}
    assert builds.sweep(HOST, {**config, "editable_packages": []}, session, builds.TakenBack(["x"])) == {}
    assert not (session / builds.FILE).exists()


def test_a_package_named_by_a_directory_inside_a_larger_repository_is_said(tmp_path, capsys):
    """A checkout installed with `pip install -e`, its Python package named as the editable path: commits and
    reverts take the whole repository, and the rest covers the directory alone. A start says so and refuses
    nothing."""
    ws = tmp_path / "workspace"
    repo = tmp_path / "aiter"
    for d in (ws, repo / "aiter" / "jit", repo / "csrc"):
        d.mkdir(parents=True)
    (ws / "serve.py").write_text("x = 1\n")
    (repo / "aiter" / "__init__.py").write_text("")
    (repo / "csrc" / "gemm.cu").write_text("base\n")
    for tree in (ws, repo):
        _git(tree, "init", "-q")
        _git(tree, "add", "-A")
        _git(tree, "commit", "-qm", "base")
    session = tmp_path / "sessions" / "s"
    session.mkdir(parents=True)
    package = {"name": "aiter", "path": str(repo / "aiter")}
    config = {
        "docker_container": HOST,
        "workspace_root": str(ws),
        "session_root": str(session),
        "editable_packages": [{"name": "vllm", "path": str(ws)}, package],
    }

    said = builds.inside_repository(HOST, config)

    assert len(said) == 1 and f"aiter ({repo / 'aiter'}) is a directory inside the git repository" in said[0]
    assert str(repo) in said[0] and "Name the repository's root as the package's path, with `sources`" in said[0]
    trees.ensure(HOST, config, session)
    kept.ensure(HOST, config, session)
    assert "builds: aiter (" in capsys.readouterr().out, "a start's log says it"
    # With its sources named, the note keeps to the path; at the repository's root, nothing is said.
    package["sources"] = ["csrc/*"]
    assert "never-built check" not in builds.inside_repository(HOST, config)[0]
    package["path"] = str(repo)
    assert builds.inside_repository(HOST, config) == []
    # A directory that is no repository yet (an installed wheel before its first start) says nothing here.
    plain = tmp_path / "plain"
    plain.mkdir()
    package["path"] = str(plain)
    assert builds.inside_repository(HOST, config) == []


def test_arbor_check_lists_what_a_start_would_say_of_the_packages(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from arbor.cli import check

    config = {"docker_container": HOST, "workspace_root": "/w", "editable_packages": [{"name": "a", "path": "/a"}]}
    monkeypatch.setattr(builds, "notes", lambda container, cfg: ["a (/a) is a directory inside ..."])
    assert check._package_notes(SimpleNamespace(config=config)) == [
        "editable packages: a (/a) is a directory inside ..."
    ]
    # No package beside the workspace, and a container that cannot be asked: nothing, and never an error.
    assert check._package_notes(SimpleNamespace(config={**config, "editable_packages": []})) == []
    assert check._package_notes(SimpleNamespace(config={**config, "docker_container": "no-such-container-x"})) == []
