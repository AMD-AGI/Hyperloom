# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The editable trees outside the workspace, committed and reverted with each iteration."""

from __future__ import annotations

import json
import subprocess

import pytest

from arbor.execute import packages, trees
from arbor.execute.workspace import HOST

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]


def _world(tmp_path):
    ws = tmp_path / "vllm"
    ws.mkdir()
    subprocess.run([*GIT, "-C", str(ws), "init", "-q"], check=True)
    (ws / "serve.py").write_text("x = 1\n")
    subprocess.run([*GIT, "-C", str(ws), "add", "-A"], check=True)
    subprocess.run([*GIT, "-C", str(ws), "commit", "-qm", "base"], check=True)
    aiter = tmp_path / "aiter"
    (aiter / "configs" / "model_configs").mkdir(parents=True)
    (aiter / "jit" / "flydsl_cache").mkdir(parents=True)
    (aiter / "__init__.py").write_text("")
    (aiter / "configs" / "model_configs" / "glm.csv").write_text("cu_num,token\n")
    (aiter / "jit" / "module_moe.so").write_bytes(b"\x7fELF")
    (aiter / "jit" / "flydsl_cache" / "k.bin").write_bytes(b"0")
    session = tmp_path / "sessions" / "s"
    session.mkdir(parents=True)
    config = {"docker_container": HOST, "workspace_root": str(ws), "session_root": str(session),
              "editable_packages": [{"name": "vllm", "path": str(ws)}, {"name": "aiter", "path": str(aiter)}]}
    return config, ws, aiter, session


def _git(tree, *args):
    return subprocess.run([*GIT, "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()


def test_a_package_becomes_a_tracked_tree_without_its_jit_outputs(tmp_path):
    config, ws, aiter, session = _world(tmp_path)
    assert trees.paths(config) == [str(aiter)]                         # the workspace is not one of them
    base = trees.ensure(HOST, config, session)
    assert list(base) == [str(aiter)]
    tracked = _git(aiter, "ls-files").splitlines()
    assert "configs/model_configs/glm.csv" in tracked
    assert not [f for f in tracked if f.endswith(".so") or "flydsl_cache" in f]
    assert trees.changed(HOST, config) == []
    assert json.loads((session / trees.FILE).read_text())["trees"] == base
    (aiter / "configs" / "model_configs" / "glm.csv").write_text("cu_num,token\n1,2\n")
    assert trees.ensure(HOST, config, session) == base                 # a resume keeps the baseline


def test_a_change_confined_to_a_tree_is_committed_shown_and_reverted(tmp_path):
    from arbor.policy import claude_loop
    config, ws, aiter, session = _world(tmp_path)
    trees.ensure(HOST, config, session)
    table = aiter / "configs" / "model_configs" / "mm3_tuned_fmoe.csv"
    table.write_text("cu_num,token,_tag\n256,1,decode\n")              # untracked, as the agent left it
    assert trees.changed(HOST, config) == [str(aiter)]
    iter_dir = session / "iter_9"
    iter_dir.mkdir()
    subprocess.run([*GIT, "-C", str(ws), "commit", "-q", "--allow-empty", "-m", "iter-9: tuned table"], check=True)
    done = trees.commit(HOST, [str(aiter)], "iter-9: tuned table", iter_dir)
    assert trees.committed(iter_dir) == done
    shown = trees.diff(HOST, iter_dir)
    assert "b/aiter/configs/model_configs/mm3_tuned_fmoe.csv" in shown and "256,1,decode" in shown
    claude_loop._safe_revert(HOST, str(ws), config)                    # the iteration's REVERT
    assert not table.exists()
    assert _git(aiter, "log", "-1", "--format=%s") == 'Revert "iter-9: tuned table"'
    assert _git(ws, "log", "-1", "--format=%s") == 'Revert "iter-9: tuned table"'


def test_a_revert_of_another_iteration_leaves_a_tree_alone(tmp_path):
    config, ws, aiter, session = _world(tmp_path)
    trees.ensure(HOST, config, session)
    (aiter / "configs" / "model_configs" / "a.csv").write_text("x\n")
    trees.commit(HOST, [str(aiter)], "iter-4: a table")
    assert trees.revert(HOST, [str(aiter)], "iter-5: something else") == []
    assert (aiter / "configs" / "model_configs" / "a.csv").exists()


def test_a_keep_captures_every_file_a_tree_changed_not_only_python(tmp_path):
    config, ws, aiter, session = _world(tmp_path)
    trees.ensure(HOST, config, session)
    (aiter / "configs" / "model_configs" / "mm3_tuned_fmoe.csv").write_text("cu_num\n256\n")
    trees.commit(HOST, [str(aiter)], "iter-8: tuned table")
    sums = {}
    for p in aiter.rglob("*.py"):
        import hashlib
        sums["./" + p.relative_to(aiter).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()

    def image(path):     # the image holds the .py files as they are
        return dict(sums) if path == str(aiter) else {}

    manifest = packages.capture(HOST, {**config, "editable_packages": config["editable_packages"][1:]}, session,
                                pristine=image)
    assert list(manifest["aiter"]["files"]) == ["./configs/model_configs/mm3_tuned_fmoe.csv"]
    assert (session / packages.FILES / "aiter" / "configs" / "model_configs" / "mm3_tuned_fmoe.csv").exists()


def test_under_a_host_no_tree_is_tracked(tmp_path):
    config, ws, aiter, session = _world(tmp_path)
    assert trees.paths({**config, "mode": "component"}) == []


# ── a submodule's own content ────────────────────────────────────────────────

SUB = "3rdparty/ck"


def _plain(moves):
    """The moves without the files that differ, which the log names."""
    return [{k: v for k, v in m.items() if k != "files"} for m in moves]


def _with_submodule(tmp_path):
    """A package inside a clone whose submodule the image shipped with a file changed inside it."""
    lib = tmp_path / "ck_origin"
    lib.mkdir()
    _git(lib, "init", "-q")
    (lib / "fmha.hpp").write_text("upstream\n")
    _git(lib, "add", "-A")
    _git(lib, "commit", "-qm", "ck")
    repo = tmp_path / "aiter_repo"
    (repo / "aiter").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "aiter" / "__init__.py").write_text("")
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), SUB)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "aiter with ck")
    (repo / SUB / "fmha.hpp").write_text("as the image ships it\n")
    ws = tmp_path / "vllm"
    ws.mkdir()
    _git(ws, "init", "-q")
    _git(ws, "commit", "-q", "--allow-empty", "-m", "base")
    session = tmp_path / "sessions" / "s"
    session.mkdir(parents=True)
    tree = repo / "aiter"
    config = {"docker_container": HOST, "workspace_root": str(ws), "session_root": str(session),
              "editable_packages": [{"name": "vllm", "path": str(ws)}, {"name": "aiter", "path": str(tree)}]}
    return config, repo, tree, session


def test_content_an_image_ships_in_a_submodule_is_not_the_tree_s_change_and_fails_no_commit(tmp_path, capsys):
    """It made the tree read as changed at every look, and a commit with nothing staged failed three times running."""
    config, repo, tree, session = _with_submodule(tmp_path)
    assert " M " in _git(repo, "status", "--porcelain") or _git(repo, "status", "--porcelain").startswith("M")
    trees.ensure(HOST, config, session)
    said = capsys.readouterr().out
    assert f"the submodule {SUB} holds content its commit does not" in said and "tracks no submodule's content" in said
    assert list(json.loads((session / trees.FILE).read_text())[trees.SUBMODULES][str(tree)]) == [SUB]
    assert trees.changed(HOST, config) == []
    # A tree handed to a commit with nothing a commit can hold is passed over, and said.
    assert trees.commit(HOST, [str(tree)], "iter-1: nothing", session) == {}
    assert "has nothing a commit can hold" in capsys.readouterr().out
    # A change of the tree's own is committed as before, the submodule's content left where it is.
    (tree / "tuned.csv").write_text("1,2\n")
    assert trees.changed(HOST, config) == [str(tree)]
    done = trees.commit(HOST, [str(tree)], "iter-2: a table", session)
    assert list(done) == [str(tree)] and trees.changed(HOST, config) == []
    assert (repo / SUB / "fmha.hpp").read_text() == "as the image ships it\n"


def test_an_edit_in_a_submodule_shipped_dirty_is_reported_at_every_look_until_it_is_settled(tmp_path):
    """Content in the tree and in no commit would be served under every later iteration: it must not go quiet."""
    config, repo, tree, session = _with_submodule(tmp_path)              # shipped with changed content
    trees.ensure(HOST, config, session)
    assert trees.submodule_moves(HOST, config, session) == []           # what the image shipped is not a move
    assert trees.submodule_refusal([]) is None
    (repo / SUB / "fmha.o").write_bytes(b"\x7fELF")                     # a build's output is not an edit
    assert trees.submodule_moves(HOST, config, session) == []
    (repo / SUB / "fmha.hpp").write_text("an agent's kernel edit\n")
    edited = [{"tree": str(tree), "submodule": SUB, "change": "edited"}]
    found = trees.submodule_moves(HOST, config, session)
    assert _plain(found) == edited                                       # not silent as "already dirty"
    assert found[0]["files"] == ["fmha.hpp"] and "among its files: fmha.hpp" in trees.submodule_said(found[0])
    assert _plain(trees.submodule_moves(HOST, config, session)) == edited   # and again at the next look
    why = trees.submodule_refusal(edited)
    assert f"{SUB} of {tree}" in why and "no commit can hold" in why and "editable package of its own" in why
    assert why == trees.submodule_refusal(trees.submodule_moves(HOST, config, session)), "the same words each look"
    assert "stays under every later iteration" in trees.submodule_said(edited[0])
    assert trees.changed(HOST, config) == []                            # never the tree's change
    # Put back as it was shipped: nothing to report, with no settling.
    (repo / SUB / "fmha.hpp").write_text("as the image ships it\n")
    assert trees.submodule_moves(HOST, config, session) == []
    # Edited again, and accepted by a person: the record takes what is there.
    (repo / SUB / "new_kernel.hpp").write_text("a source added counts\n")
    again = trees.submodule_moves(HOST, config, session)
    assert _plain(again) == edited and again[0]["files"] == ["fmha.hpp", "new_kernel.hpp"]
    assert list(trees.submodule_settle(HOST, config, session)[str(tree)]) == [SUB]
    assert trees.submodule_moves(HOST, config, session) == []


def test_a_submodule_that_is_its_commit_s_again_settles_by_itself_and_a_new_one_is_reported(tmp_path):
    config, repo, tree, session = _with_submodule(tmp_path)
    trees.ensure(HOST, config, session)
    _git(repo / SUB, "checkout", "--", ".")
    assert [m["change"] for m in trees.submodule_moves(HOST, config, session)] == ["clean"]
    assert trees.submodule_refusal([{"tree": str(tree), "submodule": SUB, "change": "clean"}]) is None
    assert trees.submodule_moves(HOST, config, session) == []           # settled by itself
    assert json.loads((session / trees.FILE).read_text())[trees.SUBMODULES] == {}, "looked at, and none differs"
    (repo / SUB / "fmha.hpp").write_text("an edit where nothing was shipped\n")
    new = [{"tree": str(tree), "submodule": SUB, "change": "new"}]
    assert _plain(trees.submodule_moves(HOST, config, session)) == new
    assert _plain(trees.submodule_moves(HOST, config, session)) == new
    assert trees.submodule_refusal(new)


def test_the_iteration_stops_before_its_commit_on_content_no_commit_can_hold():
    """The loop's own lines: the look, then the stop booked before anything is persisted or committed."""
    import inspect
    from arbor.policy import claude_loop
    src = inspect.getsource(claude_loop._iter_commit)
    look, commit_at = src.index("_trees.submodule_stop(moved)"), src.index('sha = commit(container, workspace, f"iter-')
    assert src.index("_trees.changed(container, config)") < look < src.index("_persist_findings(campaign, agent_output")
    assert look < commit_at and "oc.CHANGE_UNCARRIED" in src[src.index("_trees.submodule_moves("):look]
    assert "raise RuntimeError" not in src[src.index("_trees.submodule_moves("):look]


def test_a_submodule_told_to_ignore_its_content_is_still_looked_at(tmp_path):
    """The repair a campaign made by hand: `submodule.<name>.ignore dirty`. The look reads past it."""
    config, repo, tree, session = _with_submodule(tmp_path)
    _git(repo, "config", f"submodule.{SUB}.ignore", "dirty")
    trees.ensure(HOST, config, session)
    (repo / SUB / "fmha.hpp").write_text("an edit under the ignore\n")
    assert [m["change"] for m in trees.submodule_moves(HOST, config, session)] == ["edited"]


def test_a_submodule_whose_commit_moved_is_the_tree_s_change(tmp_path):
    config, repo, tree, session = _with_submodule(tmp_path)
    trees.ensure(HOST, config, session)
    _git(repo / SUB, "commit", "-qam", "a commit inside the submodule")
    assert trees.changed(HOST, config) == [str(tree)]
    assert list(trees.commit(HOST, [str(tree)], "iter-3: ck moved", session)) == [str(tree)]


def test_a_look_that_cannot_be_made_says_nothing(tmp_path):
    config, repo, tree, session = _with_submodule(tmp_path)
    assert trees.submodule_moves(HOST, config, session) == []           # no record yet: not ensured
    assert trees.submodules(HOST, str(tmp_path / "nowhere")) == {}



# ── the record across starts, and a look that cannot be made ─────────────────────────────────────────────────────────

def _edited(tree):
    return [{"tree": str(tree), "submodule": SUB, "change": "edited"}]


def test_a_restart_does_not_take_the_content_that_stopped_the_run_for_the_image_s(tmp_path):
    """A start looked at the submodules afresh every time. An edit that had ended a run was then recorded as what the
    image shipped, and the run went on with it under every reading."""
    config, repo, tree, session = _with_submodule(tmp_path)
    trees.ensure(HOST, config, session)
    (repo / SUB / "fmha.hpp").write_text("an agent's kernel edit\n")
    assert _plain(trees.submodule_moves(HOST, config, session)) == _edited(tree)
    trees.ensure(HOST, config, session)                                  # the same container, started again
    assert _plain(trees.submodule_moves(HOST, config, session)) == _edited(tree), "still the record it stopped with"

    # Another container (the tree on storage both mount), with the run stopped on that content: the record is held.
    record = json.loads((session / trees.FILE).read_text())
    (session / trees.FILE).write_text(json.dumps({**record, "container": "an-earlier-container"}))
    trees.ensure(HOST, config, session, hold_submodules=True)
    assert _plain(trees.submodule_look(HOST, config, session)) == _edited(tree)
    # Put back as shipped, the same start finds nothing, in the new container too.
    (repo / SUB / "fmha.hpp").write_text("as the image ships it\n")
    assert trees.submodule_look(HOST, config, session) == []

    # Another container with no such stop: what it holds is its image's, looked at afresh.
    (repo / SUB / "fmha.hpp").write_text("another image's content\n")
    record = json.loads((session / trees.FILE).read_text())
    (session / trees.FILE).write_text(json.dumps({**record, "container": "an-earlier-container"}))
    trees.ensure(HOST, config, session)
    assert trees.submodule_moves(HOST, config, session) == []


def test_a_record_from_before_the_look_gets_a_fresh_one(tmp_path):
    config, repo, tree, session = _with_submodule(tmp_path)
    trees.ensure(HOST, config, session)
    record = json.loads((session / trees.FILE).read_text())
    record.pop(trees.SUBMODULES)                                         # a session started before submodules were read
    (session / trees.FILE).write_text(json.dumps(record))
    trees.ensure(HOST, config, session, hold_submodules=True)
    assert list(json.loads((session / trees.FILE).read_text())[trees.SUBMODULES][str(tree)]) == [SUB]
    assert trees.submodule_moves(HOST, config, session) == [], "what the image shipped is not a move"


def test_a_look_that_fails_is_not_a_submodule_gone_clean(tmp_path, monkeypatch):
    """Git not answering once read as "nothing differs": the record dropped the shipped content, and the next look
    reported it as new."""
    config, repo, tree, session = _with_submodule(tmp_path)
    trees.ensure(HOST, config, session)
    before = (session / trees.FILE).read_text()
    real = trees._git

    def unanswered(container, where, *args, **kw):
        if args[:1] == ("status",):
            raise RuntimeError("the container did not answer")
        return real(container, where, *args, **kw)

    monkeypatch.setattr(trees, "_git", unanswered)
    assert trees.submodule_moves(HOST, config, session) == []           # it says nothing
    assert (session / trees.FILE).read_text() == before                 # and the record stands
    with pytest.raises(RuntimeError, match="did not answer"):
        trees.submodule_look(HOST, config, session)                      # the start that must know is told
    monkeypatch.setattr(trees, "_git", real)
    assert trees.submodule_moves(HOST, config, session) == []           # the shipped content is still no move


def test_the_stop_s_words_name_the_files_and_the_way_on(tmp_path):
    config, repo, tree, session = _with_submodule(tmp_path)
    trees.ensure(HOST, config, session)
    assert trees.submodule_stop([]) is None
    (repo / SUB / "fmha.hpp").write_text("an agent's kernel edit\n")
    said = trees.submodule_stop(trees.submodule_moves(HOST, config, session))
    assert said.startswith(trees.submodule_refusal(_edited(tree)))
    assert "Among the files that differ: fmha.hpp" in said and "a `clear` message is refused" in said
    assert "no outer repository tracks as a submodule" in said, "the way to work in such a library, as it is today"


def test_a_session_with_no_record_of_its_trees_has_nothing_to_look_at_and_says_so_nowhere(tmp_path, caplog):
    # A campaign with no editable package writes no trees.json: its normal state at every pass, not a look that
    # failed. A record that does not read is one, and is recorded where the error came from.
    import logging

    with caplog.at_level(logging.DEBUG, logger=trees.__name__):
        assert trees.submodule_moves(HOST, {}, tmp_path) == []
        assert not caplog.records
        (tmp_path / trees.FILE).write_text("{not json")
        assert trees.submodule_moves(HOST, {}, tmp_path) == []
    [record] = caplog.records
    assert record.getMessage() == "submodule_moves: the look failed" and record.exc_info
