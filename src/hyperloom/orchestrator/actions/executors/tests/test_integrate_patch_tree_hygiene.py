# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What an integrate attempt leaves in a framework tree, on real git.

A candidate is measured on the tree a ``git stash -u`` would leave plus its own files. A REVERT, a cancel, and a kill
at any point followed by the resume pass leave every file, the index and HEAD as the operator had them, the
candidate's ignored and untracked files gone. A KEEP is a commit of exactly the candidate's files with the operator's
uncommitted work back on top.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from hyperloom.inference_optimizer.breakdown.stop_reasons import PATCH_RECOVERY_INCOMPLETE_STOP_REASON
from hyperloom.orchestrator.actions.executors.integrate import _integrate_apply as integrate_apply
from hyperloom.orchestrator.actions.executors.integrate import _integrate_results as integrate_results
from hyperloom.orchestrator.actions.executors.integrate_patch import IntegratePatchExecutor
from hyperloom.orchestrator.actions.executors.patching import _patch_artifacts as patch_artifacts
from hyperloom.orchestrator.delivery import change, checkout
from hyperloom.orchestrator.delivery.change import ChangeWindow, Phase, open_windows, window_record
from hyperloom.orchestrator.loop._resume_recovery import ResumeRecoveryMixin
from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.task_registry import Task
from hyperloom.orchestrator.tests._git_trees import GIT_ENV as _ENV
from hyperloom.orchestrator.tests._git_trees import Kill as _Kill
from hyperloom.orchestrator.tests._git_trees import fill, tree_files as _files, tree_state as _state
from hyperloom.orchestrator.tests._git_trees import git as _git
from hyperloom.orchestrator.tests._helpers import integrate_extra

_ENGINE = "".join(f"line{n}\n" for n in range(1, 13))
_FILES = {
    "engine.py": _ENGINE,
    "pkg/keep.py": "KEEP = 1\n",
    "pkg/gone.py": "GONE = 1\n",
    "run.sh": "#!/bin/sh\n",
}

#: Edits a tracked file near its end, creates a file in a new directory and one an ignore rule names.
_CANDIDATE = """diff --git a/engine.py b/engine.py
--- a/engine.py
+++ b/engine.py
@@ -9,4 +9,4 @@
 line9
 line10
-line11
+CANDIDATE
 line12
diff --git a/fast/path.py b/fast/path.py
new file mode 100644
--- /dev/null
+++ b/fast/path.py
@@ -0,0 +1 @@
+FAST = 1
diff --git a/pkg/built.so b/pkg/built.so
new file mode 100644
--- /dev/null
+++ b/pkg/built.so
@@ -0,0 +1 @@
+built
"""
_ENGINE_KEPT = _ENGINE.replace("line11", "CANDIDATE")
#: The operator's uncommitted edit of the file the candidate also changes, far from the candidate's.
_ENGINE_MINE = "mine\n" + _ENGINE
_SPEC = "spec"


def _fill(root: Path, files: dict[str, str] = _FILES) -> Path:
    return fill(root, files)


def _committed(root: Path) -> Path:
    _fill(root, {**_FILES, ".gitignore": "*.so\n"})
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


def _dirty_checkout(root: Path) -> Path:
    """A checkout whose operator left a staged edit, an unstaged edit of the file the candidate changes, a deletion,
    untracked files (one in a directory of its own), an ignored file and a repository nested in the tree."""
    _committed(root)
    _fill(
        root,
        {
            "pkg/keep.py": "KEEP = 2\n",
            "engine.py": _ENGINE_MINE,
            "notes.md": "mine\n",
            "drafts/idea.py": "IDEA = 1\n",
            "pkg/mine.so": "mine\n",
            "vendored/lib.py": "LIB = 1\n",
        },
    )
    _git(root, "add", "pkg/keep.py")
    (root / "pkg" / "gone.py").unlink()
    _git(root / "vendored", "init", "-q", "-b", "main")
    return root


def _linked_worktree(root: Path) -> Path:
    """A worktree of a bare repository, with an untracked file of the operator's."""
    seed = root.with_name("seed")
    seed.mkdir()
    _committed(seed)
    bare = root.with_name("snapshot.git")
    _git(seed, "clone", "-q", "--bare", str(seed), str(bare))
    root.rmdir()
    _git(bare, "worktree", "add", "-q", "-B", "campaign", str(root), "main")
    return _fill(root, {"notes.md": "mine\n"})


def _enclosed(root: Path) -> Path:
    """A tree no repository tracks, inside one that holds other files and uncommitted work of its own."""
    outer = root.parent
    _fill(outer, {"outer.py": "OUTER = 1\n", ".gitignore": f"/{root.name}/\n"})
    _git(outer, "init", "-q", "-b", "main")
    _git(outer, "add", "-A")
    _git(outer, "commit", "-qm", "outer")
    _fill(outer, {"outer.py": "OUTER = 2\n", "scratch.txt": "outer work\n"})
    return _fill(root)


def _below_the_top(root: Path) -> Path:
    """A package directory of a checkout whose top holds other files and uncommitted work of the operator's, an edit
    of the file the candidate changes among it."""
    outer = root.parent
    _fill(outer, {"setup.py": "SETUP = 1\n", ".gitignore": "*.so\n"})
    _fill(root)
    _git(outer, "init", "-q", "-b", "main")
    _git(outer, "add", "-A")
    _git(outer, "commit", "-qm", "base")
    _fill(outer, {"setup.py": "SETUP = 2\n", "notes.md": "mine\n", f"{root.name}/engine.py": _ENGINE_MINE})
    return root


def _without_a_commit(root: Path) -> Path:
    _fill(root, {**_FILES, "notes.md": "mine\n"})
    _git(root, "init", "-q", "-b", "main")
    return root


_TREES = {
    "dirty_checkout": _dirty_checkout,
    "linked_worktree": _linked_worktree,
    "plain": _fill,
    "below_the_top": _below_the_top,
    "enclosed": _enclosed,
    "without_a_commit": _without_a_commit,
}
_CHECKOUTS = ("dirty_checkout", "linked_worktree")


@dataclass
class _Site:
    """One framework tree, the artifact root beside it, and the session integrating a candidate into it."""

    tree: Path
    session: Path
    artifact: Path
    kind: str
    state: SharedState = field(default_factory=SharedState)
    benched: list[dict[str, object]] = field(default_factory=list)

    def everything(self) -> dict[str, object]:
        """The tree with whatever encloses it, and the artifact root."""
        around = self.tree.parent if self.kind in ("enclosed", "below_the_top") else self.tree
        return {"tree": _state(around), "artifact": _files(self.artifact.parent)}


def _site(tmp_path: Path, kind: str, monkeypatch, patch: str = _CANDIDATE) -> _Site:
    tree = tmp_path / kind / "framework"
    tree.mkdir(parents=True)
    _TREES[kind](tree)
    session = tmp_path / "session"
    workspace = session / "runs" / "specialist" / _SPEC
    (workspace / "worktree" / "patches").mkdir(parents=True)
    (workspace / "worktree" / "patches" / "001.patch").write_text(patch, encoding="utf-8")
    (workspace / "specialist_done.json").write_text(
        json.dumps({"patches_written": ["patches/001.patch"], "proposal_set": []}), encoding="utf-8"
    )
    tuned = _fill(tmp_path / "authored", {"tuned.json": '{"tuned": true}\n'}) / "tuned.json"
    artifact = _fill(tmp_path / "jit", {"configs/tuned.json": '{"tuned": false}\n'}) / "configs" / "tuned.json"
    spec = patch_artifacts._ArtifactSpec(
        source=tuned, target=artifact, rel_target="configs/tuned.json", root=tmp_path / "jit", kind="config_json"
    )
    monkeypatch.setattr(integrate_results, "_resolve_artifact_specs", lambda **_kwargs: ([spec], []))
    monkeypatch.setattr(integrate_apply, "_candidate_mutation_roots", lambda **_kwargs: [str(tree)])
    state = SharedState()
    state.record_specialist_patch_verdict(_SPEC, "approve")
    return _Site(tree, session, artifact, kind, state)


async def _integrate(site: _Site, tput: float) -> dict[str, Any]:
    """Integrate the candidate, the bench answering ``tput`` against a base of 100 and recording the tree it ran on."""

    async def bench(_leg, **_kwargs):
        site.benched.append(site.everything())
        return {"output_throughput": tput, "error": ""}, {"accuracy_pass": None}

    params = {"specialist_task_id": _SPEC, "framework_source_root": str(site.tree), "base_tput": 100.0}
    task = Task(
        task_id="t-int",
        kind="integrate_patch",
        state="queued",
        params=params,
        idempotency_key="t-int",
        requires_lanes=(),
    )
    executor = IntegratePatchExecutor(session_dir=site.session)
    executor._bench_patch = bench
    return await executor(
        RunnerContext(task=task, lease=None, extra={**integrate_extra(params), "shared_state": site.state})
    )


class _Resume(ResumeRecoveryMixin):
    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir
        self.shared_state = SharedState.load_or_init(session_dir)


def _resume(site: _Site) -> dict[str, Any]:
    """The part of the resume pass that settles change windows, as a process that opened none of them runs it: the
    window the saved sentinel names, then every other window still owed."""
    resume = _Resume(site.session)
    report: dict[str, Any] = {"fixes": [], "warnings": [], "rollback": None}
    pending = resume.shared_state.pending_integrate
    if pending:
        report["rollback"] = resume._resume_rollback_pending_integrate(pending)
        assert report["rollback"]["failed"] == []
    assert resume._resume_undo_open_change_windows(report), report
    return report


def _stash_oracle(site: _Site, tmp_path: Path) -> dict[str, object]:
    """The files of a copy of the tree after ``git stash push -u`` and the candidate applied by git."""
    twin = tmp_path / "twin"
    shutil.copytree(site.tree, twin, symlinks=True)
    _git(twin, "stash", "push", "-q", "-u")
    subprocess.run(["git", "apply", "-"], cwd=twin, env=_ENV, input=_CANDIDATE, text=True, check=True)
    return _files(twin)


# what is measured, and what a verdict leaves


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(_TREES))
async def test_a_reverted_candidate_leaves_every_kind_of_tree_as_found(tmp_path: Path, monkeypatch, kind) -> None:
    site = _site(tmp_path, kind, monkeypatch)
    before = site.everything()

    result = await _integrate(site, 90.0)

    assert result["status"] == "reverted"
    assert result["patches_reverted"] == [str(site.session / "runs/specialist/spec/worktree/patches/001.patch")]
    assert result["artifacts_reverted"] == ["configs/tuned.json"]
    (benched,) = site.benched
    assert benched["tree"] != before["tree"] and benched["artifact"] != before["artifact"]
    assert site.everything() == before
    assert open_windows(site.session) == ()
    assert window_record(site.session, site.state.pending_integrate["recovery"]["window"]).phase is Phase.RESTORED


@pytest.mark.asyncio
async def test_a_candidate_is_measured_on_the_tree_a_stash_would_leave_plus_its_own_files(
    tmp_path: Path, monkeypatch
) -> None:
    site = _site(tmp_path, "dirty_checkout", monkeypatch)
    oracle = _stash_oracle(site, tmp_path)
    index = _git(site.tree, "ls-files", "-s")

    await _integrate(site, 90.0)

    (benched,) = site.benched
    measured = dict(benched["tree"])
    status, _head, measured_index, stashes = measured.pop("git")
    assert measured == oracle
    assert (measured_index, stashes) == (index, "")
    assert "pkg/built.so" in status and "fast/" in status


@pytest.mark.asyncio
async def test_a_candidate_for_a_directory_below_its_checkouts_top_is_written_there_and_committed(
    tmp_path: Path, monkeypatch
) -> None:
    site = _site(tmp_path, "below_the_top", monkeypatch)
    top = site.tree.parent

    result = await _integrate(site, 110.0)

    assert result["status"] == "kept"
    measured = site.benched[0]["tree"]
    assert measured["framework/fast/path.py"] and "notes.md" not in measured
    assert _git(top, "show", "--name-only", "--format=", "HEAD").split() == [
        "framework/engine.py",
        "framework/fast/path.py",
    ]
    assert _git(top, "status", "--porcelain=v1").splitlines() == [
        " M framework/engine.py",
        " M setup.py",
        "?? notes.md",
    ]
    assert (top / "setup.py").read_text(encoding="utf-8") == "SETUP = 2\n"
    assert (site.tree / "engine.py").read_text(encoding="utf-8") == "mine\n" + _ENGINE_KEPT


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["plain", "enclosed", "without_a_commit"])
async def test_a_tree_no_checkout_tracks_is_measured_with_what_it_holds_and_nothing_around_it_is_written(
    tmp_path: Path, monkeypatch, kind
) -> None:
    site = _site(tmp_path, kind, monkeypatch)
    before = site.everything()["tree"]

    await _integrate(site, 90.0)

    measured = site.benched[0]["tree"]
    prefix = "framework/" if kind == "enclosed" else ""
    written = {f"{prefix}{name}" for name in ("engine.py", "fast/", "fast/path.py", "pkg/built.so")}
    assert {name for name in {*before, *measured} if before.get(name) != measured.get(name)} - {"git"} == written
    if kind == "enclosed":
        assert measured["git"] == before["git"]


@pytest.mark.asyncio
async def test_a_kept_candidate_is_a_commit_of_its_own_files_under_the_operators_work(
    tmp_path: Path, monkeypatch
) -> None:
    site = _site(tmp_path, "dirty_checkout", monkeypatch)
    tree = site.tree
    before = _state(tree)
    head = _git(tree, "rev-parse", "HEAD").strip()

    result = await _integrate(site, 110.0)

    assert result["status"] == "kept"
    assert _git(tree, "rev-parse", "HEAD^").strip() == head
    assert _git(tree, "show", "--name-only", "--format=", "HEAD").split() == ["engine.py", "fast/path.py"]
    assert _git(tree, "show", "HEAD:engine.py") == _ENGINE_KEPT
    assert (tree / "engine.py").read_text(encoding="utf-8") == "mine\n" + _ENGINE_KEPT
    assert (tree / "pkg" / "built.so").read_text(encoding="utf-8") == "built\n"
    kept = _state(tree)
    for name in ("pkg/keep.py", "notes.md", "drafts/idea.py", "pkg/mine.so", "vendored/lib.py"):
        assert kept[name] == before[name]
    assert _git(tree, "status", "--porcelain=v1").splitlines() == [
        " M engine.py",
        " D pkg/gone.py",
        "M  pkg/keep.py",
        "?? drafts/",
        "?? notes.md",
        "?? vendored/",
    ]
    assert site.artifact.read_text(encoding="utf-8") == '{"tuned": true}\n'
    assert sorted(result["target_files"]) == ["engine.py", "fast/path.py", "pkg/built.so"]
    assert Path(result["source_realized_patch"]).read_text(encoding="utf-8").count("diff --git") == 2
    assert window_record(site.session, site.state.pending_integrate["recovery"]["window"]).phase is Phase.ACCEPTED
    assert _resume(site)["fixes"] == []
    assert _state(tree) == kept


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["linked_worktree", "plain"])
async def test_a_kept_candidate_stays_in_a_tree_of_every_kind(tmp_path: Path, monkeypatch, kind) -> None:
    site = _site(tmp_path, kind, monkeypatch)
    before = _files(site.tree)

    result = await _integrate(site, 110.0)

    assert result["status"] == "kept"
    kept = _files(site.tree)
    changed = {name for name in {*before, *kept} if before.get(name) != kept.get(name)}
    assert changed == {"engine.py", "fast/", "fast/path.py", "pkg/built.so"}
    assert bool(result.get("keep_commit") or result.get("source_realized_patch")) is (kind in _CHECKOUTS)
    assert open_windows(site.session) == ()


_UPSTREAM_DIFF = """diff --git a/framework/pkg/keep.py b/framework/pkg/keep.py
--- a/framework/pkg/keep.py
+++ b/framework/pkg/keep.py
@@ -1 +1 @@
-KEEP = 1
+KEEP = 3
diff --git a/framework/fast/path.py b/framework/fast/path.py
new file mode 100644
--- /dev/null
+++ b/framework/fast/path.py
@@ -0,0 +1 @@
+FAST = 1
"""


@pytest.mark.asyncio
async def test_a_candidate_on_a_package_root_lands_at_the_level_its_headers_need(tmp_path: Path, monkeypatch) -> None:
    """An upstream diff names ``a/<package>/...``; the root is the installed package directory itself."""
    site = _site(tmp_path, "plain", monkeypatch, _UPSTREAM_DIFF)
    before = site.everything()

    result = await _integrate(site, 90.0)

    assert result["status"] == "reverted"
    measured = site.benched[0]["tree"]
    assert measured["pkg/keep.py"] != before["tree"]["pkg/keep.py"] and "fast/path.py" in measured
    assert "framework/" not in measured
    assert site.everything() == before


@pytest.mark.asyncio
async def test_an_unresolved_merge_of_the_operators_is_set_aside_and_given_back_and_a_keep_has_one_parent(
    tmp_path: Path, monkeypatch
) -> None:
    site = _site(tmp_path, "linked_worktree", monkeypatch)
    tree = site.tree
    _git(tree, "checkout", "-q", "-b", "theirs")
    (tree / "run.sh").write_text("#!/bin/sh\necho theirs\n", encoding="utf-8")
    _git(tree, "commit", "-qam", "theirs")
    _git(tree, "checkout", "-q", "campaign")
    (tree / "run.sh").write_text("#!/bin/sh\necho ours\n", encoding="utf-8")
    _git(tree, "commit", "-qam", "ours")
    subprocess.run(["git", "merge", "theirs"], cwd=tree, env=_ENV, capture_output=True, check=False)
    assert "<<<<<<<" in (tree / "run.sh").read_text(encoding="utf-8")
    before = _state(tree)

    result = await _integrate(site, 110.0)

    assert result["status"] == "kept"
    assert site.benched[0]["tree"]["run.sh"] != before["run.sh"]
    assert len(_git(tree, "log", "-1", "--format=%P").split()) == 1
    kept = _state(tree)
    assert kept["run.sh"] == before["run.sh"]
    assert _git(tree, "ls-files", "-u") != ""
    assert _git(tree, "show", "--name-only", "--format=", "HEAD").split() == ["engine.py", "fast/path.py"]


@pytest.mark.asyncio
async def test_a_symbolic_link_of_the_operators_stays_where_it_is(tmp_path: Path, monkeypatch) -> None:
    site = _site(tmp_path, "linked_worktree", monkeypatch)
    (site.tree / "data").symlink_to(tmp_path)
    before = site.everything()

    await _integrate(site, 90.0)

    assert site.benched[0]["tree"]["data"] == ("link", str(tmp_path))
    assert "notes.md" not in site.benched[0]["tree"]
    assert site.everything() == before


@pytest.mark.asyncio
async def test_work_that_does_not_merge_with_a_keep_stops_the_session_and_the_resume_takes_the_keep_back(
    tmp_path: Path, monkeypatch
) -> None:
    site = _site(tmp_path, "dirty_checkout", monkeypatch)
    (site.tree / "engine.py").write_text(_ENGINE.replace("line11", "MINE"), encoding="utf-8")
    before = site.everything()

    result = await _integrate(site, 110.0)

    assert (result["status"], result["error_class"]) == ("failed", "integrate_restore_incomplete")
    assert site.state.stop_reason == PATCH_RECOVERY_INCOMPLETE_STOP_REASON
    (error,) = result["recovery_errors"]
    assert str(site.tree / "engine.py") in error and "is kept as" in error
    assert "<<<<<<<" not in (site.tree / "engine.py").read_text(encoding="utf-8")
    assert [record.phase for record in open_windows(site.session)] == [Phase.COMMITTING]

    report = _resume(site)

    assert report["rollback"]["reversed"] and report["rollback"]["artifacts_reverted"] == ["configs/tuned.json"]
    assert site.everything() == before


# a kill at each point, then the resume pass


def _dies(*_args, **_kwargs):
    raise _Kill


def _counted(kill_at: int):
    def wrap(real):
        calls = 0

        def seam(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == kill_at:
                raise _Kill
            return real(*args, **kwargs)

        return seam

    return wrap


def _after(real):
    def seam(*args, **kwargs):
        real(*args, **kwargs)
        raise _Kill

    return seam


def _once_the_candidate_is_recorded(real):
    def seam(directory, writes):
        real(directory, writes)
        if any(write.landing != change.SET_ASIDE for write in writes):
            raise _Kill

    return seam


def _placing_the_second_candidate_file(real):
    def seam(source, target, temp):
        if target.name == "path.py":
            raise _Kill
        return real(source, target, temp)

    return seam


def _once_the_shared_file_went_back(real):
    """Dies on the restore after the one of the file both the operator and the candidate changed."""
    went_back = False

    def seam(first, directory, temp):
        nonlocal went_back
        if went_back:
            raise _Kill
        restored = real(first, directory, temp)
        went_back = first.path.endswith("engine.py")
        return restored

    return seam


def _refreshing_the_checkout_index(real):
    def seam(found, files, env=None):
        if env is None:
            raise _Kill
        return real(found, files, env)

    return seam


def _always(seam):
    return lambda _real: seam


#: Where the process dies: ``(owner, attribute, seam over the real one, throughput the bench answers)``.
_KILLS = {
    "window opened, sentinel not saved": (integrate_apply, "_pending_sentinel", _always(_dies), 90.0),
    "sentinel saved": (integrate_apply, "checkout_of", _always(_dies), 90.0),
    "first batch recorded, nothing written": (change, "record_writes", _after, 90.0),
    "mid set-aside": (change, "place_file", _counted(2), 90.0),
    "set-aside done": (ChangeWindow, "land", _always(_dies), 90.0),
    "candidate recorded, nothing written": (change, "record_writes", _once_the_candidate_is_recorded, 90.0),
    "mid landing": (change, "place_file", _placing_the_second_candidate_file, 90.0),
    "landed, artifact not installed": (ChangeWindow, "install", _always(_dies), 90.0),
    "all landed, measuring": (IntegratePatchExecutor, "_stage_gate", _always(_dies), 90.0),
    "committing persisted": (change, "advance_head", _always(_dies), 110.0),
    "HEAD moved, index not refreshed": (checkout, "_stage", _refreshing_the_checkout_index, 110.0),
    "committed, not accepted": (ChangeWindow, "accept", _always(_dies), 110.0),
    "mid give-back": (change, "restore_file", _counted(2), 110.0),
    "mid undo": (change, "restore_file", _counted(3), 90.0),
    "mid undo, shared file back": (change, "restore_file", _once_the_shared_file_went_back, 90.0),
}
_CHECKOUT_ONLY = {"mid set-aside", "committing persisted", "HEAD moved, index not refreshed", "mid give-back"}


def _no_cleanup_after_death(monkeypatch) -> None:
    """A killed process runs no handler: the executor's own undo of a stopped attempt does not happen."""
    real = IntegratePatchExecutor._finish_attempt

    def finish(executor, attempt, result):
        if result.get("status") == "cancelled":
            raise _Kill
        return real(executor, attempt, result)

    monkeypatch.setattr(IntegratePatchExecutor, "_finish_attempt", finish)


@pytest.mark.asyncio
@pytest.mark.parametrize("point", list(_KILLS))
@pytest.mark.parametrize("kind", ["dirty_checkout", "below_the_top", "plain"])
async def test_a_kill_at_any_point_is_settled_by_the_resume_pass(tmp_path: Path, monkeypatch, kind, point) -> None:
    if kind == "plain" and point in _CHECKOUT_ONLY:
        pytest.skip("a tree without a checkout has no uncommitted work to set aside and no commit")
    owner, name, seam, tput = _KILLS[point]
    site = _site(tmp_path, kind, monkeypatch)
    before = site.everything()
    _no_cleanup_after_death(monkeypatch)
    monkeypatch.setattr(owner, name, seam(getattr(owner, name)))

    with pytest.raises(_Kill):
        await _integrate(site, tput)
    monkeypatch.undo()

    _resume(site)

    assert site.everything() == before
    assert open_windows(site.session) == ()


@pytest.mark.asyncio
async def test_a_kill_after_a_keep_was_accepted_leaves_the_keep_and_the_operators_work(
    tmp_path: Path, monkeypatch
) -> None:
    site = _site(tmp_path, "dirty_checkout", monkeypatch)
    head = _git(site.tree, "rev-parse", "HEAD").strip()
    _no_cleanup_after_death(monkeypatch)
    monkeypatch.setattr(ChangeWindow, "accept", _after(ChangeWindow.accept))

    with pytest.raises(_Kill):
        await _integrate(site, 110.0)
    monkeypatch.undo()

    report = _resume(site)

    assert report["rollback"] == {"reversed": [], "artifacts_reverted": [], "restored": [], "failed": []}
    assert _git(site.tree, "rev-parse", "HEAD^").strip() == head
    assert (site.tree / "engine.py").read_text(encoding="utf-8") == "mine\n" + _ENGINE_KEPT
    assert (site.tree / "notes.md").read_text(encoding="utf-8") == "mine\n"
