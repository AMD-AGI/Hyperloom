# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A framework run from the operator's own checkout, in the specialists' source base: laid out from the session's
snapshot at the repository's top, held only where the base laid it, and checked by compiling alone."""

from pathlib import Path

import pytest

from hyperloom.contracts.recipe import LaunchConfig, Recipe, RecipeDelta
from hyperloom.mcp.server import InvalidParamsError, ToolError
from hyperloom.measure.compile import COMPONENT_LAYOUTS, EnvironmentCompiler, LocalBlobStore
from hyperloom.measure.loom_package import take_loom_snapshot
from hyperloom.measure.tests._user_trees import CUSTOM, REMOTE, git, operator_checkout, snapshot
from hyperloom.measure.user_tree import USER_TREE_ENV, UserTree
from hyperloom.repo.git_repo import GitExperimentRepo
from hyperloom.session.prelude_reader import launched_root
from hyperloom.specialist.dev_sandbox import _sources
from hyperloom.specialist.tools import register_worktree_tools
from hyperloom.specialist.worktree import SourceBase
from hyperloom.specialist.tests.test_specialist_worktree_checkout import _Server

FILES = {"run.py": "x = 1\n", "vllm/patch.py": "y = 1\n", "model/_C.so": "built\n", ".gitignore": "*.so\n"}


@pytest.fixture
def user_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> UserTree:
    checkout = operator_checkout(tmp_path, FILES)
    (checkout / "model" / "_version.py").write_text("version = '1'\n")
    tree = snapshot(checkout, tmp_path / "user-tree")
    monkeypatch.setenv(USER_TREE_ENV, str(tree.directory))
    return tree


def _tracked(root: Path) -> list[str]:
    return sorted(git(root, "ls-files").split())


def test_the_tree_is_laid_from_the_snapshot_at_the_top_its_build_outputs_linked(
    tmp_path: Path, user_tree: UserTree
) -> None:
    base = SourceBase(tmp_path / "source")
    base.build([CUSTOM])
    worktree = base.worktree("s1", tmp_path / "s1")

    assert _tracked(base.path) == [".gitignore", "run.py", "vllm/patch.py"]
    assert (worktree.path / "run.py").stat().st_mode & 0o200, "the specialist edits a copy of the read-only snapshot"
    for linked in ("model/_C.so", "model/_version.py"):
        assert (worktree.path / linked).resolve() == (user_tree.path / linked).resolve()
    assert worktree.holds(CUSTOM)


def test_only_a_base_that_laid_the_tree_holds_it(tmp_path: Path, user_tree: UserTree) -> None:
    base = SourceBase(tmp_path / "source")
    base.build([])
    worktree = base.worktree("s1", tmp_path / "s1")

    assert not worktree.holds(CUSTOM)
    assert worktree.path not in _sources(worktree), "another session's dev sandbox never reads its worktree as a source"


def test_a_change_anywhere_in_the_tree_is_its_own_whatever_another_component_calls_the_directory(
    tmp_path: Path, user_tree: UserTree
) -> None:
    base = SourceBase(tmp_path / "source")
    base.build([CUSTOM])
    worktree = base.worktree("s1", tmp_path / "s1")
    (worktree.path / "run.py").write_text("x = 2\n")
    (worktree.path / "vllm" / "patch.py").write_text("y = 2\n")

    patch = worktree.diff(CUSTOM)

    assert "a/run.py" in patch and "a/vllm/patch.py" in patch and "_C.so" not in patch
    assert worktree.source_only(CUSTOM, patch) == (patch, ())


async def test_a_change_to_the_tree_is_compiled_not_imported_and_names_the_commit_the_snapshot_is_at(
    tmp_path: Path, user_tree: UserTree
) -> None:
    base, server = SourceBase(tmp_path / "source"), _Server()
    base.build([CUSTOM])
    repo = GitExperimentRepo(tmp_path / "repo", LocalBlobStore(tmp_path / "blobs"))
    await repo.create_branch("s1", await repo.init_root(Recipe("ghcr.io/x@sha256:" + "c" * 64, LaunchConfig())))
    register_worktree_tools(server, repo=repo, worktrees=lambda branch: base.worktree(branch, tmp_path / branch))
    await server.call("worktree_sync")
    (tmp_path / "s1" / "run.py").write_text("x = (\n")
    with pytest.raises(ToolError, match="run.py does not compile"):
        await server.call("worktree_check", component=CUSTOM)

    (tmp_path / "s1" / "run.py").write_text("x = 2\n")
    assert await server.call("worktree_check", component=CUSTOM) == {"component": CUSTOM, "compiled": 1}
    taken = await server.call("worktree_patch", component=CUSTOM)

    change = RecipeDelta.from_document(taken["delta"]).components[0]
    assert (change.upstream_repo, change.upstream_ref) == (REMOTE, user_tree.ref)


async def test_a_loom_worktree_patch_replays_on_the_package_without_a_git_checkout(tmp_path, monkeypatch):
    package = tmp_path / "model"
    (package / "program").mkdir(parents=True)
    (package / "program/llm.loom").write_text("stock\n")
    (package / "model.json").write_text('{"model":{"id":"demo"}}')
    tree = take_loom_snapshot(package, tmp_path / "snapshot", COMPONENT_LAYOUTS["loom"])
    monkeypatch.setenv(USER_TREE_ENV, str(tree.directory))
    image = "sha256:" + "a" * 64
    recipe = launched_root("loom", {USER_TREE_ENV: str(tree.directory)}, image)
    blobs = LocalBlobStore(tmp_path / "blobs")
    repo = GitExperimentRepo(tmp_path / "repo", blobs)
    await repo.create_branch("s1", await repo.init_root(recipe))
    base, server = SourceBase(tmp_path / "source"), _Server()
    base.build(["loom"])
    register_worktree_tools(server, repo=repo, worktrees=lambda branch: base.worktree(branch, tmp_path / branch))
    await server.call("worktree_sync")
    kernel = tmp_path / "s1/program/llm.loom"
    kernel.write_text("candidate\n")
    taken = await server.call("worktree_patch", component="loom")
    kernel.write_text("unsubmitted\n")

    delta = RecipeDelta.from_document(taken["delta"])
    compiler = EnvironmentCompiler(blobs, image)
    compiled = compiler.compile(recipe, delta)
    assert compiled.recipe.components[0].upstream_ref == tree.ref
    replay = compiler.compile(Recipe.from_document(compiled.recipe.to_document()), RecipeDelta())
    assert replay.roots == compiled.roots
    (entry,) = replay.roots[0].entries
    assert entry.path == "program/llm.loom" and blobs.get(entry.blob) == b"candidate\n"
    assert (package / entry.path).read_text() == (tree.path / entry.path).read_text() == "stock\n"


async def test_a_component_the_worktree_holds_no_source_of_is_refused_naming_the_ones_it_holds(
    tmp_path: Path, user_tree: UserTree
) -> None:
    base, server = SourceBase(tmp_path / "source"), _Server()
    base.build([CUSTOM])
    repo = GitExperimentRepo(tmp_path / "repo", LocalBlobStore(tmp_path / "blobs"))
    await repo.create_branch("s1", await repo.init_root(Recipe("ghcr.io/x@sha256:" + "c" * 64, LaunchConfig())))
    register_worktree_tools(server, repo=repo, worktrees=lambda branch: base.worktree(branch, tmp_path / branch))
    await server.call("worktree_sync")

    for tool in ("worktree_check", "worktree_patch"):
        with pytest.raises(
            InvalidParamsError, match=f"^your worktree holds no source of worldplay; it holds {CUSTOM}$"
        ):
            await server.call(tool, component="worldplay")
