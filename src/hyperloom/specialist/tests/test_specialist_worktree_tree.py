# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Specialist worktrees of a session snapshot: compile a custom script or check a Loom package's documents."""

import json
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


PRESETS = {"chat": {"rows": 4, "draft_depth": 3}, "chat-r9700": {"rows": 64, "draft_depth": 0}}
DEPLOYMENT = {"name": "demo", "model": {"path": "model.json"}, "definition": {"pending_requests": 64}}


@pytest.fixture
async def loom_session(tmp_path, monkeypatch):
    package = tmp_path / "model"
    (package / "program").mkdir(parents=True)
    (package / "program/llm.loom").write_text("stock\n")
    card = {
        "model": {"id": "demo"},
        "programs": {"source": {"libraries": ["program/llm.loom"]}},
        "presets": {key: {"execution": value} for key, value in PRESETS.items()},
    }
    (package / "model.json").write_text(json.dumps(card))
    (package / "deployment.json").write_text(json.dumps(DEPLOYMENT))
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
    return server, tree, recipe, blobs


async def test_loom_check_finds_broken_inputs_before_a_test(tmp_path, loom_session):
    server, *_ = loom_session
    root = tmp_path / "s1"
    (root / "program/llm.loom").unlink()
    with pytest.raises(ToolError, match="missing package-relative file.*llm.loom"):
        await server.call("worktree_check", component="loom")
    await server.call("worktree_sync")
    (root / "deployment.json").write_text('{"name":"demo","model":{"path":"/original/model.json"}}')
    with pytest.raises(ToolError, match="model.path"):
        await server.call("worktree_check", component="loom")
    (root / "model.json").write_text("{")
    with pytest.raises(ToolError, match="cannot read Loom document.*model.json"):
        await server.call("worktree_check", component="loom")


async def test_loom_check_reads_no_linked_documents_and_needs_no_generator(tmp_path, loom_session):
    server, tree, *_ = loom_session
    root = tmp_path / "s1"
    config = root / "llm_config.json"
    config.write_text("not generator metadata")
    assert (await server.call("worktree_check", component="loom"))["loom"]["generator_choices"] == {}
    card = root / "model.json"
    card.unlink()
    card.symlink_to(tree.path / "model.json")
    with pytest.raises(ToolError, match="cannot read Loom document.*model.json"):
        await server.call("worktree_check", component="loom")


async def test_loom_check_reports_declared_presets_and_prior_choices_not_a_guessed_launch(tmp_path, loom_session):
    server, *_ = loom_session
    root = tmp_path / "s1"
    stock = await server.call("worktree_check", component="loom")
    assert stock["loom"]["presets"] == PRESETS and stock["loom"]["generator_choices"] == {}
    assert stock["loom"]["deployment_definition"] == DEPLOYMENT["definition"]
    assert "compiled" not in stock and "imported" not in stock
    presets = {"chat": {"rows": 8, "draft_depth": 5}, "chat-r9700": {"rows": 64, "draft_depth": 0}}
    card = json.loads((root / "model.json").read_text())
    card["presets"] = {key: {"execution": value} for key, value in presets.items()}
    (root / "model.json").write_text(json.dumps(card))
    deployment = {**DEPLOYMENT, "definition": {"pending_requests": 128}}
    (root / "deployment.json").write_text(json.dumps(deployment))
    choices = {"draft.gate.occ_min": 8, "draft.gate.warm_skip": False, "decode.gdn.state_dtype": "bf16"}
    records = {key: {"value": value, "evidence": "untrusted text"} for key, value in choices.items()}
    records["vision.patch_gemm"] = {"value": True}
    config = {"drafter": {"occ_min": 0}, "resolved": {"choices": records}}
    (root / "llm_config.json").write_text(json.dumps(config))
    checked = await server.call("worktree_check", component="loom")
    assert checked["loom"]["presets"] == presets
    assert checked["loom"]["deployment_definition"] == deployment["definition"]
    assert checked["loom"]["generator_choices"] == choices
    assert "untrusted text" not in str(checked)
    await server.call("worktree_sync")
    assert await server.call("worktree_check", component="loom") == stock


@pytest.mark.parametrize(
    ("name", "edit", "refusal"),
    [
        ("model.json", lambda c: c["model"].update(id="other"), "model.json model.id differs from the snapshot"),
        ("model.json", lambda c: c["presets"].update(extra={}), "model.json presets.extra differs"),
        ("model.json", lambda c: c["presets"]["chat-r9700"]["execution"].update(draft_depth=2), "does not draft here"),
        ("deployment.json", None, "removes deployment.json"),
    ],
    ids=["model_id", "added_preset", "drafting_turned_on", "removed_deployment"],
)
async def test_loom_check_refuses_what_the_compile_refuses(tmp_path, loom_session, name, edit, refusal):
    server, *_ = loom_session
    document = tmp_path / "s1" / name
    if edit is None:
        document.unlink()
    else:
        fields = json.loads(document.read_text())
        edit(fields)
        document.write_text(json.dumps(fields))
    with pytest.raises(ToolError, match=refusal):
        await server.call("worktree_check", component="loom")


async def test_a_loom_worktree_patch_replays_on_the_package_without_a_git_checkout(tmp_path, loom_session):
    server, tree, recipe, blobs = loom_session
    kernel = tmp_path / "s1/program/llm.loom"
    kernel.write_text("candidate\n")
    taken = await server.call("worktree_patch", component="loom")
    kernel.write_text("unsubmitted\n")

    delta = RecipeDelta.from_document(taken["delta"])
    compiler = EnvironmentCompiler(blobs, recipe.base_image_digest)
    compiled = compiler.compile(recipe, delta)
    assert compiled.recipe.components[0].upstream_ref == tree.ref
    replay = compiler.compile(Recipe.from_document(compiled.recipe.to_document()), RecipeDelta())
    assert replay.roots == compiled.roots
    (entry,) = replay.roots[0].entries
    assert entry.path == "program/llm.loom" and blobs.get(entry.blob) == b"candidate\n"
    assert (tree.origin / entry.path).read_text() == (tree.path / entry.path).read_text() == "stock\n"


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
