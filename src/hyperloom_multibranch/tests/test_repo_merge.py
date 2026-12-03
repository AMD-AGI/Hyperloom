# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import difflib
import hashlib
import os
import subprocess
from collections.abc import Collection
from pathlib import Path

import pytest

from hyperloom.contracts.recipe import (
    ComponentChange,
    ComponentPatches,
    ConfigDelta,
    KernelArtifact,
    KernelKind,
    LaunchConfig,
    PatchRef,
    Recipe,
    RecipeDelta,
    RecipeError,
    apply,
)
from hyperloom.measure.compile import (
    COMPONENT_LAYOUTS,
    LocalBlobStore,
    PackageBase,
    apply_patch_stack,
    kernel_rows_only,
)
from hyperloom_multibranch.contracts.repo import RepoMerge, UnitedTable
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.repo.merge import Stored, carry
from hyperloom_multibranch.repo.rebase import Files
from hyperloom_multibranch.toolbox.kernel_artifacts import mint_kernel_artifact, union_rows
from hyperloom_multibranch.toolbox.tests.kernel_rows import (
    ALPHA_NEW,
    BETA_HEAD,
    BETA_SHARED,
    ENV,
    GAMMA_NEW,
    SHARED,
    csv_text,
    install,
)

IMAGE = "rocm/vllm@sha256:" + "c" * 64
#: A commit made outside the repository's own code, which sets its identity itself, on a host with no git identity.
IDENTITY = {"NAME": "test", "EMAIL": "test@hyperloom.invalid"}
VLLM = "https://github.com/vllm-project/vllm"
PIN, MOVED, ELSEWHERE = "1" * 40, "2" * 40, "3" * 40
BASE = Recipe(
    IMAGE,
    LaunchConfig(server_args="--max-num-seqs 128 --enforce-eager", envs={"VLLM_USE_V1": "1"}),
    components=(ComponentPatches("vllm", VLLM, PIN),),
)


#: The bytes behind every kernel artifact these tests build, by sha256, as the session's blob store holds them.
TABLES: dict[str, bytes] = {}
HEADER = "cu_num,M,N,K,us"


def _kernel(name: str, *rows: str) -> KernelArtifact:
    """An artifact over a tuned table of ``rows``, or over bytes of its own when a test only needs two slot fillers."""

    data = "\n".join((HEADER, *rows)).encode() if rows else name.encode()
    sha256 = hashlib.sha256(data).hexdigest()
    TABLES[sha256] = data
    return KernelArtifact(KernelKind.GEMM, "moe", f"kernel/gemm/{name}.so", sha256)


def _table(artifact: KernelArtifact) -> bytes:
    return TABLES[artifact.sha256]


def _keep(data: bytes) -> str:
    sha256 = hashlib.sha256(data).hexdigest()
    TABLES[sha256] = data
    return sha256


def _aiter(data: bytes) -> KernelArtifact:
    """A table the toolbox put on the aiter variable of a session's tables."""

    _keep(data)
    return mint_kernel_artifact(KernelKind.GEMM, "a8w8", ENV, data)


def _aiter_rows(data: bytes) -> KernelArtifact:
    """Rows the toolbox put over the image's default table of that variable."""

    _keep(data)
    return mint_kernel_artifact(KernelKind.GEMM, "a8w8", ENV, data, rows_only=True)


def _changed(recipe: Recipe, config: ConfigDelta | None = None, **change: object) -> Recipe:
    components = (ComponentChange("vllm", **change),) if change else ()
    return apply(recipe, RecipeDelta(config or ConfigDelta(), components))


def _applies(_component: ComponentPatches, _paths: Collection[str]) -> Files:
    return {}


def _store(component: str, text: str) -> PatchRef:
    raise AssertionError(f"nothing of {component} is rebased: {text}")


def test_the_candidates_removals_from_the_resolved_launch_land_beside_the_heads_and_one_it_stopped_leaves():
    base = _changed(BASE, ConfigDelta(remove_args=("--resolved-a",)))
    candidate = _changed(base, ConfigDelta(launch_remove_args=("--resolved-b",)))
    ours = _changed(base, ConfigDelta(remove_args=("--enforce-eager", "--resolved-c")))

    merge = carry("i1", base, candidate, ours, Stored(_applies, _table, _store, _keep))

    merged = apply(ours, merge.delta)
    assert (merged.launch.server_args, merged.launch.remove_args) == (
        "--max-num-seqs 128",
        ("--resolved-b", "--resolved-c"),
    )
    assert (merge.config_conflicts, merge.clean) == ((), True)


def test_a_kernel_slot_both_sides_filled_does_not_merge_and_a_new_one_lands():
    candidate = apply(BASE, RecipeDelta(add_kernels=(_kernel("theirs"),)))

    assert apply(BASE, carry("i1", BASE, candidate, BASE, Stored(_applies, _table, _store, _keep)).delta).kernels == (
        _kernel("theirs"),
    )
    with pytest.raises(RecipeError, match="both sides replaced the gemm kernel for moe"):
        carry(
            "i1",
            BASE,
            candidate,
            apply(BASE, RecipeDelta(add_kernels=(_kernel("ours"),))),
            Stored(_applies, _table, _store, _keep),
        )


@pytest.fixture
def configs(tmp_path) -> Path:
    return install(tmp_path / "image")


def _filled(*artifacts: KernelArtifact) -> Recipe:
    return apply(BASE, RecipeDelta(add_kernels=artifacts))


def test_rows_only_rows_over_a_whole_table_make_one_whole_table(configs):
    """Rows put over the image's table read the same over the head's whole table: the union is a whole table."""

    head, theirs = _aiter(csv_text(SHARED)), _aiter_rows(csv_text(GAMMA_NEW))

    merge = carry("i1", BASE, _filled(theirs), _filled(head), Stored(_applies, _table, _store, _keep, configs))

    (united,) = merge.delta.add_kernels
    assert not kernel_rows_only(united)
    assert TABLES[united.sha256] == union_rows(csv_text(GAMMA_NEW), TABLES[head.sha256], ENV, configs=configs)


def _aiter_for(target: str, data: bytes) -> KernelArtifact:
    """A table the toolbox put on the same aiter variable as :func:`_aiter`, tuned for another layer's shapes."""

    _keep(data)
    return mint_kernel_artifact(KernelKind.GEMM, target, ENV, data)


def test_a_wider_table_for_another_target_on_one_variable_replaces_the_head_s(configs):
    head, wide = _aiter(csv_text(SHARED)), _aiter_for("qkv", csv_text(SHARED, ALPHA_NEW))

    merge = carry("i1", BASE, _filled(wide), _filled(head), Stored(_applies, _table, _store, _keep, configs))

    assert apply(_filled(head), merge.delta).kernels == (wide,)


def _named(shapes) -> set[str]:
    return {" ".join(f"{k}={shape[k]}" for k in "MNK") for shape in shapes}


def test_a_union_of_only_the_head_s_rows_carries_no_kernel(configs):
    """Every shape the candidate differs on the head also tuned: the head's table stays, and the kept shapes are named."""

    base = _aiter(csv_text(SHARED[:2]))
    head, theirs = _aiter(csv_text(SHARED, BETA_HEAD)), _aiter(csv_text(SHARED[:2], BETA_SHARED))

    merge = carry("i1", _filled(base), _filled(theirs), _filled(head), Stored(_applies, _table, _store, _keep, configs))

    assert merge.delta.add_kernels == ()
    assert apply(_filled(head), merge.delta).kernels == (head,)
    (united,) = merge.united_tables
    assert (united.theirs, united.ours, united.table) == (theirs, head, head)
    assert _named(united.kept_head_shapes) == {"M=64 N=34816 K=5120", "M=64 N=5120 K=17408"}


def _untimed(rows: tuple[str, ...]) -> tuple[str, ...]:
    """``rows`` with no time in their ``us`` cell."""
    return tuple(",".join(cell if index != 8 else "" for index, cell in enumerate(row.split(","))) for row in rows)


def test_a_candidate_s_retune_of_a_row_the_head_left_as_in_base_lands_where_a_row_has_no_time(configs):
    base = _aiter(csv_text(SHARED, BETA_HEAD))
    head, theirs = _aiter(csv_text(SHARED, BETA_HEAD, ALPHA_NEW)), _aiter(csv_text(SHARED, _untimed(BETA_SHARED)))

    merge = carry("i1", _filled(base), _filled(theirs), _filled(head), Stored(_applies, _table, _store, _keep, configs))

    (united,) = merge.delta.add_kernels
    assert TABLES[united.sha256] == union_rows(TABLES[theirs.sha256], csv_text(SHARED, ALPHA_NEW), ENV, configs=configs)
    assert merge.united_tables == (UnitedTable(theirs, head, united),)


def _git_patch(file: str, old: str, new: str) -> str:
    return (
        f"diff --git a/vllm/{file} b/vllm/{file}\n--- a/vllm/{file}\n+++ b/vllm/{file}\n@@ -1 +1 @@\n-{old}\n+{new}\n"
    )


async def _candidate(repo: GitExperimentRepo, branch: str, root: str, text: str) -> str:
    await repo.create_branch(branch, root)
    stored = await repo.store_patch("vllm", text)
    return await repo.commit(branch, root, _changed(await repo.read_recipe(root), add_patches=(stored,)), branch)


def _installed(tmp_path, **files: str) -> PackageBase:
    package = tmp_path / "site-packages" / "vllm"
    package.mkdir(parents=True)
    for name, text in files.items():
        (package / f"{name}.py").write_text(text)
    return PackageBase("vllm", package, None, None)


def _repository(tmp_path, installed: PackageBase) -> GitExperimentRepo:
    return GitExperimentRepo(tmp_path / "experiments.git", LocalBlobStore(tmp_path / "blobs"), lambda _: installed)


CONFIG = {name: str(value) for value, name in enumerate("abcdefgh", 1)}


def _config(**values: str) -> list[str]:
    return [f"{name} = {value}\n" for name, value in {**CONFIG, **values}.items()]


def _edit(**values: str) -> str:
    """A patch of the installed ``config.py`` setting each named line, with three lines of context as git writes."""

    body = difflib.unified_diff(_config(), _config(**values), "a/vllm/config.py", "b/vllm/config.py")
    return "diff --git a/vllm/config.py b/vllm/config.py\n" + "".join(body)


async def _merged_onto(tmp_path, head_patch: str, candidate_patch: str):
    """The candidate's merge onto an integration head that holds ``head_patch``, both branched from one root."""

    installed = _installed(tmp_path, config="".join(_config()))
    repo = _repository(tmp_path, installed)
    root = await repo.init_root(BASE)
    first = await _candidate(repo, "s1", root, head_patch)
    head = await repo.commit_integration(root, (await repo.merge(first, root)).delta, (first,))
    return repo, installed, head, await repo.merge(await _candidate(repo, "s2", root, candidate_patch), head)


async def test_a_change_the_head_already_holds_is_not_carried_twice(tmp_path):
    *_, merge = await _merged_onto(tmp_path, _edit(c="30", e="50"), _edit(e="50"))

    assert merge.clean and merge.rebased_patches == ()
    assert [change.add_patches for change in merge.delta.components] == [()]


def _on(lines: list[str], before: list[str] | None = None) -> str:
    """A patch of the installed ``config.py`` from ``before`` (the installed file) to ``lines``."""

    body = difflib.unified_diff(before or _config(), lines, "a/vllm/config.py", "b/vllm/config.py")
    return "diff --git a/vllm/config.py b/vllm/config.py\n" + "".join(body)


async def _replaced_onto(
    tmp_path, head_patches: list[str], candidate_patch: str, *, protect: bool = False, config: list[str] | None = None
):
    """The candidate's merge from the root onto a head that merged each of ``head_patches`` in turn, each branched off
    the head before it; ``protect`` passes the first of those merges as a foundation fix. ``config`` is the installed
    ``config.py``, ``_config()`` by default."""

    installed = _installed(tmp_path, config="".join(config or _config()))
    repo = _repository(tmp_path, installed)
    head = root = await repo.init_root(BASE)
    merged = []
    for number, text in enumerate(head_patches):
        merged.append(await _candidate(repo, f"h{number}", head, text))
        head = await repo.commit_integration(head, (await repo.merge(merged[-1], head)).delta, merged[-1:])
    candidate = await _candidate(repo, "s2", root, candidate_patch)
    merge = await repo.merge(candidate, head, frozenset(merged[:1]) if protect else frozenset())
    return repo, installed, head, merge


def _paths(repo: GitExperimentRepo, recipe: Recipe) -> list[str]:
    stack = recipe.component("vllm")
    return [] if stack is None else [patch.path for patch in stack.patches]


async def test_a_foundation_fix_on_the_head_is_never_replaced(tmp_path):
    *_, merge = await _replaced_onto(tmp_path, [_edit(c="30", d="40")], _edit(c="31", d="41"), protect=True)

    assert len(merge.patch_conflicts) == 1 and merge.replaced_patches == ()
    assert [change.remove_patches for change in merge.delta.components] == [()]


async def test_a_head_patch_beside_the_replaced_one_stays(tmp_path):
    beside = _on(_config(c="30", h="80"), _config(c="30"))
    repo, _, head, merge = await _replaced_onto(tmp_path, [_edit(c="30"), beside], _edit(c="31"))

    x, kept = _paths(repo, await repo.read_recipe(head))
    (replaced,) = merge.replaced_patches
    assert merge.clean and replaced.removed == (x,)
    assert _paths(repo, apply(await repo.read_recipe(head), merge.delta)) == [kept, replaced.by.path]


def _blob_names(tmp_path) -> set[str]:
    return {path.name for path in (tmp_path / "blobs").iterdir()}


async def _applied_on(tmp_path) -> tuple[GitExperimentRepo, ComponentPatches]:
    """A repository over an installed ``config.py`` and a stack whose one patch sets ``c``."""

    repo = _repository(tmp_path, _installed(tmp_path, config="".join(_config())))
    stored = await repo.store_patch("vllm", _edit(c="30"))
    return repo, ComponentPatches("vllm", VLLM, PIN, (stored,))


async def test_a_text_that_is_no_git_patch_is_an_apply_error(tmp_path):
    repo, stack = await _applied_on(tmp_path)
    before = _blob_names(tmp_path)

    error = await repo.apply_error(stack, "set c to 31 in config.py")

    assert error is not None and "not a git patch" in error
    assert _blob_names(tmp_path) == before


def _setting(**config: object) -> RecipeDelta:
    return RecipeDelta(ConfigDelta(**config))


async def _lineage(repo: GitExperimentRepo, branch: str, at: str, *deltas: RecipeDelta) -> list[str]:
    """Commits of ``deltas`` in turn on a new ``branch`` from ``at``, each on the one before."""

    await repo.create_branch(branch, at)
    commits, parent = [], at
    for number, delta in enumerate(deltas):
        parent = await repo.commit(branch, parent, apply(await repo.read_recipe(parent), delta), f"{branch}.{number}")
        commits.append(parent)
    return commits


@pytest.fixture
async def rooted(tmp_path) -> tuple[GitExperimentRepo, str]:
    repo = GitExperimentRepo(tmp_path / "experiments.git", LocalBlobStore(tmp_path / "blobs"))
    return repo, await repo.init_root(BASE)


async def test_a_criss_cross_history_does_not_merge(tmp_path, rooted):
    repo, root = rooted
    (left,) = await _lineage(repo, "s1", root, _setting(server_args="--max-num-seqs 256"))
    (right,) = await _lineage(repo, "s2", root, _setting(envs={"VLLM_ROCM_USE_AITER": "1"}))
    head = await repo.commit_integration(root, RecipeDelta(), (left, right))
    git = ["git", "--git-dir", str(tmp_path / "experiments.git")]
    tree = subprocess.run([*git, "rev-parse", f"{head}^{{tree}}"], capture_output=True, text=True, check=True)
    argv = [*git, "commit-tree", "-p", right, "-p", left, "-m", "crossed", tree.stdout.strip()]
    who = {f"GIT_{role}_{field}": value for role in ("AUTHOR", "COMMITTER") for field, value in IDENTITY.items()}
    crossed = subprocess.run(argv, capture_output=True, text=True, check=True, env={**os.environ, **who}).stdout.strip()

    with pytest.raises(RecipeError, match="merge bases") as raised:
        await repo.merge(crossed, head)
    assert left in str(raised.value) and right in str(raised.value)


SCHEDULER = "policy = 'fcfs'\n"
#: One patch over two files, only one of which the head also changed.
WIDE = _edit(a="11") + _git_patch("scheduler.py", "policy = 'fcfs'", "policy = 'lpm'")


async def _wide_onto(tmp_path) -> tuple[GitExperimentRepo, PackageBase, str, str, RepoMerge]:
    installed = _installed(tmp_path, config="".join(_config()), scheduler=SCHEDULER)
    repo = _repository(tmp_path, installed)
    root = await repo.init_root(BASE)
    first = await _candidate(repo, "s1", root, _edit(a="10", g="70"))
    head = await repo.commit_integration(root, (await repo.merge(first, root)).delta, (first,))
    candidate = await _candidate(repo, "s2", root, WIDE)
    return repo, installed, head, candidate, await repo.merge(candidate, head)


def _built(stack: ComponentPatches, installed: PackageBase, tmp_path) -> dict[str, str]:
    blobs = LocalBlobStore(tmp_path / "blobs")
    entries = apply_patch_stack(stack, COMPONENT_LAYOUTS["vllm"], installed, blobs).entries
    return {entry.path: blobs.get(entry.blob).decode() for entry in entries}


MODULE = {f"value_{number}": str(number) for number in range(1, 21)}


def _module(**values: str) -> list[str]:
    return [f"{name} = {value}\n" for name, value in {**MODULE, **values}.items()]


def _module_edit(file: str, **values: str) -> str:
    body = difflib.unified_diff(_module(), _module(**values), f"a/vllm/{file}", f"b/vllm/{file}")
    return f"diff --git a/vllm/{file} b/vllm/{file}\n" + "".join(body)


def _moved(to: str, **values: str) -> str:
    """``old.py`` renamed to ``to`` with each named line set, as ``git diff -M`` writes it."""

    body = difflib.unified_diff(_module(), _module(**values), "a/vllm/old.py", f"b/vllm/{to}")
    similarity = 90 if values else 100
    rename = f"similarity index {similarity}%\nrename from vllm/old.py\nrename to vllm/{to}\n"
    return f"diff --git a/vllm/old.py b/vllm/{to}\n{rename}" + "".join(body)


def _deleted_and_created(to: str, **values: str) -> str:
    """``old.py`` renamed to ``to`` with each named line set, as ``git diff --no-renames`` writes it."""

    gone = difflib.unified_diff(_module(), [], "a/vllm/old.py", "/dev/null")
    made = difflib.unified_diff([], _module(**values), "/dev/null", f"b/vllm/{to}")
    return (
        "diff --git a/vllm/old.py b/vllm/old.py\ndeleted file mode 100644\n"
        + "".join(gone)
        + f"diff --git a/vllm/{to} b/vllm/{to}\nnew file mode 100644\n"
        + "".join(made)
    )


async def _moved_onto(tmp_path, head_patch: str, candidate_patch: str):
    installed = _installed(tmp_path, old="".join(_module()), scheduler=SCHEDULER)
    repo = _repository(tmp_path, installed)
    root = await repo.init_root(BASE)
    first = await _candidate(repo, "s1", root, head_patch)
    head = await repo.commit_integration(root, (await repo.merge(first, root)).delta, (first,))
    merge = await repo.merge(await _candidate(repo, "s2", root, candidate_patch), head)
    return repo, installed, head, merge


def _files(stack: ComponentPatches, installed: PackageBase, tmp_path) -> dict[str, str | None]:
    blobs = LocalBlobStore(tmp_path / "blobs")
    entries = apply_patch_stack(stack, COMPONENT_LAYOUTS["vllm"], installed, blobs).entries
    return {entry.path: None if entry.blob is None else blobs.get(entry.blob).decode() for entry in entries}


@pytest.mark.parametrize("written", [_moved, _deleted_and_created])
async def test_a_head_edit_to_a_file_the_candidate_renamed_survives_in_the_renamed_file(tmp_path, written):
    """The candidate's context over line 13 holds the line the head changed, so its patch does not apply as written."""

    repo, installed, head, merge = await _moved_onto(
        tmp_path, _module_edit("old.py", value_13="1300"), written("new.py", value_15="1500")
    )

    assert merge.clean and merge.replaced_patches == ()
    stack = apply(await repo.read_recipe(head), merge.delta).component("vllm")
    files = _files(stack, installed, tmp_path)
    assert files["new.py"] == "".join(_module(value_13="1300", value_15="1500"))
    assert files.get("old.py") is None


async def test_a_rename_of_a_file_the_head_renamed_elsewhere_is_a_conflict_where_both_edited_it(tmp_path):
    *_, merge = await _moved_onto(tmp_path, _moved("other.py", value_15="1501"), _moved("new.py", value_15="1500"))

    (conflict,) = merge.patch_conflicts
    assert merge.replaced_patches == () and merge.rebased_patches == ()
    assert [(change.add_patches, change.remove_patches) for change in merge.delta.components] == [((), ())]


@pytest.mark.parametrize(
    "candidate",
    [_module_edit("old.py", value_13="1301"), _moved("new.py", value_13="1301")],
    ids=["in-place", "renamed"],
)
async def test_a_head_edit_the_candidate_rewrote_line_for_line_is_replaced(tmp_path, candidate):
    repo, installed, head, merge = await _moved_onto(tmp_path, _module_edit("old.py", value_13="1300"), candidate)

    (replaced,) = merge.replaced_patches
    assert merge.clean and replaced.removed == tuple(_paths(repo, await repo.read_recipe(head)))
    files = _files(apply(await repo.read_recipe(head), merge.delta).component("vllm"), installed, tmp_path)
    assert "".join(_module(value_13="1301")) in files.values()
