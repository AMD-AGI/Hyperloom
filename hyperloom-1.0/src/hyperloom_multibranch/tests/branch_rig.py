# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's source base over one installed ``vllm`` package, its experiment repository with ``recipe`` as the root,
and one branch opened at that root in the blackboard, for the tests of a branch's specialist."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from hyperloom.contracts.recipe import Recipe
from hyperloom.measure.compile import LocalBlobStore, PackageBase
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import LineageEvent
from hyperloom_multibranch.contracts.blackboard.vocab import INTEGRATION_BRANCH, LineageKind
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.specialist import worktree as worktree_module
from hyperloom_multibranch.specialist.worktree import SourceBase, Upstream

#: What the installed package's one file holds at the root.
ROOT_CONFIG = b"max_num_seqs = 128\n"
#: aiter's one tuned table at the root, when the base lays aiter out, and where that aiter was built from.
AITER_TABLE = b"M,N,K\n1,8,8\n"
AITER_UPSTREAM = Upstream("https://github.com/ROCm/aiter", "3" * 40)


@dataclass(frozen=True)
class BranchRig:
    base: SourceBase
    repo: GitExperimentRepo
    root: str
    blackboard: LocalBlackboard


async def branch_rig(tmp_path: Path, recipe: Recipe, branch: str, *, aiter: bool = False) -> BranchRig:
    """``branch`` opened at the root ``recipe`` commits, and the branch's runtime handle on the blackboard; with
    ``aiter``, the source base lays out an installed aiter beside vLLM, built from :data:`AITER_UPSTREAM`."""

    package = tmp_path / "site-packages" / "vllm"
    package.mkdir(parents=True)
    (package / "config.py").write_bytes(ROOT_CONFIG)
    installed = PackageBase("vllm", package, None, None)
    packages = {"vllm": installed}
    if aiter:
        tables = tmp_path / "site-packages" / "aiter" / "configs"
        tables.mkdir(parents=True)
        (tables.parent / "__init__.py").write_bytes(b"")
        (tables / "tuned_gemm.csv").write_bytes(AITER_TABLE)
        packages["aiter"] = PackageBase("aiter", tables.parent, "amd-aiter", None)
    base = SourceBase(tmp_path / "source")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(worktree_module, "locate_source", lambda layout: packages[layout.import_name])
        patch.setattr(worktree_module, "installed_upstream", lambda _package: AITER_UPSTREAM)
        base.build(list(packages))
    repo = GitExperimentRepo(
        tmp_path / "experiments.git", LocalBlobStore(tmp_path / "blobs"), lambda _layout: installed
    )
    root = await repo.init_root(recipe)
    await repo.create_branch(branch, root)
    scheduler = LocalBlackboard(tmp_path / "blackboard", Writer(Role.SCHEDULER, "scheduler"))
    await scheduler.record_lineage(
        LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id=root, recipe_digest=recipe.digest())
    )
    await scheduler.record_lineage(LineageEvent(LineageKind.OPEN, branch, from_commit=root))
    blackboard = LocalBlackboard(tmp_path / "blackboard", Writer(Role.SPECIALIST_RUNTIME, branch, branch))
    return BranchRig(base, repo, root, blackboard)
