# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What each running branch changed on its own: its change since the commit it last followed, listed for the judge."""

from __future__ import annotations

import asyncio
from pathlib import Path

from hyperloom.contracts.recipe import ComponentPatches, LaunchConfig, PatchRef, Recipe
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import BranchNode, CommitNode, LineageView
from hyperloom.contracts.blackboard.vocab import CommitOrigin, LineageKind
from hyperloom.session.clock import Clock
from hyperloom.scheduling.roster import BranchOrigin, BranchStop, Roster
from hyperloom.contracts.blackboard.vocab import StopCause
from hyperloom.session.settings import RosterCaps
from hyperloom.scheduling.similarity import OwnChange, OwnChanges, own_change
from hyperloom.scheduling.tests.peer_fakes import BASE_IMAGE_DIGEST

ROOT = Recipe(BASE_IMAGE_DIGEST)
UPSTREAM = "0123456789abcdef0123456789abcdef01234567"
INHERITED = {f"INHERITED_{index}": "1" for index in range(8)}


def _config(args: str = "", **envs: str) -> Recipe:
    return Recipe(BASE_IMAGE_DIGEST, LaunchConfig(server_args=args, envs=envs))


def _patched(*patches: PatchRef) -> Recipe:
    component = ComponentPatches("vllm", "https://github.com/vllm-project/vllm", UPSTREAM, patches)
    return Recipe(BASE_IMAGE_DIGEST, components=(component,))


class _Repo:
    """The experiment repository's read side: each commit's recipe."""

    def __init__(self) -> None:
        self.recipes = {"c-root": ROOT}

    async def read_recipe(self, commit: str) -> Recipe:
        return self.recipes[commit]


class _Session:
    """The roster, the repository's recipes, and the blackboard's lineage of the commits and branch heads."""

    def __init__(self, tmp_path: Path) -> None:
        caps = RosterCaps(max_branches=4, max_k_per_branch=2, max_parallel_tests=8)
        self.roster = Roster(caps, tmp_path / "MB-roster.json", Clock(now=lambda: 0.0))
        self.roster.add_integration("c-root", 1)
        self.repo = _Repo()
        self.commits = [CommitNode("c-root", "", INTEGRATION_BRANCH, CommitOrigin.ROOT)]
        self.heads = {INTEGRATION_BRANCH: "c-root"}

    def integration(self, commit: str, recipe: Recipe) -> None:
        """Move the integration head onto a merge ``commit`` holding ``recipe``."""

        self.repo.recipes[commit] = recipe
        self.commits.append(CommitNode(commit, self.heads[INTEGRATION_BRANCH], INTEGRATION_BRANCH, CommitOrigin.MERGE))
        self.heads[INTEGRATION_BRANCH] = commit

    def branch(self, start: str, head: Recipe | None = None) -> str:
        """A running branch from ``start``, at a commit of its own holding ``head``, or still at ``start``."""

        branch = self.roster.next_branch_id()
        self.roster.open(branch, origin=BranchOrigin.FIRST_BATCH, start_commit=start, k=1)
        self.heads[branch] = start
        if head is not None:
            self.commit(branch, head)
        return branch

    def commit(self, branch: str, recipe: Recipe) -> None:
        commit = f"c-{branch}-{len(self.commits)}"
        self.repo.recipes[commit] = recipe
        self.commits.append(CommitNode(commit, self.heads[branch], branch, CommitOrigin.COMMIT))
        self.heads[branch] = commit

    def reroot(self, branch: str, onto: str) -> None:
        """The branch's runtime re-roots it onto the integration commit ``onto``, as its ``REROOT`` lineage reads."""

        self.heads[branch] = onto

    def lineage(self) -> LineageView:
        nodes = tuple(
            BranchNode(branch, LineageKind.OPEN, self.roster.entry(branch).start_commit, head)
            for branch, head in self.heads.items()
        )
        return LineageView(tuple(self.commits), nodes)

    def read(self) -> dict[str, OwnChange]:
        return dict(asyncio.run(OwnChanges(self.repo, self.roster).of_running(self.lineage())))

    def own_changes(self) -> dict[str, tuple[str, ...]]:
        return {branch: change.items for branch, change in self.read().items()}


def test_each_running_branch_with_a_commit_of_its_own_lists_its_change_in_order(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    first = session.branch("c-root", _config("--max-num-seqs 128", VLLM_USE_AITER="1"))
    second = session.branch("c-root", _config("--max-num-seqs 256"))

    assert session.own_changes() == {
        first: ("arg --max-num-seqs=128", "env VLLM_USE_AITER=1"),
        second: ("arg --max-num-seqs=256",),
    }


def test_patches_are_listed_by_content_so_the_same_patch_under_another_name_reads_the_same(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    first = session.branch("c-root", _patched(PatchRef("patch/vllm/0001-moe.patch", "a" * 64)))
    second = session.branch("c-root", _patched(PatchRef("patch/vllm/0001-moe-align.patch", "a" * 64)))

    changes = session.own_changes()
    assert changes[first] == changes[second] and f"patch +{'a' * 64}" in changes[first]


def test_branches_refilled_from_one_integration_head_without_a_commit_of_their_own_list_nothing(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    session.integration("c-integration", _config(**INHERITED))
    session.branch("c-integration")
    session.branch("c-integration")

    assert session.own_changes() == {}


def test_only_the_change_since_a_branchs_own_start_counts_not_what_it_inherited(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    session.integration("c-integration", _config(**INHERITED))
    first = session.branch("c-integration", _config(**INHERITED, ATTENTION="triton"))

    assert session.own_changes() == {first: ("env ATTENTION=triton",)}
    assert len(own_change(ROOT, _config(**INHERITED, ATTENTION="triton"))) == len(INHERITED) + 1


def test_stopped_branches_and_the_integration_branch_are_not_listed(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    same = _config(VLLM_USE_AITER="1")
    running = session.branch("c-root", same)
    stopped = session.branch("c-root", same)
    session.roster.stop(stopped, BranchStop(StopCause.JUDGE, "flat", 1.0))
    session.integration("c-merged", same)

    assert set(session.own_changes()) == {running}


def test_branches_re_rooted_onto_one_integration_head_without_a_commit_since_list_nothing(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    first = session.branch("c-root", _config(ATTENTION="triton"))
    second = session.branch("c-root", _config(MOE="ck"))
    session.integration("c-integration", _config(ATTENTION="triton", MOE="ck", **INHERITED))
    session.reroot(first, "c-integration")
    session.reroot(second, "c-integration")

    assert session.own_changes() == {}


def test_a_re_rooted_branch_s_change_is_read_from_the_integration_commit_it_moved_onto(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    first = session.branch("c-root", _config(ATTENTION="triton"))
    session.integration("c-integration", _config(ATTENTION="triton", **INHERITED))
    session.reroot(first, "c-integration")
    session.commit(first, _config(ATTENTION="triton", **INHERITED, MOE_BLOCK="64"))

    assert session.read() == {first: OwnChange("c-integration", ("env MOE_BLOCK=64",))}


def test_a_dropped_setting_is_a_change_of_its_own() -> None:
    assert own_change(_config("--enforce-eager", KNOB="1"), _config()) == (
        "arg --enforce-eager unset",
        "env KNOB unset",
    )


def test_reading_the_changes_stops_no_branch(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    same = _config(VLLM_USE_AITER="1")
    session.branch("c-root", same)
    session.branch("c-root", same)

    assert session.own_changes()
    assert all(entry.stop is None for entry in session.roster.entries())
