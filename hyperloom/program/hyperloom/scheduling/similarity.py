# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What each running specialist branch changed on its own, listed for the judge to compare.

A branch's own change is what ``hyperloom.contracts.recipe.diff`` finds from the recipe of the commit it last followed
to that of its head: each server argument and environment variable at its new value, each patch and kernel added or
dropped by content hash, each component's new upstream ref, each item newly or no longer unexpressed, and a changed
image. Both commits are read off the blackboard's lineage: the head is the branch's head there, and the commit it
followed is the first one, walking back from that head through parents, that is not the branch's own commit -- its
start commit, or the integration commit a re-root moved it onto. It is not read from the root, because two branches
that follow the same integration commit share every integration change they inherited, and from the root they would
look alike for it. Each list comes with the commit it was read from, so that the judge compares two lists on the same
base only. A branch whose head is not a commit of its own, one just re-rooted included, has no change and is not listed,
nor is the integration branch. Nothing here compares branches or stops one: the judge reads the lists and decides.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hyperloom.contracts.recipe import Recipe, ValueChange, diff
from hyperloom.contracts.blackboard.records import LineageView
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.scheduling.roster import BranchStatus, Roster
from hyperloom.session.settings import BranchKind


def _values(kind: str, changes: Sequence[ValueChange]) -> set[str]:
    return {f"{kind} {item.name}" + (" unset" if item.after is None else f"={item.after}") for item in changes}


def _hashes(kind: str, added: frozenset[str], dropped: frozenset[str]) -> set[str]:
    return {f"{kind} +{value}" for value in added} | {f"{kind} -{value}" for value in dropped}


def own_change(start: Recipe, head: Recipe) -> tuple[str, ...]:
    """What ``head`` changes from ``start``, one item per setting, file and ref it sets or drops, in order."""

    change = diff(start, head)
    items = _values("arg", change.args) | _values("env", change.envs)
    items |= {
        f"ref {item.component}" + (" dropped" if item.after is None else f"@{item.after}") for item in change.refs
    }
    items |= _hashes("patch", change.patches_only_in_second, change.patches_only_in_first)
    items |= _hashes("kernel", change.kernels_only_in_second, change.kernels_only_in_first)
    items |= _hashes("unexpressed", change.unexpressed_only_in_second, change.unexpressed_only_in_first)
    if change.base_image_changed:
        items.add(f"image {head.base_image_digest} {head.runtime_snapshot}")
    return tuple(sorted(items))


def followed_commit(lineage: LineageView, branch: str, head: str) -> str:
    """The commit ``branch`` last followed: the first one back from ``head`` through parents not of its own."""

    current = head
    while (node := lineage.commit(current)) is not None and node.branch == branch:
        current = node.parent_commit
    return current


@dataclass(frozen=True)
class OwnChange:
    """A running specialist branch's own change: the commit it last ``followed`` and what its head changes from it."""

    followed: str
    items: tuple[str, ...]


class OwnChanges:
    """Reads the running specialist branches off the roster and their recipes out of the experiment repository."""

    def __init__(self, repo: ExperimentRepo, roster: Roster) -> None:
        self._repo = repo
        self._roster = roster

    async def of_running(self, lineage: LineageView) -> Mapping[str, OwnChange]:
        """Each running specialist branch's own change, its head and the commit it followed read
        off ``lineage``; a branch whose head is no commit of its own, or that ``lineage`` does not hold yet, is left
        out."""

        heads = {node.branch: node.head_commit for node in lineage.branches}
        changes: dict[str, OwnChange] = {}
        for entry in self._roster.entries():
            if entry.kind is not BranchKind.SPECIALIST or entry.status is not BranchStatus.RUNNING:
                continue
            head = heads.get(entry.branch)
            followed = followed_commit(lineage, entry.branch, head) if head is not None else None
            if followed is None or followed == head:
                continue
            start, recipe = await self._repo.read_recipe(followed), await self._repo.read_recipe(head)
            changes[entry.branch] = OwnChange(followed, own_change(start, recipe))
        return changes


__all__ = [
    "OwnChange",
    "OwnChanges",
    "followed_commit",
    "own_change",
]
