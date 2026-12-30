# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which commits FINAL validates (:mod:`~hyperloom.scheduling.final`): the integration head and the best single
branch's head."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from hyperloom.blackboard.changes import same_recipe
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Blackboard
from hyperloom.contracts.blackboard.records import BranchProgress
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.scheduling.explore import integration_row
from hyperloom.scheduling.final_nodes import Anchor, session_anchor
from hyperloom.scheduling.final_steps import session_state

INTEGRATION_LABEL = "integration"
BEST_BRANCH_LABEL = "best_branch"


@dataclass(frozen=True)
class FinalCandidate:
    """A commit FINAL validates; ``recorded_value`` is its recorded value of the primary metric, if it has one,
    ``root`` says it is the session's root, and ``node`` names the node that value was measured on, in a session
    that ran on more than one (:mod:`~hyperloom.scheduling.final_nodes`). ``carried`` is what its record is worth
    on the node FINAL runs on, which its cold start is held to there
    (:attr:`~hyperloom.scheduling.final_nodes.Anchor.carried`); ``None`` in a session of one baseline, where that
    is ``recorded_value`` itself."""

    label: str
    branch: str
    commit: str
    recorded_value: float | None
    root: bool = False
    node: str | None = None
    carried: float | None = None


@dataclass(frozen=True)
class FinalCandidates:
    """The candidates, and ``baseline_value``, the baseline of the primary metric the session recorded for its root,
    ``root_commit``. ``state`` names what the session held when they were chosen
    (:func:`~hyperloom.scheduling.final_steps.session_state`): a FINAL that carries on an earlier one's validation
    does so only over the same state."""

    integration: FinalCandidate
    best_branch: FinalCandidate | None
    baseline_value: float
    state: str
    root_commit: str

    @property
    def each(self) -> tuple[FinalCandidate, ...]:
        return (self.integration,) if self.best_branch is None else (self.integration, self.best_branch)


def _branch_candidate(row: BranchProgress, integration_head: str, metric: str) -> FinalCandidate | None:
    if row.branch == INTEGRATION_BRANCH or not row.commits:
        return None
    value = row.head_value.get(metric)
    if value is None or row.head_commit == integration_head:
        return None
    return FinalCandidate(BEST_BRANCH_LABEL, row.branch, row.head_commit, value)


async def choose_candidates(
    progress: Sequence[BranchProgress],
    integration: BranchProgress,
    metric: str,
    repo: ExperimentRepo,
    anchor: Anchor,
) -> FinalCandidates:
    """The head of ``integration`` and the specialist head with the highest recorded ``metric`` over every branch the
    blackboard knows, against the session's baseline, ``anchor``'s; its root commit is the integration head still
    when nothing merged. Each candidate carries what its record is worth against that baseline
    (:attr:`~hyperloom.scheduling.final_nodes.Anchor.carried`), and the heads are ranked by it
    (:meth:`~hyperloom.scheduling.final_nodes.Anchor.worth`): heads recorded on more than one node by what each
    gained over the baseline of its own node, and the heads of a session of one baseline by their recorded values.

    A branch with no commit offers no single-branch candidate, and neither does one whose head carries the recipe the
    integration head already carries: a merge writes the branch's work as a new commit, so the two differ by commit
    and are one recipe, which FINAL would otherwise validate twice. The next branch down then stands for the session's
    single-branch work instead.
    """

    head, root = integration.head_commit, anchor.baseline.root_commit
    offered = [_branch_candidate(row, head, metric) for row in progress]
    named = [
        replace(row, node=anchor.nodes.get(row.commit), carried=anchor.carried.get(row.commit))
        for row in offered
        if row is not None
    ]
    ranked = sorted(named, key=lambda candidate: -anchor.worth(candidate.commit, candidate.recorded_value))
    value = integration.head_value.get(metric)
    node, carried = anchor.nodes.get(head), anchor.carried.get(head)
    candidate = FinalCandidate(INTEGRATION_LABEL, INTEGRATION_BRANCH, head, value, head == root, node, carried)
    best = await _best_of_its_own(ranked, head, repo)
    return FinalCandidates(candidate, best, anchor.baseline.values[metric], session_state(progress), root)


async def session_candidates(blackboard: Blackboard, repo: ExperimentRepo, metric: str) -> FinalCandidates:
    """:func:`choose_candidates` over every branch ``blackboard`` holds progress of, against the session's root."""

    progress = await blackboard.progress()
    integration = integration_row(progress)
    if integration is None:
        raise RuntimeError("the blackboard has no integration branch after PRELUDE recorded its root")
    anchor = await session_anchor(blackboard, progress, metric)
    return await choose_candidates(progress, integration, metric, repo, anchor)


async def _best_of_its_own(
    ranked: Sequence[FinalCandidate], integration_head: str, repo: ExperimentRepo
) -> FinalCandidate | None:
    """The first of ``ranked`` whose commit is not the integration head's recipe over again."""

    if not ranked:
        return None
    head = await repo.read_recipe(integration_head)
    for candidate in ranked:
        if not same_recipe(await repo.read_recipe(candidate.commit), head):
            return candidate
    return None


__all__ = [
    "BEST_BRANCH_LABEL",
    "INTEGRATION_LABEL",
    "FinalCandidate",
    "FinalCandidates",
    "choose_candidates",
    "session_candidates",
]
