# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which committed specialist commits the integrator offers on an integration head.

A commit is offered once per head, until it is merged or found already on the head, except where the answer it
already has still holds. An answer holds when it is about the candidate's own change rather than about the head the
change met: ``NOT_STACKABLE`` is the rule gate's measured one, and a merge test the candidate failed is another --
the merged recipe did not run, and a head that changes nothing the change names builds the same recipe again. The
change is the one a merge carries: from the candidate's merge base with the head, so it holds the change of every
parent of the candidate that was never merged. The integration head only grows, so such an answer stands until a
later merge changes one of the things that change names -- a server argument, an environment variable, a kernel
artifact, a component's upstream pin or one of the files a component's patches touch -- and then the candidate is
offered again. Two candidates that patch the same component in different files name nothing in common and do not
release each other. A merge attempt that settled nothing comes back on the next head whatever it named: a regression
set that did not run clean, a conflict, a candidate another of the round's merges superseded, and a test that ended
as an infrastructure failure -- the node's, not the candidate's -- up to :data:`MERGE_INFRA_RETRIES` times per
candidate. Past that such a test holds as an answer, as one the candidate failed does: a merge that ends that way on
every head costs a test each time. The session's base image is fixed, and
:func:`~hyperloom.repo.merge.carry` refuses a candidate that moves it, so an image is never one of the
things a change names here.

One merge attempt comes back on the same head: a merge test an earlier run of the session left with no answer. A run
that ends takes its merge tests back, and the run that carries the session on finds the head where it was. The
commit such a test was made for was recorded as tried on that head when the toolbox took the test, so it would wait
for another merge to move the head, with a gain the session measured once and never landed, or never measured at all.
The run that finds it offers it once more on that head, unless what its test said is an answer about its own change.
Once this run has started a merge test of it, it is offered once per head again. A commit the test only carried, since
the one it was made for is built on it, does not come back for it: its own merge test may have answered on that head,
and the test made again carries it again. Nor does one whose tests there the infrastructure ended more than
:data:`MERGE_INFRA_RETRIES` times over the runs of the session, or each run would spend another on the same node.

A member of a bundle that did not merge comes back as well, on whatever head is current, where the run that tested the
bundle ended before the member's own merge test started. What came of a bundle is about its members together, and only
that run knew that it owed each of them a test. What an earlier run owed comes before the cap below: the answers of a
bundle, and of a commit built on the candidate, count towards it too.

An answer the rule gate measured is released at most once: a candidate not stackable on
:data:`NOT_STACKABLE_ANSWERS` integration heads is not offered again, whatever later merges change. A change that
names a file every change of its kind patches is released by nearly every merge, and a head that only grows by
improvements rarely makes room for a change it already turned down twice. The count is the blackboard's, over every
merge attempt the candidate took part in, so a conflict on a later head, which replaces its latest merge, does not
reset it.

The commits offered on a head come in three groups, each in the order the blackboard gives them: first those whose
latest merge test a round superseded, then those no merge attempt took yet, then the others coming back. A superseded
commit was measured as one that may be merged and lost only to another of its round; behind every new commit it would
meet a head that has moved further from the one it was measured on. The integration branch tests only as many merges
at a time as its K, and a commit waiting for its first answer learns more, and tells its branch more, than one coming
back for another.

A commit that a retraction on its branch was committed on top of is never offered: the retraction undoes a change one
of those commits made, the agent found that change invalid, and merging the retraction carries what the rest changed.

The asymmetry with a merged or already-on-head commit is deliberate: its change is on the head, and a later merge
that overrode a value it set was itself judged an improvement over a head that held the old value, so the old value
has been measured and beaten.

:func:`touched` names what a change sets, not what it sets it to, because a candidate competes with whatever value
the head now holds for a setting it names; ``similarity.own_change`` lists what the same recipes change by value,
which the judge reads of each running branch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from hyperloom_common.unified_diff import touched_paths
from hyperloom.contracts.measurement import FailureClass, Validity
from hyperloom.contracts.recipe import PatchRef, Recipe, diff
from hyperloom.contracts.blackboard.interfaces import CommitQuery, RecordSearch
from hyperloom.contracts.blackboard.records import CommittedCommit, MergeState, OwnMerge
from hyperloom.contracts.blackboard.vocab import FAILED_MERGES, MergeOutcome
from hyperloom.contracts.repo import ExperimentRepo

#: How many times a candidate is offered again after a merge test that ended as an infrastructure failure.
MERGE_INFRA_RETRIES = 2
#: On how many integration heads a candidate is measured not stackable before it is no longer offered.
NOT_STACKABLE_ANSWERS = 2


def no_longer_offered(commit: CommittedCommit) -> bool:
    """Whether ``commit`` was measured not stackable on as many heads as :data:`NOT_STACKABLE_ANSWERS`."""

    return commit.not_stackable >= NOT_STACKABLE_ANSWERS


def _upstreams(recipe: Recipe) -> dict[str, str]:
    return {pinned.component: pinned.upstream_ref for pinned in recipe.components}


def _patches(recipe: Recipe) -> dict[str, frozenset[str]]:
    return {pinned.component: frozenset(patch.sha256 for patch in pinned.patches) for pinned in recipe.components}


def _kernels(recipe: Recipe) -> dict[str, str]:
    return {f"{artifact.kind.value} {artifact.target}": artifact.sha256 for artifact in recipe.kernels}


def _differing(before: Mapping[str, object], after: Mapping[str, object]) -> set[str]:
    return {key for key in {*before, *after} if before.get(key) != after.get(key)}


def _rebased(before: Recipe, after: Recipe) -> set[str]:
    """The components both recipes pin, at different upstream commits: every file they build moved with the pin."""

    old, new = _upstreams(before), _upstreams(after)
    return {name for name in old.keys() & new.keys() if old[name] != new[name]}


def _restacked(before: Recipe, after: Recipe) -> dict[str, frozenset[str]]:
    """Per component whose upstream pin held still, the sha256 of the patches one side stacks and the other does not.

    A component only one side names is one its patches create out of the installed package, so its appearance is a
    change of those patches rather than a move of the pin.
    """

    old, new = _patches(before), _patches(after)
    stood = {*old, *new} - _rebased(before, after)
    changed = ((name, old.get(name, frozenset()) ^ new.get(name, frozenset())) for name in stood)
    return {name: shas for name, shas in changed if shas}


def touched(before: Recipe, after: Recipe, patched: Mapping[str, frozenset[str]]) -> frozenset[str]:
    """What a change from ``before`` to ``after`` names: each argument, variable, kernel slot, upstream pin and
    patched component file it sets, drops or moves, whatever the value it gives them.

    ``patched`` gives the files a patch touches, by sha256, for every patch the two recipes do not both stack.
    """

    change = diff(before, after)
    names = {f"arg {item.name}" for item in change.args}
    names |= {f"env {item.name}" for item in change.envs}
    names |= {f"component {name}" for name in _rebased(before, after)}
    names |= {f"kernel {slot}" for slot in _differing(_kernels(before), _kernels(after))}
    names |= {
        f"component {name} file {path}"
        for name, shas in _restacked(before, after).items()
        for sha in shas
        for path in patched[sha]
    }
    return frozenset(names)


def _merge_base(commit: CommittedCommit, unmerged: Mapping[str, CommittedCommit]) -> str:
    """The commit a merge of ``commit`` carries its change from: its nearest ancestor that is merged or no specialist
    commit, of ``unmerged`` the specialist commits not merged.

    The blackboard answers for the repository's merge base because the integrator records every commit a landed merge
    carries as merged: one the blackboard does not record as merged is on no integration head, and one it does is on
    every head since its merge.
    """

    base = commit.parent_commit
    while base in unmerged:
        base = unmerged[base].parent_commit
    return base


class CandidateBlackboard(CommitQuery, RecordSearch, Protocol):
    """What :class:`Candidates` reads: the committed commits, and how a candidate's last merge test ended."""


class Candidates:
    """The committed commits the integrator offers, and the recipes and patches it has read to decide.

    A commit's recipe never changes and a patch's text is fixed by its sha256, so each is read from ``repo`` once:
    the idle merge loop asks on every tick, and both sides of the overlap are changes between commits already read.
    The blackboard keeps only a candidate's latest merge, so the merge tests that ended as infrastructure failures are
    tallied here as the integrator records each that measured nothing. It leaves a superseded merge test pending as
    it does one whose regression set did not run clean, so the integrator notes those here too; after a restart a
    superseded commit comes back with the others.
    """

    def __init__(self, blackboard: CandidateBlackboard, repo: ExperimentRepo) -> None:
        self._blackboard = blackboard
        self._repo = repo
        self._recipes: dict[str, Recipe] = {}
        self._patched: dict[str, frozenset[str]] = {}
        self._infra_ended: dict[str, set[str]] = {}
        self._superseded: set[str] = set()
        self._started: set[str] = set()
        self._retractions: dict[str, bool] = {}

    async def offered_on(self, head: str) -> tuple[CommittedCommit, ...]:
        """The committed commits to test on ``head``: those whose latest merge test a round superseded, then those no
        merge attempt took yet, then the others coming back, each in the order the blackboard gives them."""

        committed = await self._blackboard.committed()
        unmerged = {commit.commit_id: commit for commit in committed if commit.merged_into is None}
        retracted = await self._retracted(committed)
        offered = []
        for commit in committed:
            if commit.commit_id not in retracted and await self._offered(commit, head, unmerged):
                offered.append(commit)
        return tuple(sorted(offered, key=self._turn))

    def _turn(self, commit: CommittedCommit) -> int:
        """The group ``commit`` is offered in, the lowest first."""

        last = commit.last_merge
        if last is not None and last.request_id in self._superseded:
            return 0
        return 2 if commit.merge_attempts else 1

    def record_superseded(self, request_id: str) -> None:
        """Note ``request_id``, a merge test judged as one that may be merged which another merge of its round
        superseded."""

        self._superseded.add(request_id)

    def record_started(self, request_id: str) -> None:
        """Note ``request_id``, a merge test this run of the session started: a pending merge test that is not noted
        here is one an earlier run left (:meth:`_left_unanswered`)."""

        self._started.add(request_id)

    async def _retracted(self, committed: tuple[CommittedCommit, ...]) -> set[str]:
        """The commits a retraction on their branch was committed on top of. The retraction undoes a change one of them
        made, and merging it carries what the others changed; any of them merged alone could carry the change its own
        agent found invalid into the integration head."""

        by_id = {commit.commit_id: commit for commit in committed}
        retracted: set[str] = set()
        for commit in committed:
            if commit.request_id not in self._retractions:
                self._retractions[commit.request_id] = (
                    await self._blackboard.record(commit.request_id)
                ).landed_retraction
            below = by_id.get(commit.parent_commit) if self._retractions[commit.request_id] else None
            while below is not None and below.branch == commit.branch and below.commit_id not in retracted:
                retracted.add(below.commit_id)
                below = by_id.get(below.parent_commit)
        return retracted

    async def _offered(self, commit: CommittedCommit, head: str, unmerged: Mapping[str, CommittedCommit]) -> bool:
        last = commit.last_merge
        if commit.merged_into is not None:
            return False
        if last is None or await self._left_unanswered(commit.commit_id, head):
            return True
        if no_longer_offered(commit) or last.integration_head == head or last.outcome is MergeOutcome.ALREADY_ON_HEAD:
            return False
        if not await self._answered_the_change(commit.commit_id, last):
            return True
        own = await self._touched_between(_merge_base(commit, unmerged), commit.commit_id)
        return bool(own & await self._touched_between(last.integration_head, head))

    async def _left_unanswered(self, candidate: str, head: str) -> bool:
        """Whether an earlier run of the session ended before it had the answer about ``candidate`` itself it was to
        get, by the latest merge attempt made for it.

        That is a bundle that did not merge, on any head: its answer is about its members together, and the run owed
        each of them a merge test of its own. Or it is a merge test on ``head`` that is still ``PENDING`` and no answer
        about the candidate's own change (:meth:`_answered_the_change`): one taken back before it ended, one that
        measured and whose merge was never concluded, or one the infrastructure ended, for which the runs of the session
        share one limit of :data:`MERGE_INFRA_RETRIES` on a head. A merge of the candidate skipped untested is neither:
        a conflict is the same on the same head.
        """

        own = await self._earlier_merges(candidate)
        if not own:
            return False
        last = own[-1].state
        if own[-1].bundled and last.outcome in FAILED_MERGES:
            return True
        if last.outcome is not MergeOutcome.PENDING or last.integration_head != head:
            return False
        if await self._answered_the_change(candidate, last):
            return False
        tests = [merge.state.request_id for merge in own if merge.state.integration_head == head]
        return len([test for test in tests if test and await self._ended_by_infra(test)]) <= MERGE_INFRA_RETRIES

    async def owed_alone(self, candidate: str) -> bool:
        """Whether an earlier run of the session said nothing about ``candidate`` alone since a bundle it was in did not
        merge: it is tested on its own then, and joins no other bundle before."""

        merges = await self._earlier_merges(candidate)
        answers = [merge for merge in merges if merge.state.outcome is not MergeOutcome.PENDING]
        return bool(answers) and answers[-1].bundled

    async def _earlier_merges(self, candidate: str) -> tuple[OwnMerge, ...]:
        """The merge attempts made for ``candidate``, the latest last, while the latest is an earlier run's; none once
        this run started a merge test of it (:meth:`record_started`), so one whose regression set did not run clean is
        not tested again and again on a head that does not move."""

        own = await self._blackboard.own_merges(candidate)
        return () if own and own[-1].state.request_id in self._started else own

    async def _answered_the_change(self, candidate: str, last: MergeState) -> bool:
        """Whether ``last`` settled something about ``candidate``'s own change rather than about the head it met.

        A merge test the candidate failed is such an answer: what the toolbox could not run it does not run again on
        a head that changes nothing the change names. A test that ended as an infrastructure failure is not, until the
        candidate had more than :data:`MERGE_INFRA_RETRIES` of them, and neither is a round that superseded the
        candidate or a regression set that did not run clean -- they leave the candidate ``PENDING`` too. ``last`` is
        one of them whether or not it was tallied, as after a restart.
        """

        if last.outcome is MergeOutcome.NOT_STACKABLE:
            return True
        if last.outcome is not MergeOutcome.PENDING:
            return False
        request_id = str(last.request_id)
        result = (await self._blackboard.record(request_id)).result
        if result is None:
            return False
        if result.failure_class is FailureClass.INFRA:
            return len(self._infra_ended.get(candidate, set()) | {request_id}) > MERGE_INFRA_RETRIES
        return result.validity is Validity.CANDIDATE_FAILED

    async def record_unmeasured(self, carried: tuple[str, ...], request_id: str) -> None:
        """Tally ``request_id``, a merge test that measured nothing, against each commit it ``carried`` if the
        infrastructure ended it."""

        if await self._ended_by_infra(request_id):
            for commit in carried:
                self._infra_ended.setdefault(commit, set()).add(request_id)

    async def _ended_by_infra(self, request_id: str) -> bool:
        result = (await self._blackboard.record(request_id)).result
        return result is not None and result.failure_class is FailureClass.INFRA

    async def _touched_between(self, before: str, after: str) -> frozenset[str]:
        old, new = await self._recipe(before), await self._recipe(after)
        wanted = {sha for shas in _restacked(old, new).values() for sha in shas}
        patched = {}
        for commit, recipe in ((before, old), (after, new)):
            for patch in (stacked for component in recipe.components for stacked in component.patches):
                if patch.sha256 in wanted:
                    patched[patch.sha256] = await self._patch_files(commit, patch)
        return touched(old, new, patched)

    async def _patch_files(self, commit: str, patch: PatchRef) -> frozenset[str]:
        """The files ``patch`` touches, read from ``commit``, whose recipe stacks it."""

        if patch.sha256 not in self._patched:
            self._patched[patch.sha256] = frozenset(touched_paths(await self._repo.patch_text(commit, patch.path)))
        return self._patched[patch.sha256]

    async def _recipe(self, commit: str) -> Recipe:
        if commit not in self._recipes:
            self._recipes[commit] = await self._repo.read_recipe(commit)
        return self._recipes[commit]


__all__ = [
    "MERGE_INFRA_RETRIES",
    "NOT_STACKABLE_ANSWERS",
    "CandidateBlackboard",
    "Candidates",
    "no_longer_offered",
    "touched",
]
