# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The integrator: carries specialist commits onto the integration branch, in rounds of up to K merge tests.

Candidates are the blackboard's committed specialist commits, whatever became of the branch that made them: those a
round superseded, then those no merge attempt took yet, then the others coming back, each in the order the blackboard
gives them (foundation fixes first, then by their own gain). Each is tried once per integration head, and once more
on a head where an earlier run of the session left its merge test with no answer, until it is
merged or found already on the head,
except that one the rule gate measured as not stackable waits until a later merge changes something its own change
names, and is not offered again once measured not stackable on
:data:`~hyperloom.scheduling.candidates.NOT_STACKABLE_ANSWERS` heads; the merge-log entry of the answer
that reaches the cap says so. See :mod:`hyperloom.scheduling.candidates`. A round
tests up to the integration branch's K candidates at once on the same head, and a slot it had nothing to fill takes
the first commit committed while it runs rather than standing idle until the round ends; once its tests have ended,
the one that may be merged and gained most on the head is merged, a lead adoption or a foundation fix before any
other, and every other one that may is superseded: it gets no judgement and is tried again on the
new head, before the commits no merge attempt took yet. A merge whose test did not measure is tried again too, a
limited number of times where it ended as an infrastructure
failure, and one whose regression set did not run clean: the set says a
case did not come back clean, not whether it reproduced or never ran, so it settles nothing about the candidate. A
merge the experiment repository cannot combine, or whose test the toolbox refuses, is skipped and recorded
like an unresolved conflict. One that leaves the head's recipe as it is, or in a session that keeps an option
inventory only spells an option of the head's launch another way, is skipped untested as already on the head:
another branch's commit already brought the same change, and the head keeps it, so it is not tried again, as a merged
commit is not.

The experiment repository carries the candidate's change from its merge base with the integration head, so a
candidate whose parents were never merged brings their change with its own, and it names every commit it carries; a
tested merge records them all as its source commits, so each one the merge lands is merged with the candidate. It
reports what conflicts: where the two set a server argument or environment variable differently the candidate's value wins, and the
integrator records every overridden value in the decision log; where both tuned one kernel slot the merge unites the
two tables, and that is recorded there too, since the merged recipe then loads a table neither branch measured and
the merge test's gain is measured on it; a patch that does not apply where the merge puts it
goes to :class:`LlmPatchResolver`, and a merge it cannot resolve is skipped and recorded. The merged change is tested
from the integration head and judged by the rule gate, and a candidate about to be merged runs the regression set,
before anything is written, so only a candidate that keeps the regression set passing reaches the integration branch
and nothing on it is ever reverted. That candidate is an improvement, or a foundation fix the accuracy gate passed
whatever its gain: a fix the other branches build on is worth merging even when it costs throughput. A foundation fix
merges without a gain only when it carries nothing but itself; one that brings parents never merged is judged as any
candidate is, so a fix cut from a regressed commit does not take that commit onto the integration branch unjudged.

A round also adopts a stranded lead (:mod:`hyperloom.blackboard.rsi.stranded`), a branch whose head leads
the integration head by more than the bar while a commit of its own failed to merge, the largest lead first: it
offers that branch's head as a candidate in the round's first slot, and the merge carries everything the branch holds
that the integration head lacks, the branch's values winning where both set one. The adoption is tested, judged and
checked like any other merge, and it is never a foundation fix. A branch's head is adopted at most once per integration head, and its report and merge-log entry say
it is an adoption.

On a workload that bundles its merges (:attr:`~hyperloom.session.settings.Workload.bundles_merges`,
AgentX), whose integrator is a :class:`BundlingIntegrator`, the commits a look finds to start, two or more of them, are carried onto the head together in the order they
were offered and take one slot: one merge test of the bundle, judged, checked and recorded as any merge is, so a
bundle that may be merged lands as one integration commit whose source commits are every member's. A member that does
not combine with the head and the members before it is left out, and a bundle that does not merge sends its members
back: each of them is then owed a merge test of its own, on whatever head is current once a slot is free, so a bundle
never merges what single tests would not and never stands in for a member's own answer. The run that carries a session
on owes that test to each member an earlier run ended with no answer about. A foundation fix is never bundled, since it
merges without the gain a bundle is judged on.

When EXPLORE ends, :meth:`Integrator.finish_round` ends the rounds: no merge test starts any more, and the round under
way takes back each merge test the rule gate has not asked a confirm for. A merge waiting for its confirm goes on to
its end, so a gain measured once already still reaches the integration head FINAL reads, and of two that end the
round merges the one it would have merged before; the caller says how long it waits for the tests and for the set.
When the wait for the tests runs out, :meth:`Integrator.withdraw_unfinished` takes back those still running, so the
round concludes the merges whose tests ended.

A caller with no time left for that cancels the round instead, and no regression set runs after that. So a round that
holds a merge that may be merged while its other tests run puts the regression set to it as its test ends, and a
cancelled round merges, of those it holds, the one that gained most among those the set has passed on. One that may be
merged and is not, because the set had not passed on it, is recorded as such in the merge log and warned about.

Before EXPLORE opens, :meth:`Integrator.replay_champion` carries the Recipe KB champion PRELUDE prepared onto the
root the same way and by the same rule, judged once PRELUDE has anchored the baseline. It is nobody's candidate, so no merge attempt records it and the regression
set it would run is still empty; what it leaves the integration branch at is the commit EXPLORE opens on.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence, Set
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING

from hyperloom_common.jsonio import extract_last_json_with_key
from hyperloom.contracts.measurement import Purpose, TestKind
from hyperloom.contracts.recipe import ComponentPatches, Recipe, RecipeDelta, RecipeError, ValueChange, apply
from hyperloom.measure.compile import BlobError
from hyperloom.contracts.gate import NotMeasured
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Blackboard
from hyperloom.contracts.blackboard.records import CommittedCommit, JudgementWrite, MergeAttempt, WarmReplay
from hyperloom.contracts.blackboard.vocab import Conclusion, MergeOutcome
from hyperloom.contracts.repo import (
    ExperimentRepo,
    PatchConflict,
    RebasedPatch,
    ReplacedPatch,
    RepoMerge,
    ResolvedPatch,
    UnitedTable,
)
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.blackboard.knowledge.warm_start import ChampionOutcome, PreparedReplay
from hyperloom.blackboard.rsi.stranded import StrandedLead
from hyperloom.common.agentx_objective import BELOW_THRESHOLD
from hyperloom.rulegate.inferencex import GAIN_BELOW_THRESHOLD, GAIN_NOT_CONFIRMED
from hyperloom.scheduling.candidates import NOT_STACKABLE_ANSWERS, Candidates, no_longer_offered
from hyperloom.session.clock import Clock
from hyperloom.specialist.prompts import text_version
from hyperloom.scheduling.decisions import Decision, DecisionKind, DecisionLog
from hyperloom.contracts.llm import STOPPED_AT_MAX_TOKENS, Completion, CompletionFailed, CompletionReply
from hyperloom.session.requests import SessionChecks, integration_test_request

if TYPE_CHECKING:
    from hyperloom.measure.runner.native.server_options import OptionInventory

logger = logging.getLogger(__name__)

SUPERSEDED = "superseded: another candidate of the round was merged onto this head first"
#: How the reason begins of a merge that may be merged and was not: nothing runs the regression set once the round is
#: cancelled, as it is when EXPLORE ends with no time for a confirm, out of GPU hours or of cards.
NOT_CHECKED_AT_CANCEL = "not merged: the round was cancelled before the regression set passed on this merge"
EXPLORATION_ENDED = "exploration ended"
ALREADY_ON_HEAD = "its change is already on the integration head"
#: How a lead adoption's reason begins, naming the branch whose head it merges.
ADOPTING_LEAD = "adopting the lead of {}"
#: How a bundle's reason begins, naming its members.
BUNDLING = "a bundle of {}"
#: Ends the reason of a not-stackable merge that took one of its commits to the cap, naming them.
NOT_OFFERED_AGAIN = f"not offered again, not stackable on {NOT_STACKABLE_ANSWERS} integration heads"
#: The fewest commits a merge test carries together as a bundle.
BUNDLE_MIN_MEMBERS = 2
#: A patch the three-way rebase could not settle and the resolver's answer did not resolve either.
CONFLICT_UNRESOLVED = "unresolved patch conflict"
#: The same conflict, lost before any answer: no call about it reached the resolver. Counted apart from
#: :data:`CONFLICT_UNRESOLVED`, because a timed-out call says nothing about whether the patches can be combined.
RESOLVER_UNREACHED = "the patch resolver could not be asked"
#: The same conflict, lost to an answer the output token cap cut off: a longer cap, not another model, would settle it.
CONFLICT_TRUNCATED = "the patch resolver's answer was cut off at its output cap"


class ConflictLoss(str, Enum):
    """Why a merge was lost to a conflicting patch, as the merge log records it."""

    UNRESOLVED = "unresolved"
    TRUNCATED = "truncated"
    RESOLVER_UNREACHED = "resolver_unreached"


#: The JSON key the resolver's reply carries the rewritten patch under; ``null`` means it cannot be combined.
PATCH_KEY = "patch"
#: The resolver's answers per conflicting patch: a rewrite that does not apply is asked for once more, with why.
RESOLVER_ATTEMPTS = 2
#: The calls per conflicting patch that may fail to reach the model and be made again before the merge is lost under
#: :data:`RESOLVER_UNREACHED`. Such a call gave no answer, so it counts towards no :data:`RESOLVER_ATTEMPTS`.
RESOLVER_UNREACHED_RETRIES = 1
NO_PATCH = "the answer carried no patch"
#: What the second prompt adds after the first, followed by why the first answer gave no rewrite that applies.
RETRY_FEEDBACK = "Your last rewrite failed to apply: "
RESOLVER_SYSTEM_PROMPT = (
    "You resolve patch conflicts while merging two optimizations of an LLM inference server. "
    "A patch of a component did not apply on top of the other patches of that component. Rewrite it so it applies "
    "on top of them and keeps its intent, without undoing what the other patches do. "
    f'Answer with one JSON object {{"{PATCH_KEY}": "<the rewritten patch as a unified diff>"}}, or '
    f'{{"{PATCH_KEY}": null}} when the two changes cannot be combined.'
)
#: Names the resolver's prompts in the provenance of every patch it writes; it changes whenever they do.
PROMPT_VERSION = text_version(f"{RESOLVER_SYSTEM_PROMPT}\n{RETRY_FEEDBACK}")


@dataclass(frozen=True)
class MergeReport:
    """What came of one candidate on integration head ``onto``; ``config_conflicts`` took the candidate's value.

    ``united_tables`` are the kernel slots the merge filled with a union of both sides' tables: the tested recipe
    loads a table neither branch measured, and the gain below was measured on it. ``replaced_patches`` are the head
    patches the merge took out for a candidate's patch that rewrites them, and the reason names them;
    ``rebased_patches`` the candidate's patches the three-way rebase settled, and ``resolved_patches`` those a model
    rewrote. A skipped candidate carries what the repository's merge found before the skip, and ``lost_to`` says why
    when a conflicting patch lost it.

    A merged candidate carries the gain its merge test was judged to make and the bar it was judged against;
    ``foundation_fix`` says the candidate is a foundation fix, which merges without a gain; a tested one is judged as
    one only when its merge carries no other commit. ``adopts`` names the branch of a lead adoption, whose head
    ``candidate`` is; it is empty for any other candidate. ``members`` are the commits of a bundle, in the order they
    were offered, ``candidate`` the first of them; it is empty for a single candidate.
    """

    candidate: str
    onto: str
    outcome: MergeOutcome
    reason: str
    request_id: str | None = None
    merged_commit: str | None = None
    config_conflicts: tuple[ValueChange, ...] = ()
    united_tables: tuple[UnitedTable, ...] = ()
    replaced_patches: tuple[ReplacedPatch, ...] = ()
    gain_pct: float | None = None
    threshold_pct: float | None = None
    foundation_fix: bool = False
    adopts: str = ""
    rebased_patches: tuple[RebasedPatch, ...] = ()
    resolved_patches: tuple[ResolvedPatch, ...] = ()
    lost_to: ConflictLoss | None = None
    members: tuple[str, ...] = ()

    @property
    def sources(self) -> tuple[str, ...]:
        """The commits the merge is of: a bundle's members, or the candidate alone."""

        return self.members or (self.candidate,)


def _found(report: MergeReport, merge: RepoMerge) -> MergeReport:
    """``report`` with what ``merge`` found where the two sides met: overridden values, united tables and each patch
    the merge rebased, replaced or had a model rewrite."""

    return replace(
        report,
        config_conflicts=merge.config_conflicts,
        united_tables=merge.united_tables,
        replaced_patches=merge.replaced_patches,
        rebased_patches=merge.rebased_patches,
        resolved_patches=merge.resolved_patches,
    )


def _pending(commit: CommittedCommit, head: str) -> MergeReport:
    """The report of ``commit`` about to be tried on ``head``."""

    return MergeReport(commit.commit_id, head, MergeOutcome.PENDING, "", foundation_fix=commit.foundation_fix)


def _naming_adoption(report: MergeReport) -> MergeReport:
    """``report`` with its reason saying it is a lead adoption, when it is one."""

    if not report.adopts:
        return report
    return replace(report, reason=f"{ADOPTING_LEAD.format(report.adopts)}: {report.reason}")


def _naming_bundle(report: MergeReport) -> MergeReport:
    """``report`` with its reason naming a bundle's members, when it is one."""

    if not report.members:
        return report
    return replace(report, reason=f"{BUNDLING.format(', '.join(report.members))}: {report.reason}")


def _naming_replaced(report: MergeReport) -> MergeReport:
    """``report`` with its reason naming each head patch the merge took out and the candidate's patch it took them
    out for: a merged candidate may have dropped another branch's accepted patch."""

    if not report.replaced_patches:
        return report
    swaps = (
        f"took out the head's {swap.component} patch {', '.join(swap.removed)} for the candidate's {swap.by.path}"
        for swap in report.replaced_patches
    )
    return replace(report, reason="; ".join((report.reason, *swaps)))


class PatchUnresolved(Exception):
    """A conflicting patch the resolver got no rewrite of that applies; the message says why."""


class ReplyTruncated(Exception):
    """The resolver's answer stopped at the output token cap; the message names the patch it was about."""


def _rewritten(conflict: PatchConflict, reply: CompletionReply) -> str | None:
    """The patch ``reply`` carries, ``None`` when it carries none. Another answer would not change it when the model
    answered that the patch cannot be combined (:class:`PatchUnresolved`) or ran out of output tokens
    (:class:`ReplyTruncated`)."""

    if reply.stop_reason == STOPPED_AT_MAX_TOKENS:
        raise ReplyTruncated(f"the answer about {conflict.path} stopped after {reply.tokens.output} output tokens")
    answer = extract_last_json_with_key(reply.text, PATCH_KEY)
    if answer is not None and answer[PATCH_KEY] is None:
        raise PatchUnresolved(f"the model answered that {conflict.path} cannot be combined with the patches before it")
    text = None if answer is None else answer[PATCH_KEY]
    return text if isinstance(text, str) and text.strip() else None


@dataclass(frozen=True)
class _Rewrite:
    """A rewrite that applies, and how many answers the model gave until it did."""

    text: str
    attempts: int


def _adding(delta: RecipeDelta, resolved: Sequence[ResolvedPatch]) -> RecipeDelta:
    """``delta`` with each of ``resolved`` added after the patches it adds to that component."""

    changes = []
    for change in delta.components:
        written = tuple(made.patch for made in resolved if made.component == change.component)
        changes.append(replace(change, add_patches=(*change.add_patches, *written)))
    return replace(delta, components=tuple(changes))


@dataclass(frozen=True)
class _Sources:
    """Where the text of a patch of the merge is read: a rewrite this resolution wrote, else the candidate's recipe,
    else the integration head's."""

    candidate: str
    onto: str
    written: dict[str, str] = field(default_factory=dict)


class LlmPatchResolver:
    """Asks a model to rewrite every patch of a merge that does not apply where the merge puts it.

    A rewrite is applied on top of the patches of its component it has to apply on before it is kept, so one that does
    not apply costs no merge test; the toolbox still builds the merged recipe once the merge is tested.
    """

    def __init__(self, completion: Completion, repo: ExperimentRepo, model: str) -> None:
        self._completion = completion
        self._repo = repo
        self._model = model

    async def resolve(self, merge: RepoMerge, candidate: str) -> RepoMerge:
        """``merge`` with every conflicting patch rewritten: its delta adds each rewrite, and ``resolved_patches`` says
        which patch each replaces and how it was written; :class:`PatchUnresolved` when one stays unresolved. Each
        rewrite applies on top of the rewrites before it.

        A call that fails is made again up to :data:`RESOLVER_UNREACHED_RETRIES` times per conflicting patch, and
        then raises :class:`CompletionFailed`: a model that could not be asked is a different loss from a model that
        answered, and the merge log names them apart.
        """

        merged = apply(await self._repo.read_recipe(merge.onto), merge.delta)
        stacks = {pinned.component: pinned for pinned in merged.components}
        sources = _Sources(candidate, merge.onto)
        resolved: list[ResolvedPatch] = []
        for conflict in merge.patch_conflicts:
            stack = stacks[conflict.component]
            rewrite = await self._rewrite(conflict, stack, await self._prompt(conflict, stack, sources))
            patch = await self._repo.store_patch(conflict.component, rewrite.text)
            sources.written[patch.path] = rewrite.text
            stacks[conflict.component] = replace(stack, patches=(*stack.patches, patch))
            resolved.append(
                ResolvedPatch(conflict.component, conflict.path, patch, self._model, PROMPT_VERSION, rewrite.attempts)
            )
        return replace(merge, delta=_adding(merge.delta, resolved), resolved_patches=tuple(resolved))

    async def _rewrite(self, conflict: PatchConflict, stack: ComponentPatches, prompt: str) -> _Rewrite:
        """The model's rewrite of ``conflict`` that applies on top of ``stack``; an answer that gave none is asked again
        with why, up to :data:`RESOLVER_ATTEMPTS` answers in all, and a call that reached no model is made again as
        it was, up to :data:`RESOLVER_UNREACHED_RETRIES` times."""

        asked, error = prompt, NO_PATCH
        attempt, retries = 0, RESOLVER_UNREACHED_RETRIES
        while attempt < RESOLVER_ATTEMPTS:
            try:
                reply = await self._completion(RESOLVER_SYSTEM_PROMPT, asked)
            except CompletionFailed:
                if not retries:
                    raise
                retries -= 1
                continue
            attempt += 1
            text = _rewritten(conflict, reply)
            error = NO_PATCH if text is None else await self._repo.apply_error(stack, text)
            if text is not None and error is None:
                return _Rewrite(text, attempt)
            asked = f"{prompt}\n\n{RETRY_FEEDBACK}{error}"
        raise PatchUnresolved(
            f"no rewrite of {conflict.path} applied in {RESOLVER_ATTEMPTS} attempts, the last: {error}"
        )

    async def _prompt(self, conflict: PatchConflict, stack: ComponentPatches, sources: _Sources) -> str:
        """``stack`` is what the rewritten patch has to apply on: the merge without the patches that conflict."""

        sections = [
            f"Component: {conflict.component}",
            f"Patch {conflict.path} to rewrite:",
            await self._text(conflict.path, sources),
            f"Why it does not apply:\n{conflict.detail}",
            f"The patches of {conflict.component} it has to apply on top of, in order:",
            *[f"--- {patch.path} ---\n{await self._text(patch.path, sources)}" for patch in stack.patches],
        ]
        return "\n\n".join(sections)

    async def _text(self, path: str, sources: _Sources) -> str:
        if path in sources.written:
            return sources.written[path]
        try:
            return await self._repo.patch_text(sources.candidate, path)
        except KeyError:
            return await self._repo.patch_text(sources.onto, path)


#: The verdicts a foundation fix that passed the accuracy gate merges on: a settled measurement, whatever its gain.
FOUNDATION_FIX_VERDICTS = frozenset({Verdict.IMPROVED, Verdict.FLAT, Verdict.REGRESSED})
# A settled verdict refused only for want of a gain; any other refusal (a broken guard, extra failed requests, a pair
# that did not measure the same work) is a defect a foundation fix may not carry onto the integration branch.
GAIN_ONLY_REFUSALS = frozenset({GAIN_BELOW_THRESHOLD, GAIN_NOT_CONFIRMED, *BELOW_THRESHOLD})


def defects_beyond_gain(judgement: Judgement) -> tuple[str, ...]:
    """The reasons ``judgement`` was refused for other than a missing gain, in the order the rule gate gave them."""

    return tuple(reason for reason in judgement.refused_by if reason not in GAIN_ONLY_REFUSALS)


def not_stackable_reason(judgement: Judgement, *, foundation_fix: bool) -> str:
    """Why a merge test judged ``judgement`` keeps its candidate off the integration branch; empty when it may be
    merged once the regression set passes.

    A confirmed gain merges only once it passed the accuracy gate; a merge test judged without its eval does not. A
    foundation fix needs no gain: it may be merged on any settled verdict once it passed the accuracy gate, as long as
    nothing but the missing gain refused it.
    """

    passed = judgement.accuracy is AccuracyVerdict.PASSED
    if foundation_fix and passed and judgement.verdict in FOUNDATION_FIX_VERDICTS:
        defects = defects_beyond_gain(judgement)
        if not defects:
            return ""
        return f"a foundation fix, {judgement.verdict.value} on the integration head, refused by {', '.join(defects)}"
    if judgement.verdict is not Verdict.IMPROVED:
        return _verdict_on_head(judgement)
    if not passed:
        return f"improved on the integration head with its accuracy {judgement.accuracy.value}"
    return ""


def _verdict_on_head(judgement: Judgement) -> str:
    """How a merge test was judged, as the merge log names it."""

    return f"{judgement.verdict.value} {judgement.gain_pct:+.2f}% on the integration head"


class _Skipped(Exception):
    """A merge lost to a conflicting patch; ``reason`` says why."""

    def __init__(self, reason: str, merge: RepoMerge, lost_to: ConflictLoss) -> None:
        super().__init__(reason)
        self.reason = reason
        self.merge = merge
        self.lost_to = lost_to


@dataclass(frozen=True)
class _TestedMerge:
    """A merge test the rule gate judged; ``report`` is still ``PENDING``, ``delta`` is what was tested, and
    ``checked`` says the regression set has passed on it."""

    report: MergeReport
    delta: RecipeDelta
    judgement: Judgement
    checked: bool = False

    @property
    def may_merge(self) -> bool:
        """Whether the judgement lets the merge land once the regression set passes."""

        return not not_stackable_reason(self.judgement, foundation_fix=self.report.foundation_fix)


def _merge_order(tested: _TestedMerge) -> tuple[bool, bool, float]:
    """Sorts the merges of a round that may be merged into the order the round tries to land them in: a lead
    adoption, then a foundation fix, which needs no gain, then by the gain measured on the head, the largest first."""

    return (not tested.report.adopts, not tested.report.foundation_fix, -tested.judgement.gain_pct)


#: What a merge test ends as: a report of its own, or a judged merge the round has still to conclude.
_Tested = MergeReport | _TestedMerge


def _ended_first(running: list[asyncio.Task[_Tested]]) -> list[_Tested]:
    """What the tests at the front of ``running`` that have ended ended as, taken off it; a cancelled one ended as
    nothing."""

    ended = []
    while running and running[0].done():
        task = running.pop(0)
        if not task.cancelled():
            ended.append(task.result())
    return ended


def _ended_mergeable(running: Sequence[asyncio.Task[_Tested]]) -> list[_TestedMerge]:
    """The merges that may be merged among the tests of ``running`` that ended and still wait there for a test started
    before them."""

    ended = [task.result() for task in running if task.done() and not task.cancelled() and not task.exception()]
    return [item for item in ended if isinstance(item, _TestedMerge) and item.may_merge]


@dataclass(frozen=True)
class _Start:
    """A merge test to start: ``pending``'s report, and how the merge it tests is carried onto the head."""

    pending: MergeReport
    merging: Callable[[], Awaitable[RepoMerge]]


@dataclass
class _InRound:
    """A merge the round under way tests: the task testing it and, once the toolbox took its merge test, that test."""

    task: asyncio.Task[_Tested]
    request_id: str = ""


async def _carried(merge: RepoMerge) -> RepoMerge:
    """``merge``, carried already: a bundle's, which the look that started it carried to learn its members."""

    return merge


class _SinglePath:
    """The commits owed a merge test of their own, in the order they were offered: left out of a bundle, or the members
    of a bundle that was not merged. A bundle's verdict answers nothing about any one member, and the blackboard
    records it as each member's last merge, so the integrator keeps what it owes: each is started on its own on
    whatever head is current once a slot is free, however often the head moved meanwhile, unless a merge carried it
    first, and it joins no other bundle until then."""

    def __init__(self) -> None:
        self._waiting: list[str] = []

    def send(self, commits: Sequence[str]) -> None:
        self._waiting.extend(commit for commit in commits if commit not in self._waiting)

    def take(self, free: int, merged: Set[str]) -> tuple[str, ...]:
        """Up to ``free`` of the waiting commits, removed from the wait; those in ``merged`` leave it untested."""

        self._waiting = [commit for commit in self._waiting if commit not in merged]
        taken, self._waiting = self._waiting[:free], self._waiting[free:]
        return tuple(taken)

    def holds(self, commit: str) -> bool:
        return commit in self._waiting


@dataclass(frozen=True)
class MergeRecords:
    """Where the integrator records its rounds: its blackboard handle, which writes as the integrator, and the merge log."""

    blackboard: Blackboard
    merges: DecisionLog


class Integrator:
    """Merges committed specialist commits onto the integration branch; the caller runs one round at a time.

    A cancelled round takes its merge tests back, once it has merged what it held that the regression set had passed
    on; a caller that cancels one then awaits :meth:`abandon`, which takes back the retests the gate asked for too and
    leaves the repository and the blackboard agreeing on the integration head. A caller that still has time for a
    confirm at the end of EXPLORE awaits :meth:`finish_round` before that.
    """

    #: The options the session's server takes, by which a merge is compared with the head's launch; ``None`` in a
    #: session that keeps no option inventory.
    options: OptionInventory | None = None

    def __init__(
        self,
        records: MergeRecords,
        repo: ExperimentRepo,
        checks: SessionChecks,
        resolver: LlmPatchResolver,
        clock: Clock,
    ) -> None:
        self._clock = clock
        self._single_path = _SinglePath()
        self._blackboard = records.blackboard
        self._repo = repo
        self._candidates = Candidates(records.blackboard, repo)
        self._tests = checks.tests
        self._gate = checks.gate
        self._regression = checks.regression
        self._resolver = resolver
        self._decisions = records.merges
        self._recording: asyncio.Future[MergeReport] | None = None
        self._adopted: set[tuple[str, str]] = set()
        self._round: dict[str, _InRound] = {}
        self._round_over = asyncio.Event()
        self._round_over.set()
        self._ended = False

    async def integrate_next(self, width: int, tick: float, leads: Sequence[StrandedLead]) -> tuple[MergeReport, ...]:
        """Test the commits offered on the current head, ``width`` of them at once; ``()`` when none is offered.

        The first of ``leads``, the stranded leads largest first, whose head was not adopted on this head yet takes the
        round's first slot, and an adoption that may be merged is the one the round merges.

        A slot the round has nothing to fill takes a commit committed while it runs, looked for every ``tick`` clock
        seconds, instead of standing idle until the round ends. The head stays where the round found it, so that
        commit is tested on the same head as the rest. At most one merge lands, of one commit or of a bundle: the
        head has moved under the rest, which are offered again on the head it moved to.

        A test that ends waits for the tests the round started before it, and one that may be merged for every test
        of the round, which starts no more meanwhile; the regression set runs on the first of those held as its test
        ends, and on the next where it fails. Of those that may be merged the round merges a lead adoption, else a
        foundation fix, else the one that gained most on the head, the one started first of two that gained the
        same (:func:`_merge_order`), so which commit a round merges follows what each measured on the head rather
        than the gain it made on its own branch or how long it took to measure.

        Once :meth:`finish_round` ended the rounds no test starts, in this round or a later one, and a test it took
        back leaves no report; the round waits for the tests left, those waiting for their confirm, and merges by
        the same order.

        A cancelled round concludes the merges that may be merged in the same order before it takes its tests back,
        but runs no regression set: the first the set has passed on is merged and those after it are superseded,
        while one before it, or with none merged, is logged and warned about as :data:`NOT_CHECKED_AT_CANCEL`.
        """

        if self._ended:
            return ()
        head = await self._repo.head(INTEGRATION_BRANCH)
        adoptions = await self._claim_adoption(leads, head)
        running = [self._begin(self._single(adoption)) for adoption in adoptions]
        started = {adoption.candidate for adoption in adoptions}
        reports: list[MergeReport] = []
        mergeable: list[_TestedMerge] = []
        self._recording = None
        self._round_over.clear()
        try:
            while True:
                free = 0 if mergeable or self._ended else width - len(running) - len(reports)
                starts = await self._to_start(head, free, started)
                # finish_round can run during that look, and it cancels only the tests begun before it.
                for start in () if self._ended else starts:
                    started.update(start.pending.sources)
                    running.append(self._begin(start))
                reports += await self._settled(_ended_first(running), mergeable)
                reports += await (self._checked(mergeable) if running else self._landed(mergeable))
                if not running:
                    return tuple(reports)
                await self._until_one_ends([task for task in running if not task.done()], tick)
        except asyncio.CancelledError:
            mergeable.extend(_ended_mergeable(running))
            await self._landed(mergeable, cancelled=True)
            raise
        finally:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            self._round.clear()
            self._round_over.set()

    def _begin(self, start: _Start) -> asyncio.Task[_Tested]:
        """The task testing ``start``, kept as a merge of the round under way."""

        task = asyncio.create_task(self._test(start))
        self._round[start.pending.candidate] = _InRound(task)
        return task

    async def _claim_adoption(self, leads: Sequence[StrandedLead], head: str) -> tuple[MergeReport, ...]:
        """The adoption of the first of ``leads`` whose head was neither adopted on ``head`` yet nor already tried on it
        as a candidate, marked as adopted now: a second test of the same merge on the same head differs only by noise,
        and noise must not merge it."""

        tried = {
            commit.commit_id
            for commit in await self._blackboard.committed()
            if commit.last_merge is not None and commit.last_merge.integration_head == head
        }
        lead = next(
            (lead for lead in leads if (lead.head_commit, head) not in self._adopted and lead.head_commit not in tried),
            None,
        )
        if lead is None:
            return ()
        self._adopted.add((lead.head_commit, head))
        return (MergeReport(lead.head_commit, head, MergeOutcome.PENDING, "", adopts=lead.branch),)

    async def _until_one_ends(self, running: Sequence[asyncio.Task[_Tested]], tick: float) -> None:
        """Wait until one of ``running`` has ended, or ``tick`` clock seconds have passed, whichever comes first."""

        timer = asyncio.ensure_future(self._clock.sleep(tick))
        try:
            await asyncio.wait([*running, timer], return_when=asyncio.FIRST_COMPLETED)
        finally:
            timer.cancel()

    async def _to_start(self, head: str, free: int, started: Set[str]) -> tuple[_Start, ...]:
        """The merge tests to start now on ``head``, ``free`` at most: first the commits owed a test of their own,
        then those it offers, less the ones this round has already started. On a workload that bundles its merges,
        the offered commits but foundation fixes go into one bundle, when there are enough of them and a slot is left.

        A test records its merge attempt once the toolbox has taken it, which is what stops the blackboard offering it
        again; until then it still reads as offered, so the round remembers what it started rather than racing that
        record.
        """

        if free <= 0:
            return ()
        owed = self._single_path.take(free, await self._merged_commits())
        starts = [self._single(MergeReport(commit, head, MergeOutcome.PENDING, "")) for commit in owed]
        offered = [
            commit
            for commit in await self._candidates.offered_on(head)
            if commit.commit_id not in {*started, *owed} and not self._single_path.holds(commit.commit_id)
        ]
        bundled = [
            commit for commit in self._bundleable(offered) if not await self._candidates.owed_alone(commit.commit_id)
        ]
        if len(bundled) < BUNDLE_MIN_MEMBERS:
            bundled = []
        starts.extend(self._single(_pending(commit, head)) for commit in offered if commit not in bundled)
        if bundled and len(starts) < free:
            starts.extend(await self._bundle(head, bundled))
        return tuple(starts[:free])

    def _bundleable(self, offered: Sequence[CommittedCommit]) -> list[CommittedCommit]:
        """The ``offered`` commits that may go into a bundle: none, on a workload that does not bundle its merges."""

        return []

    async def _bundle(self, head: str, commits: Sequence[CommittedCommit]) -> tuple[_Start, ...]:
        """The merge test of ``commits`` carried onto ``head`` together; none when fewer than
        :data:`BUNDLE_MIN_MEMBERS` of them combine, and those take the single path, as the ones left out do."""

        offered = [commit.commit_id for commit in commits]
        bundle = await self._repo.merge_many(offered, head, await self._foundation_fixes())
        if len(bundle.members) < BUNDLE_MIN_MEMBERS:
            self._single_path.send(offered)
            return ()
        self._single_path.send(bundle.left_out)
        pending = MergeReport(bundle.members[0], head, MergeOutcome.PENDING, "", members=bundle.members)
        return (_Start(pending, partial(_carried, bundle.merge)),)

    def _single(self, pending: MergeReport) -> _Start:
        """The merge test of ``pending``'s candidate alone."""

        return _Start(pending, partial(self._merged, pending.candidate, pending.onto))

    async def _merged(self, candidate: str, onto: str) -> RepoMerge:
        """``candidate`` carried onto ``onto``, every conflicting patch resolved."""

        carried = await self._repo.merge(candidate, onto, await self._foundation_fixes())
        return await self._resolved(carried, candidate)

    async def _settled(self, ended: Sequence[_Tested], mergeable: list[_TestedMerge]) -> list[MergeReport]:
        """What came of the merge tests that ``ended`` with nothing to merge, logged; the judged merges that may be
        merged join ``mergeable`` instead, before anything is awaited, so a round cancelled meanwhile holds them."""

        mergeable.extend(item for item in ended if isinstance(item, _TestedMerge) and item.may_merge)
        reports = []
        for item in ended:
            if isinstance(item, MergeReport):
                reports.append(self._logged_failure(item))
            elif not item.may_merge:
                reports.append(await self._conclude(item, False))
        return reports

    async def _checked(self, mergeable: list[_TestedMerge]) -> list[MergeReport]:
        """Run the regression set on the merges the round holds in ``mergeable``, in the order their tests ended,
        until it has passed on one, which a cancelled round can then still merge; the reports of those that failed."""

        reports = []
        while mergeable and not any(tested.checked for tested in mergeable):
            failed = await self._check(mergeable[0], mergeable)
            if failed is not None:
                reports.append(failed)
        return reports

    async def _check(self, tested: _TestedMerge, mergeable: list[_TestedMerge]) -> MergeReport | None:
        """Run the regression set on ``tested``, one of ``mergeable``, which holds it as checked once the set passed;
        one the set did not run clean on leaves ``mergeable`` and stays pending, and its report, logged, is returned."""

        failed = await self._regression_failure(tested.report, tested.delta)
        at = mergeable.index(tested)
        if failed:
            del mergeable[at]
            return self._logged_failure(replace(tested.report, reason=failed))
        mergeable[at] = replace(tested, checked=True)
        return None

    async def _landed(self, mergeable: list[_TestedMerge], *, cancelled: bool = False) -> list[MergeReport]:
        """What came of ``mergeable``, the round's merges that may be merged, each taken off it as it is concluded,
        in :func:`_merge_order`: the first that keeps the regression set passing is merged and those after it are
        superseded.

        A ``cancelled`` round runs no regression set: it merges the first the set has passed on, and one before it is
        not merged (:data:`NOT_CHECKED_AT_CANCEL`). A merge the round was recording when it was cancelled is the one
        that lands, as :meth:`abandon` waits for."""

        reports: list[MergeReport] = []
        merged = cancelled and self._recording is not None
        while mergeable:
            tested = min(mergeable, key=_merge_order)
            if merged or tested.checked:
                mergeable.remove(tested)
                reports.append(await self._conclude(tested, merged))
                merged = True
            elif cancelled:
                mergeable.remove(tested)
                reports.append(self._not_checked(tested))
            elif (failed := await self._check(tested, mergeable)) is not None:
                reports.append(failed)
        return reports

    def _not_checked(self, tested: _TestedMerge) -> MergeReport:
        """The report, logged and warned about, of a merge that may be merged and is not: the round was cancelled
        before the regression set passed on it."""

        reason = f"{NOT_CHECKED_AT_CANCEL}; judged {_verdict_on_head(tested.judgement)}"
        report = self._logged(replace(tested.report, reason=reason))
        logger.warning("the merge of %s onto %s was %s", report.candidate, report.onto, report.reason)
        return report

    def _logged_failure(self, report: MergeReport) -> MergeReport:
        """``report`` of a merge that failed, logged; a bundle's members are each owed a test of their own. A superseded
        bundle failed nothing, and its members are offered together again on the new head."""

        self._single_path.send(report.members)
        return self._logged(report)

    async def _test(self, start: _Start) -> _Tested:
        """Test the merge ``start`` carries onto its integration head, or skip it."""

        pending = start.pending
        try:
            merge = await start.merging()
            onto = await self._repo.read_recipe(pending.onto)
            if apply(onto, self._spelled_as(onto, merge.delta)).digest() == onto.digest():
                return await self._skip(pending, ALREADY_ON_HEAD, MergeOutcome.ALREADY_ON_HEAD, merge)
            request = integration_test_request(TestKind.TEST, Purpose.INTEGRATION, pending.onto, merge.delta)
            return await self._tests.judged(request, partial(self._judge, merge, pending))
        except RecipeError as exc:
            return await self._skip(pending, f"the merge does not combine: {exc}", MergeOutcome.CONFLICT_SKIPPED)
        except RequestRejected as exc:
            return await self._skip(
                pending, f"the toolbox refused the merge test: {exc}", MergeOutcome.CONFLICT_SKIPPED
            )
        except _Skipped as exc:
            skipped = await self._skip(pending, exc.reason, MergeOutcome.CONFLICT_SKIPPED, exc.merge)
            return replace(skipped, lost_to=exc.lost_to)

    def _spelled_as(self, onto: Recipe, delta: RecipeDelta) -> RecipeDelta:
        """``delta`` with its arguments spelled as ``onto``'s launch spells the same options, by the session's option
        inventory; ``delta`` itself in a session that keeps none."""

        if self.options is None:
            return delta
        args = self.options.spelled_as(delta.config.server_args, onto.launch.server_args)
        return replace(delta, config=replace(delta.config, server_args=args))

    async def _merged_commits(self) -> frozenset[str]:
        """The committed commits a merge onto the integration branch carried."""

        return frozenset(commit.commit_id for commit in await self._blackboard.committed() if commit.merged_into)

    async def _foundation_fixes(self) -> frozenset[str]:
        """The foundation fixes merged onto the integration branch, as the blackboard records them: no later merge may
        replace a patch they brought, which other branches build on."""

        committed = await self._blackboard.committed()
        return frozenset(
            commit.commit_id for commit in committed if commit.foundation_fix and commit.merged_into is not None
        )

    async def _judge(self, merge: RepoMerge, pending: MergeReport, request_id: str) -> _Tested:
        self._round[pending.candidate].request_id = request_id
        # Noted before the attempt is recorded: a look that reads the attempt must find it is this run's.
        self._candidates.record_started(request_id)
        attempt = MergeAttempt(
            merge.carried, merge.onto, request_id, resolved_patches=merge.resolved_patches, made_for=pending.sources
        )
        await self._blackboard.record_merge_attempt(attempt)
        tested = replace(
            _found(pending, merge),
            request_id=request_id,
            foundation_fix=pending.foundation_fix and merge.carried == (pending.candidate,),
        )
        try:
            judgement = await self._gate.compare(request_id)
        except NotMeasured as exc:
            await self._candidates.record_unmeasured(merge.carried, request_id)
            return replace(tested, reason=f"the merge test failed: {exc}")
        return _TestedMerge(tested, merge.delta, judgement)

    async def _resolved(self, merge: RepoMerge, candidate: str) -> RepoMerge:
        """The merge to test; raises :class:`_Skipped` when a conflicting patch stays unresolved."""

        if merge.clean:
            return merge
        conflicts = "; ".join(f"{conflict.path}: {conflict.detail}" for conflict in merge.patch_conflicts)
        try:
            return await self._resolver.resolve(merge, candidate)
        except CompletionFailed as exc:
            raise _Skipped(f"{RESOLVER_UNREACHED}: {conflicts}: {exc}", merge, ConflictLoss.RESOLVER_UNREACHED) from exc
        except ReplyTruncated as exc:
            raise _Skipped(f"{CONFLICT_TRUNCATED}: {conflicts}: {exc}", merge, ConflictLoss.TRUNCATED) from exc
        except (BlobError, PatchUnresolved) as exc:
            raise _Skipped(f"{CONFLICT_UNRESOLVED}: {conflicts}: {exc}", merge, ConflictLoss.UNRESOLVED) from exc

    async def _skip(
        self, pending: MergeReport, reason: str, outcome: MergeOutcome, merge: RepoMerge | None = None
    ) -> MergeReport:
        """A skipped candidate's report. ``merge`` is what the repository carried before the skip, if it got that far.
        What it found is recorded even where nothing was tested: a candidate whose every tuned row the head already had
        reads as already on the head, which is true of the slot and says nothing about the rows it cost, and a merge
        lost to a conflicting patch still names the patches the rebase settled. The blackboard's record of a skipped lead
        adoption says it is one."""

        report = replace(pending, outcome=outcome, reason=reason)
        skipped = _naming_adoption(report).reason
        attempt = MergeAttempt(pending.sources, pending.onto, skipped_reason=skipped, skipped_outcome=outcome)
        await self._blackboard.record_merge_attempt(attempt)
        return report if merge is None else _found(report, merge)

    def _logged(self, report: MergeReport) -> MergeReport:
        """``report`` as the merge log names it, recorded there."""

        named = _naming_replaced(_naming_bundle(_naming_adoption(report)))
        self._decisions.record(_decision(named))
        return named

    async def _conclude(self, tested: _TestedMerge, superseded: bool) -> MergeReport:
        """A superseded candidate gets no integration judgement: it stays pending and is tried on the new head. Any
        other candidate that may be merged is merged; the regression set has passed on the merge by then
        (:meth:`_check`). The report is logged."""

        report, judgement = tested.report, tested.judgement
        reason = not_stackable_reason(judgement, foundation_fix=report.foundation_fix)
        if reason:
            await self._blackboard.write_judgement(
                JudgementWrite(str(report.request_id), judgement, Conclusion.NOT_STACKABLE)
            )
            reason += await self._no_longer_offered(report.sources)
            return self._logged_failure(replace(report, outcome=MergeOutcome.NOT_STACKABLE, reason=reason))
        if superseded:
            self._candidates.record_superseded(str(report.request_id))
            return self._logged(replace(report, reason=SUPERSEDED))
        self._recording = asyncio.ensure_future(self._record_merge(report, tested.delta, judgement))
        return await asyncio.shield(self._recording)

    async def _no_longer_offered(self, sources: Sequence[str]) -> str:
        """The end of a not-stackable merge's reason that names those of ``sources`` it took to the cap, if any."""

        capped = [
            commit.commit_id
            for commit in await self._blackboard.committed()
            if commit.commit_id in sources and no_longer_offered(commit)
        ]
        return f"; {NOT_OFFERED_AGAIN}: {', '.join(capped)}" if capped else ""

    async def _regression_failure(self, report: MergeReport, delta: RecipeDelta) -> str:
        outcome = await self._regression.check(report.onto, delta, sources=report.sources)
        return "" if outcome.passed else f"the regression set failed: {outcome.reason}"

    async def _record_merge(self, tested: MergeReport, delta: RecipeDelta, judgement: Judgement) -> MergeReport:
        """Commit the merge, record it on the blackboard and in the merge log; runs shielded, so a cancelled merge
        never moves only one of the repository and the records.

        A commit whose judgement could not be written is rewound: the blackboard would not know the commit the
        integration head is at.
        """

        merged = await self._repo.commit_integration(tested.onto, delta, tested.sources)
        written = False
        try:
            digest = (await self._repo.read_recipe(merged)).digest()
            await self._blackboard.write_judgement(
                JudgementWrite(str(tested.request_id), judgement, Conclusion.MERGED, merged, digest)
            )
            written = True
        finally:
            if not written:
                await self._repo.rewind(INTEGRATION_BRANCH, merged, tested.onto)
        reason = _verdict_on_head(judgement)
        if tested.foundation_fix:
            reason = f"a foundation fix, {reason}"
        return self._logged(
            replace(
                tested,
                outcome=MergeOutcome.MERGED,
                reason=reason,
                merged_commit=merged,
                gain_pct=judgement.gain_pct,
                threshold_pct=judgement.threshold_pct,
            )
        )

    async def replay_champion(
        self, champion: PreparedReplay, root: str, anchored: Awaitable[object]
    ) -> ChampionOutcome:
        """Put the Recipe KB's ``champion`` on the integration branch at ``root``; what came of it, with the commit
        EXPLORE opens on.

        The replay is submitted at once and judged, by the rule every candidate is judged by, once ``anchored`` -- the
        anchoring of ``root``'s baseline -- has ended, so EXPLORE opens on it only where it improved on that baseline,
        and every later gain is still measured from ``root``. Its confirm is asked for together with it where the rule
        gate spends one ahead (:meth:`~hyperloom.contracts.gate.SessionGate.request_confirm`), and taken
        back once the judgement did not need it. It is no specialist's commit: nothing offered it, so no merge attempt
        records it, and the regression set it would run is empty before EXPLORE. A champion whose recipe ``root``
        carries already, whose test did not measure, that the toolbox refuses or that the rule gate does not stack
        leaves the head at ``root``: the session explores from the baseline it anchored rather than ending before
        EXPLORE for a commit nothing of it needs.
        """

        replay = champion.on(await self._repo.read_recipe(root), root)
        if replay is None:
            kept = self._record_champion(root, champion.canonical_id, ALREADY_ON_HEAD)
            return ChampionOutcome(kept, True, ALREADY_ON_HEAD)
        request = integration_test_request(TestKind.TEST, Purpose.INTEGRATION, root, replay.delta)
        try:
            return await self._tests.judged(request, partial(self._stack_champion, replay, anchored))
        except RequestRejected as exc:
            reason = f"the toolbox refused the replay: {exc.reason}"
            return ChampionOutcome(self._record_champion(root, champion.canonical_id, reason), False, reason, ran=False)

    async def _stack_champion(
        self, replay: WarmReplay, anchored: Awaitable[object], request_id: str
    ) -> ChampionOutcome:
        confirm = await self._gate.request_confirm(request_id)
        try:
            return await self._judge_champion(replay, anchored, request_id)
        finally:
            if confirm:
                await asyncio.shield(self._tests.withdraw(confirm))

    async def _judge_champion(
        self, replay: WarmReplay, anchored: Awaitable[object], request_id: str
    ) -> ChampionOutcome:
        root = replay.parent_commit
        name = replay.canonical_id
        await asyncio.shield(anchored)
        try:
            judgement = await self._gate.compare(request_id)
        except NotMeasured as exc:
            reason = f"the replay did not measure: {exc}"
            return ChampionOutcome(
                self._record_champion(root, name, reason, request_id=request_id), False, reason, False
            )
        reason = not_stackable_reason(judgement, foundation_fix=False)
        if reason:
            await self._blackboard.write_judgement(JudgementWrite(request_id, judgement, Conclusion.NOT_STACKABLE))
            return ChampionOutcome(self._record_champion(root, name, reason, request_id=request_id), False, reason)
        recipe = apply(await self._repo.read_recipe(root), replay.delta)
        landed = await self._repo.commit(INTEGRATION_BRANCH, root, recipe, f"replay the Recipe KB champion {name}")
        await self._blackboard.write_judgement(
            JudgementWrite(request_id, judgement, Conclusion.MERGED, landed, recipe.digest())
        )
        verdict = _verdict_on_head(judgement)
        return ChampionOutcome(
            self._record_champion(root, name, verdict, request_id=request_id, landed=landed), True, verdict
        )

    def _record_champion(
        self, onto: str, canonical_id: str, reason: str, *, request_id: str = "", landed: str = ""
    ) -> str:
        """Record what came of the champion in the merge log; the head it leaves the integration branch at."""

        detail = {"champion": canonical_id, "onto": onto, "request_id": request_id, "merged_commit": landed}
        self._decisions.record(Decision(DecisionKind.MERGE, reason, INTEGRATION_BRANCH, detail))
        return landed or onto

    async def finish_round(self) -> None:
        """End the rounds, as EXPLORE ends, and return once the round under way is over.

        No merge test starts from now on. The round takes back each merge test the gate has not asked a confirm for,
        as a cancelled round does, and goes on with those waiting for their confirm: their gain was measured once
        already, and the integration head FINAL reads lacks it unless they end. The caller bounds this wait, longer once
        no merge test is left (:meth:`withdraw_unfinished`), and cancels the round and awaits :meth:`abandon` after it
        either way.
        """

        self._ended = True
        retested = {record.request.retest_of for record in (await self._blackboard.snapshot()).records}
        for merge in self._round.values():
            if merge.request_id not in retested:
                merge.task.cancel()
        await self._round_over.wait()

    def unfinished(self) -> tuple[str, ...]:
        """The candidates whose merge tests the round under way has not ended."""

        return tuple(candidate for candidate, merge in self._round.items() if not merge.task.done())

    async def withdraw_unfinished(self) -> bool:
        """Whether the round under way holds a merge that may be merged; if so its merge tests still running are
        taken back, confirms included, and the round goes on to conclude what it holds. Otherwise nothing changes."""

        tasks = [merge.task for merge in self._round.values()]
        if not _ended_mergeable(tasks):
            return False
        left = {merge.request_id for merge in self._round.values() if not merge.task.done()}
        # Cancelled first: a task that saw its confirm withdrawn would record the merge test as failed.
        for task in tasks:
            task.cancel()
        for record in (await self._blackboard.snapshot()).records:
            if record.request.retest_of in left:
                await self._tests.withdraw(record.request_id)
        return True

    async def abandon(self) -> None:
        """After the round was cancelled: take back every integration test still running, the gate's retests
        included, and finish recording a merge already committed."""

        await self._tests.withdraw_integration(EXPLORATION_ENDED)
        if self._recording is not None:
            await self._recording


class BundlingIntegrator(Integrator):
    """The integrator of a workload that bundles its merges: every commit offered but a foundation fix, which merges
    without the gain a bundle is judged on, may go into a bundle."""

    def _bundleable(self, offered: Sequence[CommittedCommit]) -> list[CommittedCommit]:
        return [commit for commit in offered if not commit.foundation_fix]


def _decision(report: MergeReport) -> Decision:
    detail: dict[str, object] = {
        "candidate": report.candidate,
        "members": list(report.members),
        "onto": report.onto,
        "outcome": report.outcome.value,
        "request_id": report.request_id,
        "merged_commit": report.merged_commit,
        "foundation_fix": report.foundation_fix,
        "adopts": report.adopts,
        "gain_pct": report.gain_pct,
        "threshold_pct": report.threshold_pct,
        "lost_to": None if report.lost_to is None else report.lost_to.value,
        "config_conflicts": [
            {"name": change.name, "before": change.before, "after": change.after} for change in report.config_conflicts
        ],
        "replaced_patches": [
            {"component": swap.component, "removed": list(swap.removed), "by": swap.by.path}
            for swap in report.replaced_patches
        ],
        "rebased_patches": [
            {"component": rebased.component, "path": rebased.path} for rebased in report.rebased_patches
        ],
        "resolved_patches": [
            {
                "component": written.component,
                "replaces": written.replaces,
                "patch": written.patch.path,
                "attempts": written.attempts,
            }
            for written in report.resolved_patches
        ],
        "united_tables": [
            {
                "kind": united.table.kind.value,
                "target": united.table.target,
                "theirs": united.theirs.sha256,
                "ours": united.ours.sha256,
                "table": united.table.sha256,
                "kept_head_shapes": [dict(shape) for shape in united.kept_head_shapes],
            }
            for united in report.united_tables
        ],
    }
    return Decision(DecisionKind.MERGE, report.reason, INTEGRATION_BRANCH, detail)


__all__ = [
    "ADOPTING_LEAD",
    "BUNDLE_MIN_MEMBERS",
    "BUNDLING",
    "BundlingIntegrator",
    "CONFLICT_TRUNCATED",
    "CONFLICT_UNRESOLVED",
    "FOUNDATION_FIX_VERDICTS",
    "GAIN_ONLY_REFUSALS",
    "NOT_CHECKED_AT_CANCEL",
    "NOT_OFFERED_AGAIN",
    "RESOLVER_ATTEMPTS",
    "RESOLVER_UNREACHED",
    "RESOLVER_UNREACHED_RETRIES",
    "ConflictLoss",
    "Integrator",
    "LlmPatchResolver",
    "MergeRecords",
    "MergeReport",
    "NO_PATCH",
    "PROMPT_VERSION",
    "PatchUnresolved",
    "ReplyTruncated",
    "defects_beyond_gain",
    "not_stackable_reason",
]
