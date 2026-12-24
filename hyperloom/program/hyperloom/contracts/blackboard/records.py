# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The objects the blackboard defines: claims, test records, lineage, and what its queries return."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom_common.timeutil import SECONDS_PER_HOUR
from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.contracts.recipe import KernelArtifact, RecipeDelta
from hyperloom.contracts.llm_prices import TokenCounts
from hyperloom.contracts.repo import ResolvedPatch
from hyperloom.contracts.blackboard.exhausted import Exhausted
from hyperloom.contracts.branch_log import BranchLogEntry
from hyperloom.contracts.intent import Intent, IntentLayer
from hyperloom.contracts.judgement import Judgement, Verdict
from hyperloom.contracts.measurement import SandboxFacts, TestKind, TestRequest, TestResult, Validity
from hyperloom.contracts.blackboard.vocab import (
    BranchDriver,
    BuildOutcome,
    ClaimStatus,
    CommitOrigin,
    Conclusion,
    DedupStatus,
    GAVE_UP_AFTER_CRASHES,
    StopCause,
    split_stop_reason,
    FrontierBasis,
    InboxKind,
    LearningKind,
    LeaseEndReason,
    LeaseKind,
    LineageKind,
    MergeOutcome,
    QuarantineAction,
    Role,
    UnfinishedReason,
    UsageSource,
)

CLAIM_TOKEN_LENGTH = 24
MAX_OP_SHARES = 50
#: How many leading characters of a commit id a one-line summary names it by.
SHORT_COMMIT = 8
WHOLE_PCT = 100.0
#: The facts of a node's measurement environment that change what a test there measures.
ENVIRONMENT_FIELDS = ("image_digest", "gpu_model", "power_cap_w", "partition_mode")


@dataclass(frozen=True)
class Writer:
    """The identity a blackboard handle writes as; a specialist runtime writes for its own ``branch``."""

    role: Role
    name: str
    branch: str = ""


@dataclass(frozen=True)
class ClaimKey:
    """The same intent on the same state: ``parent_commit`` is the state."""

    parent_commit: str
    intent_fingerprint: str

    @property
    def token(self) -> str:
        """A file-name-safe name of the key."""

        joined = f"{self.parent_commit}\x00{self.intent_fingerprint}"
        return hashlib.sha256(joined.encode()).hexdigest()[:CLAIM_TOKEN_LENGTH]


@dataclass(frozen=True)
class Claim:
    """A lease on a key, held by a branch so a restarted specialist keeps it; times are Unix seconds. Once
    ``request_id`` names the test that carries it, its status is that test's, whatever ``status`` and ``expires_at``
    store."""

    key: ClaimKey
    holder: str
    intent: Intent
    action_fingerprint: str
    ttl_seconds: float
    acquired_at: float
    heartbeat_at: float
    expires_at: float
    status: ClaimStatus
    request_id: str | None = None
    generation: int = 0


@dataclass(frozen=True)
class RetractionRef:
    """What a landed retraction undoes: an autonomous agent's change of its ``iteration``, kept as its keep ``keep``,
    which its finding ``finding`` found invalid, and the commit ``retracted_commit`` that change landed in."""

    iteration: int
    keep: int
    finding: str
    retracted_commit: str

    def __str__(self) -> str:
        return f"{self.retracted_commit}, the agent's iteration {self.iteration} (its keep {self.keep}), found invalid by {self.finding}"


@dataclass(frozen=True)
class JudgementWrite:
    """A judgement as written and stored: the rule gate's or the integrator's, on one request.

    A judgement that makes ``commit_id`` may name ``recipe_digest``, the ``Recipe.digest()`` of the recipe the experiment
    repository stores for it; ``retracts`` names what a retraction undoes, on a ``COMMITTED`` judgement only."""

    request_id: str
    judgement: Judgement
    conclusion: Conclusion
    commit_id: str | None = None
    recipe_digest: str | None = None
    retracts: RetractionRef | None = None


@dataclass(frozen=True)
class TestRecord:
    """Everything known about one test: request, result, judgement, conclusion and commit; ``retracts``, what a
    retraction the gate landed undoes, ``None`` for every other test."""

    __test__ = False

    request: TestRequest
    result: TestResult | None = None
    judgement: Judgement | None = None
    conclusion: Conclusion | None = None
    commit_id: str | None = None
    requested_at: float = 0.0
    measured_at: float | None = None
    judged_at: float | None = None
    withdrawn_at: float | None = None
    withdrawal_reason: str = ""
    retracts: RetractionRef | None = None

    @property
    def request_id(self) -> str:
        return self.request.request_id

    @property
    def landed_retraction(self) -> bool:
        """Whether the test is a retraction the gate landed: a commit that undoes a change its own agent found invalid,
        slower by construction, so no reader may count it as a gain, a worked change or progress."""

        return self.retracts is not None

    @property
    def in_flight(self) -> bool:
        """Requested, and neither measured nor withdrawn yet."""

        return self.result is None and self.withdrawn_at is None

    @property
    def measured(self) -> bool:
        """Its result measured the candidate, a failure of the candidate included; a failed measurement did not, nor
        a result the rule gate could not re-verify."""

        return (
            self.result is not None
            and self.result.validity is not Validity.MEASUREMENT_FAILED
            and self.conclusion is not Conclusion.UNVERIFIED
        )

    @property
    def judged(self) -> bool:
        """A test the gate judged after measuring it: what a branch's stall count counts."""

        return self.request.kind is TestKind.TEST and self.measured and self.judged_at is not None


@dataclass(frozen=True)
class Withdrawal:
    """The toolbox taking back a test it will not measure, such as the queued and running tests of a stopped branch."""

    request_id: str
    reason: str


@dataclass(frozen=True)
class DedupAnswer:
    """Whether an intent on a state is free; ``records`` are this state's, ``elsewhere`` only for reference.

    ``TESTED``: the same action was measured on this state. ``IN_PROGRESS``: ``claim`` holds the key, or another claim
    on this state carries the same action. ``SUSPECTED``: the same intent was measured here through another action.
    ``TESTING_ELSEWHERE``: another branch holds ``claim`` on the same intent, or has ``records`` of it in flight, on
    another state; a replay is never refused for it, as it tests a known change on the caller's own head. It is also the
    answer while another branch has an explore of the same action in flight on this state, under whatever intent.
    """

    key: ClaimKey
    action_fingerprint: str
    status: DedupStatus
    claim: Claim | None = None
    records: tuple[TestRecord, ...] = ()
    elsewhere: tuple[TestRecord, ...] = ()


@dataclass(frozen=True)
class MergeAttempt:
    """The integrator merging source commits onto the integration head; without a test it was skipped untested, as
    ``skipped_outcome`` says: it conflicted, or its change is already on the head. ``resolved_patches`` are the patches
    a model wrote for the merge in place of conflicting ones, so the recipe they reach can say where they came from; a
    merge skipped untested carries none.

    ``made_for`` are the source commits the merge was made for, the one candidate or a bundle's members, and all of them
    unless it is given. The others are commits never merged that one of those is built on, which the merge carries."""

    source_commits: tuple[str, ...]
    integration_head: str
    request_id: str | None = None
    skipped_reason: str = ""
    skipped_outcome: MergeOutcome = MergeOutcome.CONFLICT_SKIPPED
    resolved_patches: tuple[ResolvedPatch, ...] = ()
    made_for: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "made_for", self.made_for or self.source_commits)


@dataclass(frozen=True)
class LineageEvent:
    """A branch starting (``from_commit``), splitting off ``from_branch`` with fix ``commit_id``, re-rooted onto
    ``commit_id``, held on probation, or stopping.

    ``ROOT`` records the baseline commit ``commit_id`` the integration branch starts from, and may name the digest of
    its recipe (``Recipe.digest()``); a judgement names the recipe digest of every other commit. The ``OPEN`` of a
    repair branch names in ``repairs`` the test whose blocked gain it was opened to repair. Only an ``OPEN`` names a
    ``driver`` other than the specialist: an autonomous branch's, written before its agent starts, so a branch whose
    start fails is known for one too. Only an ``OPEN`` names the ``focus`` the scheduler briefed the branch on, empty
    when it named none.

    ``REROOT`` moves a running branch's head from ``from_commit`` onto ``commit_id``, an integration commit; the
    branch's runtime records it for its own branch once it has moved the branch in the repository. From then on only a
    commit built on the branch's head moves it, so one measured on the old head that lands later does not take the
    branch back.

    ``PROBATION`` gives a running branch that stalled past the stop bar ``tests`` more judged tests before the judge
    may stop it; ``commit_id`` names the commit its stall counts from, empty when the branch has none. The scheduler
    records it once a stall, when the stall evidence draws the branch, so what a stalled branch does next is known for
    the branches it would have stopped.
    """

    kind: LineageKind
    branch: str
    commit_id: str = ""
    from_commit: str = ""
    from_branch: str = ""
    reason: str = ""
    recipe_digest: str | None = None
    repairs: str = ""
    driver: BranchDriver = BranchDriver.SPECIALIST
    tests: int = 0
    focus: str = ""


@dataclass(frozen=True)
class BaselineRecord:
    """The PRELUDE baseline the rule gate measured, per metric; every recorded value is anchored to it.

    ``request_ids`` are the root tests it anchored on. A record an older session wrote with a ``short_prompt_floor``
    reads as one without it.
    """

    root_commit: str
    values: Mapping[str, float]
    dispersion_pct: Mapping[str, float]
    threshold_pct: Mapping[str, float]
    request_ids: tuple[str, ...]

    @property
    def bar_pct(self) -> float | None:
        """The smallest gain the rule gate keeps on any metric; ``None`` without a threshold."""

        return min(self.threshold_pct.values(), default=None)


@dataclass(frozen=True)
class RegressionCase:
    """A correctness fix's reproduction case; it applies to every descendant of ``fix_commit``."""

    case_ref: str
    fix_commit: str
    request_id: str


@dataclass(frozen=True)
class QuarantineEvent:
    """A node, or some of its GPUs, taken out of or returned to service by the toolbox."""

    node: str
    action: QuarantineAction
    reason: str
    gpu_ids: tuple[int, ...] = ()
    request_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class LeaseStart:
    """Cards the toolbox granted outside the tests at ``started_at``, charged to ``branch_id``: the holder's own branch,
    or the branch that submitted a tool's job. ``holder`` is a branch id or ``tool:<job id>``, and a tool's job names
    its ``tool``. A local lease's cards are its ``gpu_ids``; a lease of a sandbox elsewhere is one ``sandbox_id`` of ``cards`` cards."""

    lease_id: str
    holder: str
    branch_id: str
    kind: LeaseKind
    cards: int
    started_at: float
    tool: str = ""
    gpu_ids: tuple[int, ...] = ()
    sandbox_id: str = ""

    @property
    def card_ids(self) -> tuple[int, ...]:
        """Its cards: the local GPU ids, or a sandbox lease's cards numbered from 0."""

        return self.gpu_ids or tuple(range(self.cards))


@dataclass(frozen=True)
class LeaseEnd:
    """Cards of a lease back in the pool at ``ended_at``: its ``gpu_ids``, or with none every card still out."""

    lease_id: str
    ended_at: float
    end_reason: LeaseEndReason
    gpu_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class CardHold:
    """A lease as the blackboard folds its start and ends: when each of its cards went back, by card, and why the last one
    did, ``None`` while a card is still out."""

    start: LeaseStart
    returned: Mapping[int, float] = field(default_factory=dict)
    end_reason: LeaseEndReason | None = None

    @property
    def closed(self) -> bool:
        return all(card in self.returned for card in self.start.card_ids)

    def card_seconds(self, at: float) -> float:
        """The card time it held by ``at``: each card from the grant to its return, a card still out up to ``at``."""

        started = self.start.started_at
        return sum(max(0.0, min(self.returned.get(card, at), at) - started) for card in self.start.card_ids)


@dataclass(frozen=True)
class ToolResultPointer:
    """Where an asynchronous tool's result is; the result itself never enters the blackboard.

    The one exception is ``op_shares``, which a trace digest fills with each op's ``percent_of_total`` on
    ``commit_id``, at most :data:`MAX_OP_SHARES` of them, so the Amdahl ceiling of a claim can be read on that commit.
    ``profile_request_id`` names the profile test whose trace was analysed, when it came from one.
    """

    branch: str
    job_id: str
    location: str
    summary: str
    commit_id: str = ""
    profile_request_id: str = ""
    op_shares: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.op_shares) > MAX_OP_SHARES:
            raise ValueError(f"a pointer carries at most {MAX_OP_SHARES} op shares, not {len(self.op_shares)}")
        if self.op_shares and not self.commit_id:
            raise ValueError("op shares need the commit they were profiled on")


@dataclass(frozen=True)
class BuildNotice:
    """A build the test ``request_id`` waits on, by its ``key`` and ``component``, became ready, or failed for the
    infrastructure and is retried; ``detail`` says why it failed. The toolbox sends one for each request waiting on the
    build. A build that fails for the candidate sends none: its request ends with a result."""

    request_id: str
    key: str
    component: str
    state: BuildOutcome
    detail: str = ""


def amdahl_ceiling_pct(share_pct: float) -> float:
    """The most, in percent, that speeding up a region worth ``share_pct`` of the time can gain: the region made free."""

    return math.inf if share_pct >= WHOLE_PCT else WHOLE_PCT * share_pct / (WHOLE_PCT - share_pct)


@dataclass(frozen=True)
class OpShares:
    """The latest op shares on one commit, with the tool job and the profile test they came from."""

    commit_id: str
    job_id: str
    profile_request_id: str
    shares: Mapping[str, float]

    def largest(self, count: int) -> tuple[tuple[str, float], ...]:
        return tuple(sorted(self.shares.items(), key=lambda item: (-item[1], item[0]))[:count])


@dataclass(frozen=True)
class InboxItem:
    """A pointer pushed to a branch: a request id, a tool job id, or a lineage entry id."""

    kind: InboxKind
    branch: str
    pointer: str
    summary: str
    at: float


@dataclass(frozen=True)
class InboxPage:
    """New items, and the cursor to poll from next; the cursor is opaque."""

    items: tuple[InboxItem, ...]
    cursor: str


@dataclass(frozen=True)
class BranchLogRecord:
    entry_id: str
    at: float
    entry: BranchLogEntry


#: How a lesson of the RSI lesson pool, a learning a past session left, is named where a learning refers to one.
LESSON_ID = re.compile(r"lsn-[0-9a-f]{12}")


def is_lesson_id(value: str | None) -> bool:
    """Whether ``value`` names a past session's lesson in the RSI lesson pool rather than an entry of this blackboard."""

    return value is not None and LESSON_ID.fullmatch(value) is not None


@dataclass(frozen=True)
class Learning:
    """What a specialist learnt, in its own words, for the next decision of any branch, now or in a later session.

    ``target``, ``mechanism`` and ``layer`` name the direction it is about, when it is about one; ``request_ids`` the
    tests behind it. ``supersedes`` names what it replaces: an earlier learning of the same branch, or a past session's
    lesson (:data:`LESSON_ID`) it revises. ``retires`` names a past session's lesson it shows wrong or outdated here,
    ``content`` saying why. Either on a past session's lesson cites at least one of this session's tests. The conditions
    it holds under are the session's, which the blackboard knows; the specialist does not repeat them.
    """

    branch: str
    kind: LearningKind
    content: str
    target: str = ""
    mechanism: str = ""
    layer: IntentLayer | None = None
    request_ids: tuple[str, ...] = ()
    supersedes: str | None = None
    retires: str | None = None


@dataclass(frozen=True)
class LearningRecord:
    entry_id: str
    at: float
    learning: Learning


@dataclass(frozen=True)
class AgentManifestRecord:
    """The manifest of the third-party agent that drives the autonomous ``branch``, as its runtime recorded it once
    the agent's preflight passed, ``at``; the blackboard drops every credential from it before it keeps it."""

    branch: str
    manifest: Mapping[str, object]
    at: float = 0.0


@dataclass(frozen=True)
class LlmUsage:
    """What one LLM launch or call used: ``branch`` is the branch whose specialist spent it, empty for the scheduler's
    own judge or resolver; ``tokens`` are its tokens by how they are billed; ``cost_usd`` is what they
    cost, ``None`` for a model the price sheet does not list; ``launch`` names the CLI session it came from, to trace
    it back."""

    branch: str
    source: UsageSource
    cost_usd: float | None
    tokens: TokenCounts = TokenCounts()
    launch: str = ""

    def __post_init__(self) -> None:
        if self.cost_usd is not None and (not math.isfinite(self.cost_usd) or self.cost_usd < 0):
            raise ValueError(f"an LLM cost is a finite amount of dollars, at least 0, not {self.cost_usd!r}")


def priced_usd(usages: Iterable[LlmUsage]) -> float:
    """What ``usages`` cost; an unpriced model's usage adds its tokens to the record but nothing to the dollars."""

    return sum(usage.cost_usd for usage in usages if usage.cost_usd is not None)


@dataclass(frozen=True)
class LlmUsageRecord:
    entry_id: str
    at: float
    usage: LlmUsage


@dataclass(frozen=True)
class FrontierScore:
    """Expected gain over the PRELUDE baseline from one more unit of budget, its parts, and what it rests on.

    ``scorer`` names the scorer whose estimate it took, by the label that carries its version; empty in a score from
    before scorers were named.
    """

    expected_gain_pct: float
    components: Mapping[str, float] = field(default_factory=dict)
    basis: FrontierBasis | None = None
    scorer: str = ""


@dataclass(frozen=True)
class PendingCandidate:
    """A measured explore that beats its branch's head by at least the gate's bar while its confirm is queued or running.

    ``metric`` is the one the gate's bar is on; ``value`` is the explore's, read as the gate reads it, the mean over its
    measure-phase rounds at the session's concurrency; ``gain_over_head_pct`` is over the head's recorded value.
    """

    request_id: str
    confirm_request_id: str
    parent_commit: str
    metric: str
    value: float
    gain_over_head_pct: float


@dataclass(frozen=True)
class BranchProgress:
    """One branch at a glance; ``frontier`` is filled by a scoring progress query, such as the RSI's frontier scoring.

    ``judged_since_commit`` counts the branch's tests judged since its last commit (since it opened, before any),
    ``llm_usd`` what its specialist's LLM cost, ``pending`` its candidates waiting for their confirm, and
    ``held_card_seconds`` the card time the leases charged to it held outside the tests, an open one up to the reading.
    """

    branch: str
    running: bool
    start_commit: str
    head_commit: str
    tests: int
    commits: int
    gpu_seconds: float
    head_value: Mapping[str, float]
    frontier: FrontierScore | None = None
    judged_since_commit: int = 0
    llm_usd: float = 0.0
    pending: tuple[PendingCandidate, ...] = ()
    held_card_seconds: float = 0.0


@dataclass(frozen=True)
class CommitNode:
    """A commit of the experiment repository; a merge also names the source commits it brought in.

    ``recipe_digest`` is the digest of the recipe the repository stores for the commit, when its writer named it.
    """

    commit_id: str
    parent_commit: str
    branch: str
    origin: CommitOrigin
    request_id: str | None = None
    merged_from: tuple[str, ...] = ()
    at: float = 0.0
    recipe_digest: str | None = None


@dataclass(frozen=True)
class Probation:
    """A stalled branch held from ``at`` for ``tests`` more judged tests, its stall counted from ``since_commit``."""

    at: float
    tests: int
    since_commit: str = ""


@dataclass(frozen=True)
class BranchNode:
    """A branch of the tree; ``probations`` are the stalls it was held through, in the order they began, and
    ``focus`` the one its ``OPEN`` names."""

    branch: str
    origin: LineageKind
    start_commit: str
    head_commit: str
    from_branch: str = ""
    stop_reason: str | None = None
    opened_at: float = 0.0
    stopped_at: float | None = None
    repairs: str = ""
    driver: BranchDriver = BranchDriver.SPECIALIST
    probations: tuple[Probation, ...] = ()
    focus: str = ""

    @property
    def crashed_out(self) -> bool:
        """Whether the branch stopped because its specialist gave up after its process crashed again and again."""

        cause, said = split_stop_reason(self.stop_reason or "")
        return cause == StopCause.GAVE_UP and said.startswith(f"{GAVE_UP_AFTER_CRASHES} ")


@dataclass(frozen=True)
class LineageView:
    """The branch tree: every commit and every branch."""

    commits: tuple[CommitNode, ...]
    branches: tuple[BranchNode, ...]

    def commit(self, commit_id: str) -> CommitNode | None:
        return next((node for node in self.commits if node.commit_id == commit_id), None)

    def same_recipe(self, first: str, second: str) -> bool:
        """Whether ``first`` and ``second`` hold one recipe: they are one commit, or their writers named one digest."""

        if first == second:
            return True
        digests = {node.commit_id: node.recipe_digest for node in self.commits if node.commit_id in (first, second)}
        found = digests.get(first)
        return found is not None and found == digests.get(second)

    def ancestry(self, commit_id: str) -> tuple[str, ...]:
        """``commit_id`` and every commit it builds on, through parents and the sources merges brought in."""

        by_id = {node.commit_id: node for node in self.commits}
        seen: list[str] = []
        pending = [commit_id]
        while pending:
            current = pending.pop()
            node = by_id.get(current)
            if current in seen or node is None:
                continue
            seen.append(current)
            pending.extend([*node.merged_from, node.parent_commit])
        return tuple(seen)

    def built_on(self, commit_id: str) -> frozenset[str]:
        """``commit_id`` and every commit built on it, through children and the merges that brought it in."""

        children: dict[str, list[str]] = {}
        for node in self.commits:
            for source in (node.parent_commit, *node.merged_from):
                children.setdefault(source, []).append(node.commit_id)
        found: set[str] = set()
        pending = [commit_id]
        while pending:
            current = pending.pop()
            if current not in found:
                found.add(current)
                pending.extend(children.get(current, ()))
        return frozenset(found)


@dataclass(frozen=True)
class MergeState:
    """The latest merge attempt a commit took part in, recorded ``at``. ``reason`` says why one that did not merge did
    not: the integrator's reason for a merge skipped untested, the merge test's gain for one not stackable, or the
    first line of its failure for a merge test the candidate failed, which is not stackable too."""

    outcome: MergeOutcome
    integration_head: str
    request_id: str | None = None
    merged_commit: str | None = None
    reason: str = ""
    at: float = 0.0


@dataclass(frozen=True)
class OwnMerge:
    """Where a merge attempt made for a commit stands. One made for others too is ``bundled``: what came of it is about
    them together and no answer about the commit alone."""

    state: MergeState
    bundled: bool


@dataclass(frozen=True)
class CommittedCommit:
    """A specialist commit as the integrator sees it; ``gain_pct`` is its own gain over its parent commit,
    ``merge_attempts`` how many merge attempts it took part in, ``not_stackable`` how many of them were not stackable,
    and ``first_failed_at`` when the first of them that failed was recorded, ``None`` while none failed. A merge fails
    when it is skipped on a conflict, is not stackable, or its merge test is one the candidate failed, which the
    integrator leaves pending; a measurement that failed, or a round that superseded it, is retried on the next head
    and is no failure."""

    commit_id: str
    branch: str
    parent_commit: str
    request_id: str
    gain_pct: float
    fixes_correctness: bool
    foundation_fix: bool
    merged_into: str | None = None
    last_merge: MergeState | None = None
    merge_attempts: int = 0
    not_stackable: int = 0
    first_failed_at: float | None = None


@dataclass(frozen=True)
class RecordedValue:
    """A commit's recorded value per metric, and the tests it comes from (the baseline tests for the root)."""

    commit_id: str
    values: Mapping[str, float]
    request_ids: tuple[str, ...]


@dataclass(frozen=True)
class TriedDirection:
    """One test on a state a new specialist starts from or builds on; ``change`` is its recipe delta in one line."""

    commit_id: str
    request_id: str
    target: str
    mechanism: str
    layer: IntentLayer | None
    verdict: Verdict | None
    conclusion: Conclusion | None
    gain_pct: float | None
    change: str = ""


#: The tool a specialist replays a warm-start champion with, and the target the replay's intent claims.
REPLAY_TOOL = "blackboard_replay"
REPLAY_TARGET = "warm start"


@dataclass(frozen=True)
class WarmReplay:
    """The change that makes a branch's head into a Recipe KB champion's recipe, to test on ``parent_commit``, the head.

    A gain lands only on the head it was measured against, so the change is made for the caller's head, not the root.
    It replays the whole recipe when ``reason`` is empty, else the launch config only, ``reason`` saying why. ``layer``
    is the deepest layer the change reaches, the one its intent claims. ``source_image`` is the image the champion was
    built on when it is not this session's, where its gain was measured; ``references`` describe the files of its
    recipe the change leaves out, each with the blob it is in the session's store under.
    """

    canonical_id: str
    parent_commit: str
    delta: RecipeDelta
    layer: IntentLayer
    reason: str = ""
    source_image: str = ""
    references: tuple[str, ...] = ()


@dataclass(frozen=True)
class PeerReplay:
    """The change another branch's test ``request_id`` tried, to test on ``parent_commit``, the caller's head.

    It is that test's own delta, not the difference between the two heads, which would carry ``branch``'s earlier
    commits too; a component new to the caller's head takes the upstream it had where the test was made. ``layer`` is
    the deepest layer the change reaches, the one its intent claims. ``replaces`` are the head's kernel artifacts the
    change still swaps out with loss: when a wider table or a union of both tables can serve the slot, the stack keeps
    every row and ``replaces`` is empty.
    """

    request_id: str
    branch: str
    parent_commit: str
    delta: RecipeDelta
    layer: IntentLayer
    replaces: tuple[KernelArtifact, ...] = ()


@dataclass(frozen=True)
class UnfinishedLead:
    """A result of this session worth finishing, by replaying test ``request_id`` of ``branch`` on another head.

    ``target`` and ``mechanism`` are its intent's, ``change`` its recipe delta in one line, ``measured_on`` the commit it
    was tested on, ``gain_pct`` its judged gain where it had one, and ``detail`` why it was withdrawn.
    """

    request_id: str
    branch: str
    target: str
    mechanism: str
    change: str
    measured_on: str
    reason: UnfinishedReason
    gain_pct: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class FocusBranch:
    """A stopped branch the scheduler opened on the same focus as the brief's, as the brief recalls it.

    ``tests`` counts its tests not withdrawn, ``gains_pct`` the gain of each commit it made, ``exhausted`` its latest
    exhausted record, and ``under_start`` whether the brief's start commit builds on its head.
    """

    branch: str
    start_commit: str
    head_commit: str
    tests: int
    gains_pct: tuple[float, ...]
    stop_reason: str
    exhausted: Exhausted | None = None
    under_start: bool = False


#: The map's status of a direction still to work; any other status sets the direction aside, with its ``why``.
MAP_OPEN = "open"


@dataclass(frozen=True)
class MapDirection:
    """A direction of the agent map: its map ``id`` (``m-...``), ``title``, map ``status`` and the ``why`` of it.

    ``holder`` is the agent branch the share the direction is in was dealt to, empty for one in no share; the branch
    holds an open direction while it runs. ``ops`` are the profile ops the direction acts on when the map names them
    exactly; without them, its id, title and why name its ops.
    """

    id: str
    title: str
    status: str
    why: str = ""
    holder: str = ""
    ops: tuple[str, ...] = ()

    @property
    def open(self) -> bool:
        """Still to work; the map set aside a direction of any other status."""

        return self.status == MAP_OPEN


@dataclass(frozen=True)
class StartupBrief:
    """What a fill specialist reads at start; ``leads`` and ``lessons`` come from cross-session recall.

    ``op_shares`` are the latest op shares a tool reported on the start commit, or on a commit of the same recipe,
    which bound what speeding each op up can gain; ``None`` while no commit of its recipe was profiled. ``unfinished`` are this session's results worth finishing,
    on any branch. ``focus`` is the bottleneck the scheduler opened the branch on, empty when it named none.
    ``settings_menu`` is the settings this session has not tried and ``code_menu`` the source and kernel changes, each
    ranked for the branch, a line each, the ops it acts on and its family's note indented under it.
    ``focus_history`` are the stopped branches opened on the same focus op, newest first.
    ``agent_map`` is what the branch is shown of the agent map, in the map's order: the directions that name its focus
    op, those a running agent branch holds, each with its holder in ``map_holders``, and those the map set aside; none
    in a session without a map. ``patch_settings`` are the tuning values the start commit's patches read from the
    environment, a line each.
    """

    start_commit: str
    tried: tuple[TriedDirection, ...]
    leads: tuple[str, ...] = ()
    lessons: tuple[str, ...] = ()
    op_shares: OpShares | None = None
    unfinished: tuple[UnfinishedLead, ...] = ()
    focus: str = ""
    settings_menu: tuple[str, ...] = ()
    code_menu: tuple[str, ...] = ()
    focus_history: tuple[FocusBranch, ...] = ()
    agent_map: tuple[MapDirection, ...] = ()
    map_holders: Mapping[str, str] = field(default_factory=dict)
    patch_settings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SearchHit:
    entry_id: str
    kind: str
    branch: str
    summary: str


@dataclass(frozen=True)
class SessionProfile:
    """What a session optimizes: its serving identity and workload, as PRELUDE fixed them.

    The serving identity is the seven dimensions of a Recipe KB canonical id. A workload without ``isl`` and ``osl`` is
    an AgentX trace replay. ``roofline_ceiling`` is the bound the roofline model puts on each metric for the
    workload, empty when it models none. ``agentx_objective`` is what an AgentX session is graded on; a profile written
    before sessions chose one was graded on P50 interactivity. ``dataset`` is the ``DATASET_PATH`` file the fixed
    rounds send in place of random prompts, as given, empty when none: ``isl`` and ``osl`` then do not describe the
    requests. ``partition_mode`` is the compute-partition mode the session declares its cards are in, empty when it
    declares none: a card divided into partitions is another machine than a whole one. ``source_changes`` is off for
    a session held to launch configuration (``run --no-source-changes``): PRELUDE writes it once from the session's
    ``RunSettings.source_changes``, which owns it, and nothing rewrites it.
    """

    session_id: str
    model: str
    hardware: str
    framework: str
    framework_version: str
    precision: str
    tp: int
    conc: int
    model_type: str = ""
    architectures: tuple[str, ...] = ()
    isl: int | None = None
    osl: int | None = None
    roofline_ceiling: Mapping[str, float] = field(default_factory=dict)
    agentx_objective: AgentXObjective = AgentXObjective.P50_INTERACTIVITY
    dataset: str = ""
    partition_mode: str = ""
    source_changes: bool = True


@dataclass(frozen=True)
class ManifestFingerprint:
    """The versions one activity ran with: specialist prompts and scheduling policies. ``sockets`` is always empty for
    a new session and is kept only for the export shape of ``session_breakdown.json``."""

    activity: str
    sockets: Mapping[str, str] = field(default_factory=dict)
    prompt_versions: Mapping[str, str] = field(default_factory=dict)
    policy_versions: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvironmentChange:
    """``node``'s measurement environment moved under ``request_id``'s result, written at ``at``: ``changed`` holds
    each :data:`ENVIRONMENT_FIELDS` field that moved, with its last known value on the node and its value now."""

    node: str
    request_id: str
    at: float
    changed: Mapping[str, tuple[str, str]]


def _environment_readings(records: Iterable[TestRecord]) -> list[tuple[float, str, SandboxFacts]]:
    found = []
    for record in records:
        result = record.result
        if result is None or record.measured_at is None or result.sandbox is None or not result.sandbox.node_name:
            continue
        found.append((record.measured_at, record.request_id, result.sandbox))
    return sorted(found, key=lambda reading: reading[0])


def _environment_changes(records: Iterable[TestRecord]) -> tuple[EnvironmentChange, ...]:
    known: dict[str, dict[str, str]] = {}
    found = []
    for at, request_id, facts in _environment_readings(records):
        node = str(facts.node_name)
        last = known.setdefault(node, {})
        changed = {}
        for name in ENVIRONMENT_FIELDS:
            value = getattr(facts, name)
            if value is None or value == "":
                continue
            now, before = str(value), last.get(name)
            if before is not None and before != now:
                changed[name] = (before, now)
            last[name] = now
        if changed:
            found.append(EnvironmentChange(node, request_id, at, changed))
    return tuple(found)


@dataclass(frozen=True)
class BlackboardSnapshot:
    """Everything the blackboard held at ``taken_at``, read at once: what the RSI and the exports use.
    ``resolved_patches`` are the model-written patches of every merge recorded, in the order the merges were.
    ``op_shares`` holds, by commit, the op shares :meth:`RecordSearch.op_shares` gives it: a commit no tool profiled
    has those of the last profiled commit of the same recipe. ``agent_map`` holds the directions of the agent map the
    scheduler wrote last, in the map's order; none in a session without a map. ``remeasured`` holds, by commit, each
    value the rule gate recorded for it after the judgement that made it, the earliest first: a session carried on to
    another node measures its integration head again there."""

    taken_at: float
    profile: SessionProfile | None
    fingerprints: tuple[ManifestFingerprint, ...]
    records: tuple[TestRecord, ...]
    lineage: LineageView
    progress: tuple[BranchProgress, ...]
    committed: tuple[CommittedCommit, ...]
    claims: tuple[Claim, ...]
    intents: Mapping[str, Intent]
    baselines: tuple[BaselineRecord, ...]
    regressions: tuple[RegressionCase, ...]
    quarantined: tuple[QuarantineEvent, ...]
    branch_logs: Mapping[str, tuple[BranchLogRecord, ...]]
    learnings: tuple[LearningRecord, ...] = ()
    op_shares: Mapping[str, OpShares] = field(default_factory=dict)
    llm_usage: tuple[LlmUsageRecord, ...] = ()
    resolved_patches: tuple[ResolvedPatch, ...] = ()
    agent_manifests: Mapping[str, AgentManifestRecord] = field(default_factory=dict)
    card_holds: tuple[CardHold, ...] = ()
    agent_map: tuple[MapDirection, ...] = ()
    remeasured: Mapping[str, tuple[RecordedValue, ...]] = field(default_factory=dict)

    @property
    def baseline(self) -> BaselineRecord | None:
        return self.baselines[-1] if self.baselines else None

    @property
    def held_card_hours(self) -> float:
        """The card time every lease held outside the tests, an open one up to ``taken_at``."""

        return sum(hold.card_seconds(self.taken_at) for hold in self.card_holds) / SECONDS_PER_HOUR

    @property
    def gpu_hours(self) -> float:
        """The GPU time every test took, whatever its branch or purpose; time outside the blackboard's tests is not in it."""

        return sum(record.result.gpu_seconds for record in self.records if record.result is not None) / SECONDS_PER_HOUR

    @property
    def llm_usd(self) -> float:
        """What every priced LLM launch and call recorded cost, the scheduler's own included."""

        return priced_usd(record.usage for record in self.llm_usage)

    @property
    def llm_unpriced_tokens(self) -> TokenCounts:
        """The tokens of every LLM launch and call whose model the price sheet does not list, which ``llm_usd`` leaves
        out, the scheduler's own included."""

        return sum((record.usage.tokens for record in self.llm_usage if record.usage.cost_usd is None), TokenCounts())

    @property
    def environment_changes(self) -> tuple[EnvironmentChange, ...]:
        """Where a node's measurement environment moved between its results, in the order they were written.

        Each field is compared with its last known value on the same node. An empty value is no reading, so a fact a
        node could not read neither hides a change nor shows one.
        """

        return _environment_changes(self.records)

    def value_of(self, commit_id: str, at: float | None = None) -> Mapping[str, float]:
        """The recorded value of a commit: the root's latest baseline; for any other commit its value as it was last
        measured again, else the value the judgement that made the commit recorded. With ``at``, the value a test
        asked for at that time was judged against: a baseline or a measure whose tests were asked for later is not
        in it."""

        recorded = self._recorded(commit_id, at)
        return recorded.values if recorded is not None else {}

    def baseline_of(self, commit_id: str, at: float | None = None) -> BaselineRecord | None:
        """The baseline the recorded value of a commit is read against: the latest the rule gate had anchored when the
        value's tests were asked for. A session carried on to another node measures its baseline again there before
        it judges anything, so that is the baseline of the node the value was measured on. With ``at``, the baseline
        of the value :meth:`value_of` answers for that time. The latest of all in a session with one baseline, for a
        commit with no recorded value, and where the tests do not tell: the value is then read as it is recorded."""

        recorded = self._recorded(commit_id, at)
        if recorded is None or len(self.baselines) < 2:
            return self.baseline
        asked = self._asked()
        when = max((asked[request_id] for request_id in recorded.request_ids if request_id in asked), default=None)
        if when is None:
            return self.baseline
        anchored = [row for row in self.baselines if all(asked.get(test, math.inf) <= when for test in row.request_ids)]
        return anchored[-1] if anchored else self.baselines[0]

    def _recorded(self, commit_id: str, at: float | None) -> RecordedValue | None:
        node = self.lineage.commit(commit_id)
        if node is not None and node.origin is CommitOrigin.ROOT:
            anchored = [row for row in self.baselines if row.root_commit == commit_id]
            if at is not None and anchored:
                # Before the first baseline was anchored the root had no value yet: it is read at that one.
                anchored = [row for row in anchored if self._asked_by(row.request_ids, at)] or anchored[:1]
            return RecordedValue(commit_id, anchored[-1].values, anchored[-1].request_ids) if anchored else None
        again = self.remeasured.get(commit_id, ())
        if at is not None:
            again = tuple(value for value in again if self._asked_by(value.request_ids, at))
        if again:
            return again[-1]
        made = next((record for record in self.records if record.commit_id == commit_id), None)
        if made is None or made.judgement is None:
            return None
        return RecordedValue(commit_id, made.judgement.recorded_value, made.judgement.request_ids)

    def _asked(self) -> dict[str, float]:
        """When each test was asked for, by its request id."""

        return {record.request_id: record.requested_at for record in self.records}

    def _asked_by(self, request_ids: Iterable[str], at: float) -> bool:
        """Whether every one of the tests ``request_ids`` was asked for by ``at``."""

        asked = self._asked()
        return all(asked.get(request_id, math.inf) <= at for request_id in request_ids)

    def map_holders(self) -> dict[str, str]:
        """The agent branch that holds each open direction of ``agent_map``, by the direction's id: its ``holder``
        while the lineage shows that branch running. Once the branch stops, the direction is held by none."""

        running = {node.branch for node in self.lineage.branches if node.stopped_at is None}
        return {item.id: item.holder for item in self.agent_map if item.open and item.holder in running}

    def unretracted(self) -> dict[str, tuple[TestRecord, ...]]:
        """The commits that hold a change a landed retraction undoes and not the retraction, each with those
        retractions: the commits built on their ``retracted_commit`` and not on their own commit, whose values count a
        change its agent found invalid."""

        held: dict[str, list[TestRecord]] = {}
        for record in self.records:
            if record.retracts is not None:
                undone = self.lineage.built_on(record.retracts.retracted_commit)
                for commit_id in undone - self.lineage.built_on(record.commit_id or ""):
                    held.setdefault(commit_id, []).append(record)
        return {node.commit_id: tuple(held[node.commit_id]) for node in self.lineage.commits if node.commit_id in held}


#: ``<sd>/agents/resources.jsonl``, relative to the session directory: the agent runner's resource readings of each
#: specialist's run and of the container, one JSON object a line.
RESOURCES_RELATIVE_PATH = Path("agents") / "resources.jsonl"
#: The ``kind`` of each line in :data:`RESOURCES_RELATIVE_PATH`: one specialist's run, and one reading of the container.
SPECIALIST_RECORD_KIND = "specialist_resources"
CONTAINER_RECORD_KIND = "container_resources"


__all__ = [
    "CONTAINER_RECORD_KIND",
    "RESOURCES_RELATIVE_PATH",
    "SPECIALIST_RECORD_KIND",
    "CLAIM_TOKEN_LENGTH",
    "ENVIRONMENT_FIELDS",
    "LESSON_ID",
    "MAP_OPEN",
    "MAX_OP_SHARES",
    "SHORT_COMMIT",
    "AgentManifestRecord",
    "BaselineRecord",
    "BranchLogRecord",
    "BranchNode",
    "BranchProgress",
    "BuildNotice",
    "CardHold",
    "Claim",
    "ClaimKey",
    "CommitNode",
    "CommittedCommit",
    "DedupAnswer",
    "EnvironmentChange",
    "FocusBranch",
    "FrontierScore",
    "InboxItem",
    "InboxPage",
    "Learning",
    "LearningRecord",
    "LeaseEnd",
    "LeaseStart",
    "LineageEvent",
    "LineageView",
    "LlmUsage",
    "priced_usd",
    "LlmUsageRecord",
    "ManifestFingerprint",
    "MapDirection",
    "MergeAttempt",
    "MergeState",
    "BlackboardSnapshot",
    "OpShares",
    "OwnMerge",
    "PeerReplay",
    "PendingCandidate",
    "Probation",
    "QuarantineEvent",
    "RecordedValue",
    "JudgementWrite",
    "RegressionCase",
    "RetractionRef",
    "SearchHit",
    "SessionProfile",
    "REPLAY_TARGET",
    "REPLAY_TOOL",
    "StartupBrief",
    "TestRecord",
    "WarmReplay",
    "ToolResultPointer",
    "TriedDirection",
    "UnfinishedLead",
    "Withdrawal",
    "Writer",
    "amdahl_ceiling_pct",
    "is_lesson_id",
]
