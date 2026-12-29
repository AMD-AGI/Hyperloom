# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The toolbox's queue: five priorities, a per-branch K, a global limit and backpressure.

The queue is plain in-memory state with no I/O, so the fake executor and the real one share it. Confirm-retests,
reproduction checks and session measurements do not count against their branch's K (otherwise K exploration tests
would starve the retest that decides them), but they do count against the global limit. Inside a priority the branches
take turns at starting a test, K turns each, so a branch that holds a backlog does not keep the cards from the others.
A profile runs alone (:func:`runs_alone`): when its turn comes the queue starts nothing until the running tests have
ended, and nothing beside it until it has.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction

from hyperloom.contracts.toolbox import RejectionCode
from hyperloom.contracts.measurement import (
    PRIORITY_HIGHEST,
    PRIORITY_LOWEST,
    Purpose,
    TestKind,
    TestRequest,
)
from hyperloom.contracts.toolbox import Backpressure, QueueState, RequestRejected

_LOWEST_PRIORITY = 4

#: Priority of a request that names none, by purpose. Baseline, health and final are the scheduler's to
#: give through QueuePolicy.priority_override; until it does they take the fallbacks below.
DEFAULT_PRIORITY: Mapping[Purpose, int] = {
    Purpose.CONFIRM: 0,
    Purpose.REPRO: 1,
    Purpose.INTEGRATION: 2,
    Purpose.PROFILE: 3,
    Purpose.ACCURACY: 3,
    Purpose.EXPLORE: _LOWEST_PRIORITY,
    Purpose.BASELINE: 2,
    Purpose.FINAL: 2,
    Purpose.HEALTH: _LOWEST_PRIORITY,
}
#: A queued test's slack, per K, before the branch's next submit is refused with backpressure.
DEFAULT_QUEUE_FACTOR = 4
DEFAULT_K = 2


@dataclass(frozen=True)
class QueuePolicy:
    """What the scheduler sets: tests a branch runs at once, tests in flight overall, a priority per purpose.

    ``per_branch_k`` is the default K; ``branch_k`` overrides it per branch. A branch's K is also its share of the
    starts inside a priority: a branch of twice the K takes twice the turns.

    priority_override maps a purpose's value to a priority and applies to requests that name none.
    max_queued_per_branch is the backpressure limit; None means DEFAULT_QUEUE_FACTOR times K.

    ``branch_deadline`` is the Unix time (the toolbox clock's base) each branch's exploration ends, as scheduling gives
    ``BranchTask.deadline`` and brings forward when EXPLORE's end is pulled earlier; a test whose native builds, if any,
    and one run of its kind would end past it is refused as ``build_after_deadline``, or ``test_after_deadline`` when
    it needs no build; a queued test that one run would take past it when its turn comes is withdrawn unstarted as
    ``test_after_deadline``, the run of a test that waits at its turn for the running tests to end
    (:meth:`WorkQueue.waits_alone`) counted from their expected end. No entry, or 0, means no check, but for a test
    that runs alone at its turn (:meth:`turn_deadline`).

    ``listed_branches_only`` makes ``branch_k`` the list of branches that may submit at all: a request of a branch
    not in it is refused as ``branch_stopped`` (the scheduler gives every running branch a K and takes it away when it
    stops the branch). The default False keeps ``per_branch_k`` as the K of every branch not listed.

    ``open_branches``, when given, is the set of branches that may submit, apart from the K map: a branch in
    ``branch_k`` and not in it keeps its K for the tests it already has queued or running, and a new request of it is
    refused as ``branch_stopped``. ``None`` leaves who may submit to ``branch_k`` and ``listed_branches_only``.
    """

    per_branch_k: int = DEFAULT_K
    global_concurrency: int = 8
    priority_override: Mapping[str, int] = field(default_factory=dict)
    max_queued_per_branch: int | None = None
    branch_k: Mapping[str, int] = field(default_factory=dict)
    listed_branches_only: bool = False
    branch_deadline: Mapping[str, float] = field(default_factory=dict)
    open_branches: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if self.open_branches is not None and (
            not isinstance(self.open_branches, frozenset) or not all(isinstance(b, str) for b in self.open_branches)
        ):
            raise ValueError(f"open_branches must be a frozenset of branch ids, got {self.open_branches!r}")
        if self.per_branch_k < 1 or self.global_concurrency < 1 or any(k < 1 for k in self.branch_k.values()):
            raise ValueError("every K and global_concurrency must be at least 1")
        for purpose, priority in self.priority_override.items():
            Purpose(purpose)
            if not PRIORITY_HIGHEST <= priority <= PRIORITY_LOWEST:
                raise ValueError(
                    f"priority {priority} for {purpose!r} is outside {PRIORITY_HIGHEST}..{PRIORITY_LOWEST}"
                )

    def k_for(self, branch: str) -> int:
        """The K of ``branch``: its override, else the default."""

        return self.branch_k.get(branch, self.per_branch_k)

    def turn_deadline(self, request: TestRequest) -> float:
        """When a test of ``request`` whose turn has come must have ended, 0 for no check: its branch's deadline, and
        for a test that runs alone (:func:`runs_alone`) of a branch that has none, the latest deadline of any branch.
        Such a test keeps the tests of every branch from starting while it waits and while it runs, and exploration is
        over for all of them by then; a test that starts beside the others is held to its own branch's alone."""

        own = self.branch_deadline.get(request.branch_id, 0.0)
        if own or not runs_alone(request):
            return own
        return max(self.branch_deadline.values(), default=0.0)

    def queue_limit_for(self, branch: str) -> int:
        if self.max_queued_per_branch is not None:
            return self.max_queued_per_branch
        return DEFAULT_QUEUE_FACTOR * self.k_for(branch)

    def priority_of(self, request: TestRequest) -> int:
        if request.priority is not None:
            return request.priority
        override = self.priority_override.get(request.purpose.value)
        return override if override is not None else DEFAULT_PRIORITY[request.purpose]


#: Purposes that never take a slot of their branch's K: confirm-retests and reproduction checks (the retest that
#: decides a result must not wait behind K exploration tests) and the session measurements (baseline, health check and
#: final validation), which run while no specialist branch does.
EXEMPT_PURPOSES = frozenset({Purpose.CONFIRM, Purpose.REPRO, Purpose.BASELINE, Purpose.HEALTH, Purpose.FINAL})


def exempt_from_k(request: TestRequest) -> bool:
    """Whether the request takes no slot of its branch's K (it still counts against the global limit)."""

    return request.purpose in EXEMPT_PURPOSES or request.kind is TestKind.REPRO


def runs_alone(request: TestRequest) -> bool:
    """Whether no other test may run while the request's does. A profile's server keeps what it records in the host's
    memory, beside what serving takes, until it has written its trace, and it serves nothing while it writes: the cards
    a test holds say nothing of that memory, and a test beside it shares the host's."""

    return request.kind is TestKind.PROFILE


class State(str, Enum):
    """``PENDING_BUILD``: accepted, waiting for its native builds; it holds no card but takes a slot of K's backlog."""

    PENDING_BUILD = "pending_build"
    QUEUED = "queued"
    RUNNING = "running"


#: The states of a test that has not started: both count against its branch's backlog.
WAITING_STATES = frozenset({State.PENDING_BUILD, State.QUEUED})


@dataclass
class QueuedTest:
    """One accepted test; ``seq`` is the queue's arrival order, which decides inside a priority between branches that
    have taken as many turns (:class:`_Turns`).

    ``started_at`` is when the toolbox took it from the queue to run, ``None`` while it waits.
    """

    request: TestRequest
    priority: int
    seq: int
    environment: object = None
    queued_at: float = 0.0
    state: State = State.QUEUED
    started_at: float | None = None

    @property
    def request_id(self) -> str:
        return self.request.request_id or ""

    @property
    def branch(self) -> str:
        return self.request.branch_id


@dataclass
class _Turns:
    """Whose turn it is inside a priority: the branch that has started the fewest of the tests that count against K
    starts the next, a test counting ``1/K`` of the K it started under, so a branch of twice the K takes twice the
    starts; arrival decides between branches that are level.

    ``taken`` is that count by priority and branch. ``level`` is, by priority, where the last branch to start stood,
    and no branch stands lower: one that joins, or that had nothing to start when its turn came, takes its turn from
    there and is owed none it missed. An exempt test takes no turn and keeps its arrival order against the test whose
    turn it is.
    """

    taken: dict[tuple[int, str], Fraction] = field(default_factory=dict)
    level: dict[int, Fraction] = field(default_factory=dict)

    def first(self, waiting: Sequence[QueuedTest]) -> QueuedTest:
        """The test of ``waiting``, not empty, whose turn it is."""

        counted = [item for item in waiting if not exempt_from_k(item.request)]
        heads = [item for item in waiting if exempt_from_k(item.request)]
        if counted:
            heads.append(min(counted, key=lambda item: (item.priority, self._stands(item), item.seq)))
        return min(heads, key=lambda item: (item.priority, item.seq))

    def start_next(self, waiting: Sequence[QueuedTest], k_for: Callable[[str], int]) -> QueuedTest:
        """Count the turn of the test of ``waiting``, not empty, that starts first, and return it."""

        first = self.first(waiting)
        if not exempt_from_k(first.request):
            self.level[first.priority] = stood = self._stands(first)
            self.taken[first.priority, first.branch] = stood + Fraction(1, k_for(first.branch))
        return first

    def _stands(self, item: QueuedTest) -> Fraction:
        taken = self.taken.get((item.priority, item.branch), Fraction(0))
        return max(taken, self.level.get(item.priority, Fraction(0)))


class WorkQueue:
    """Priority queue with K accounting; ``take`` hands out the best test the limits allow, the branches taking turns
    inside a priority."""

    def __init__(self, policy: QueuePolicy) -> None:
        self.policy = policy
        self._items: dict[str, QueuedTest] = {}
        self._arrivals = 0
        self._turns = _Turns()
        self.cold_start_seconds: float | None = None

    def set_policy(self, policy: QueuePolicy) -> None:
        self.policy = policy

    def get(self, request_id: str) -> QueuedTest | None:
        return self._items.get(request_id)

    def items(self) -> list[QueuedTest]:
        return list(self._items.values())

    def queued_counted(self, branch: str) -> int:
        """Tests of ``branch`` waiting, for their builds or for a card, that count against K; the backpressure number."""

        return sum(
            1
            for item in self._items.values()
            if item.state in WAITING_STATES and item.branch == branch and not exempt_from_k(item.request)
        )

    def check_branch_listed(self, request: TestRequest) -> None:
        """Refuse a request of a branch that may not submit (:class:`QueuePolicy` ``open_branches``, else the listing)."""

        open_branches = self.policy.open_branches
        if open_branches is not None:
            if request.branch_id not in open_branches:
                raise RequestRejected(
                    f"branch {request.branch_id!r} is closed to new tests", code=RejectionCode.BRANCH_STOPPED
                )
            return
        if self.policy.listed_branches_only and request.branch_id not in self.policy.branch_k:
            raise RequestRejected(f"branch {request.branch_id!r} has no quota", code=RejectionCode.BRANCH_STOPPED)

    def check_backpressure(self, request: TestRequest) -> None:
        if exempt_from_k(request):
            return
        queued, limit = self.queued_counted(request.branch_id), self.policy.queue_limit_for(request.branch_id)
        if queued >= limit:
            raise Backpressure(request.branch_id, queued, limit)

    def push(self, item: QueuedTest) -> None:
        """Add an accepted test in the state it was made in: ``QUEUED``, or ``PENDING_BUILD`` until :meth:`release`."""

        if item.state not in WAITING_STATES:
            raise ValueError(f"a test enters the queue waiting, not {item.state.value}")
        self._arrivals += 1
        item.seq = self._arrivals
        self._items[item.request_id] = item

    def release(self, request_id: str, now: float) -> bool:
        """Move a test whose builds are all ready to ``QUEUED``; its queue time starts ``now``. False when it is not
        waiting for builds (taken back meanwhile)."""

        item = self._items.get(request_id)
        if item is None or item.state is not State.PENDING_BUILD:
            return False
        item.state, item.queued_at = State.QUEUED, now
        return True

    def _running_counted(self, branch: str) -> int:
        return sum(
            1
            for item in self._items.values()
            if item.state is State.RUNNING and item.branch == branch and not exempt_from_k(item.request)
        )

    def _free_slots(self, branch: str) -> int:
        """The slots of ``branch``'s K its running tests leave, those its queued tests start in."""

        return max(0, self.policy.k_for(branch) - self._running_counted(branch))

    def _running(self) -> list[QueuedTest]:
        return [item for item in self._items.values() if item.state is State.RUNNING]

    def _ready(self) -> list[QueuedTest]:
        """The queued tests their branch's K lets start."""

        return [
            item
            for item in self._items.values()
            if item.state is State.QUEUED and (exempt_from_k(item.request) or self._free_slots(item.branch) > 0)
        ]

    def waits_alone(self) -> QueuedTest | None:
        """The test whose turn it is, when it runs alone (:func:`runs_alone`) and waits for the running tests to end:
        the queue starts nothing until it has started. ``None`` when no test runs, when one that runs alone does, and
        when the turn is that of a test that starts beside the others."""

        running, ready = self._running(), self._ready()
        if not running or not ready or any(runs_alone(item.request) for item in running):
            return None
        first = self._turns.first(ready)
        return first if runs_alone(first.request) else None

    def _idle_slots(self, parallel_limit: int | None) -> int:
        """How many more tests the queue would start beside those running: none beside one that runs alone, and none
        while the test whose turn it is runs alone and waits for them to end."""

        if any(runs_alone(item.request) for item in self._running()) or self.waits_alone() is not None:
            return 0
        return self._open_slots(parallel_limit)

    def _open_slots(self, parallel_limit: int | None) -> int:
        """The slots the global concurrency, lowered to ``parallel_limit``, leaves beside the running tests."""

        cap = self.policy.global_concurrency
        return (cap if parallel_limit is None else min(cap, parallel_limit)) - len(self._running())

    def _startable(self) -> int:
        """How many queued tests would start given the slots: the exempt ones, and of each branch as many as its K
        leaves room for beside its running tests."""

        exempt, waiting = 0, dict[str, int]()
        for item in self._items.values():
            if item.state is State.QUEUED:
                if exempt_from_k(item.request):
                    exempt += 1
                else:
                    waiting[item.branch] = waiting.get(item.branch, 0) + 1
        return exempt + sum(min(count, self._free_slots(branch)) for branch, count in waiting.items())

    def take(self, parallel_limit: int | None = None) -> QueuedTest | None:
        """Mark and return the next test to run, or ``None`` when none may start now.

        ``parallel_limit`` is what the toolbox's cards run at once; it lowers the policy's global concurrency. A test
        that runs alone (:func:`runs_alone`) starts once no test runs: from when its turn comes, no test starts before
        it, so the tests that arrive meanwhile cannot keep it waiting, except one of a higher priority, whose turn comes
        first as it does before any other test.
        """

        if self._idle_slots(parallel_limit) <= 0:
            return None
        ready = self._ready()
        if not ready:
            return None
        best = self._turns.start_next(ready, self.policy.k_for)
        best.state = State.RUNNING
        return best

    def queued_ahead(self, request_id: str) -> int:
        """How many waiting tests start before the queued test ``request_id`` when each starts as its turn comes,
        whatever their K."""

        item = self._items[request_id]
        turns = _Turns(dict(self._turns.taken), dict(self._turns.level))
        waiting = [other for other in self._items.values() if other.state is State.QUEUED]
        ahead = 0
        while (first := turns.start_next(waiting, self.policy.k_for)) is not item:
            waiting.remove(first)
            ahead += 1
        return ahead

    def remove(self, request_id: str) -> QueuedTest | None:
        return self._items.pop(request_id, None)

    def reprioritise(self) -> None:
        """Apply a changed policy to queued tests whose request named no priority."""

        for item in self._items.values():
            if item.state in WAITING_STATES and item.request.priority is None:
                item.priority = self.policy.priority_of(item.request)

    def state(self, parallel_limit: int | None = None) -> QueueState:
        """The queue's counts; ``parallel_limit`` is as for :meth:`take`."""

        by_priority = dict.fromkeys(range(PRIORITY_HIGHEST, PRIORITY_LOWEST + 1), 0)
        counts: dict[State, dict[str, int]] = {state: {} for state in State}
        for item in self._items.values():
            if item.state is State.QUEUED:
                by_priority[item.priority] += 1
            per_branch = counts[item.state]
            per_branch[item.branch] = per_branch.get(item.branch, 0) + 1
        branches = sorted(
            {*self.policy.branch_k, *(self.policy.open_branches or ()), *(item.branch for item in self.items())}
        )
        idle, startable = self._idle_slots(parallel_limit), self._startable()
        kept_empty = max(0, self._open_slots(parallel_limit)) - max(0, idle)
        return QueueState(
            by_priority,
            counts[State.RUNNING],
            counts[State.QUEUED],
            self.cold_start_seconds,
            pending_build_by_branch=counts[State.PENDING_BUILD],
            k_by_branch={branch: self.policy.k_for(branch) for branch in branches},
            free_slots_by_branch={branch: self._free_slots(branch) for branch in branches},
            free_test_slots=max(0, idle - startable),
            idle_test_slots=max(0, idle),
            queued_behind_alone=min(kept_empty, startable),
        )
