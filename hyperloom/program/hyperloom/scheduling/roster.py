# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The branch roster: which branches the session has, where each started, its K, and why it stopped.

The roster says what is running now; the history of the branch tree is the blackboard's lineage, which the roster does
not copy. The branch cap counts specialist branches that are admitted or running, never the integration branch.
``MB-roster.json`` is written after every change and read back when a roster is built over a session directory that
already has one, so the emergency ``final-only`` run and a resumed session carry the earlier run's branches instead of
writing them away.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from hyperloom_common.io import SHARED, atomic_write_json
from hyperloom_common.jsonio import read_json_strict
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.vocab import BranchDriver, StopCause
from hyperloom.session.clock import Clock
from hyperloom.session.settings import BranchKind, RosterCaps
from hyperloom.toolbox.queue import QueuePolicy

#: Names how K is handed out, the K a branch opens at and what a K gives a branch in the toolbox's queue; recorded in
#: the manifest fingerprint.
QUOTA_POLICY_VERSION = "quota-7"


class BranchOrigin(str, Enum):
    """Where a branch's start comes from: the root commit (integration), a direction the user wrote or a third-party
    agent the user named, both opening ahead of the opening batch, the opening batch, a later batch that refills freed
    slots, a rule-gate request: a fork for a correctness fix or a repair of a blocked gain, or a component agent's share
    of the map a mapping branch made."""

    ROOT = "root"
    USER = "user"
    AGENT = "agent"
    FIRST_BATCH = "first_batch"
    REFILL = "refill"
    FORK = "fork"
    REPAIR = "repair"
    SHARE = "share"

    @property
    def cut_by_scheduler(self) -> bool:
        """Whether the scheduler cuts the branch in the repository; the rule gate cuts a fork and lands its fix."""

        return self is not BranchOrigin.FORK

    @property
    def reserved_by_gate(self) -> bool:
        """Whether the rule gate holds a reservation for the branch until it lands or is voided."""

        return self in (BranchOrigin.FORK, BranchOrigin.REPAIR)

    @property
    def driver(self) -> BranchDriver:
        """Who drives the branch: the third-party agent the user named for an agent or share branch, else its
        specialist."""

        return BranchDriver.AUTONOMOUS if self in (BranchOrigin.AGENT, BranchOrigin.SHARE) else BranchDriver.SPECIALIST

    @property
    def steered_by_judge(self) -> bool:
        """Whether the judge's stops and K orders apply to the branch; an agent's branch runs by the agent's own
        logic, and only the session's stops, the stop of a specialist that gave up and the judge's stop once its judging
        failed reach it."""

        return self.driver is BranchDriver.SPECIALIST


class BranchStatus(str, Enum):
    """``ADMITTED`` is a fork or repair the scheduler accepted whose specialist has not started yet."""

    ADMITTED = "admitted"
    RUNNING = "running"
    STOPPED = "stopped"


@dataclass(frozen=True)
class BranchStop:
    cause: StopCause
    reason: str
    at: float

    @property
    def summary(self) -> str:
        """``cause: reason``, as the ``STOP`` lineage event and the judge's view state it."""

        return f"{self.cause.value}: {self.reason}"


@dataclass(frozen=True)
class BranchEntry:
    """One branch of the roster; ``start_commit`` is empty while an admitted branch waits to start: a fork or repair
    for its turn, an agent's branch for a node. ``node`` is where the branch's agent runs, by the name the session's
    nodes are given under: ``""`` for the node the session itself runs on, which is where every branch runs unless
    it was placed on another. ``ended_there`` says that node confirmed that nothing of the branch runs on it any more."""

    branch: str
    kind: BranchKind
    origin: BranchOrigin
    start_commit: str
    k: int
    opened_at: float
    from_branch: str = ""
    stop: BranchStop | None = None
    node: str = ""
    ended_there: bool = False

    @property
    def status(self) -> BranchStatus:
        if self.stop is not None:
            return BranchStatus.STOPPED
        return BranchStatus.RUNNING if self.start_commit else BranchStatus.ADMITTED

    @property
    def counts_toward_cap(self) -> bool:
        return self.kind is BranchKind.SPECIALIST and self.stop is None

    @property
    def finishes_tests(self) -> bool:
        """Whether the branch is stopped and its stop lets its queued and running tests run to their end."""

        return self.stop is not None and self.stop.cause.lets_tests_finish


def open_specialists(entries: Iterable[BranchEntry]) -> int:
    """How many branches among ``entries`` whose specialist the judge steers are admitted or running; an agent's
    branch searches by its own logic, so it does not stand for the session's specialists."""

    return sum(entry.counts_toward_cap and entry.origin.steered_by_judge for entry in entries)


def specialist_open(entries: Iterable[BranchEntry]) -> bool:
    """Whether any of :func:`open_specialists` is."""

    return open_specialists(entries) > 0


@dataclass(frozen=True)
class RoundSlots:
    """A session's further map rounds as its roster keeps them: ``held``, the slots the next round's branches take,
    none without one to come: what the agents' branches do not take of them now is free to no other branch; and
    ``opened``, how many further rounds were opened."""

    held: int = 0
    opened: int = 0


def _agents(origin: BranchOrigin | None) -> bool:
    """Whether a branch of ``origin`` is an agent's, which may take a slot kept for the next map round; ``None``
    stands for a branch that may not."""

    return origin is not None and not origin.steered_by_judge


class RosterFull(RuntimeError):
    """No branch may be opened: every slot is taken, or the session is stopping."""


class BranchStopped(RuntimeError):
    """The branch is stopped; it is never started or given a new K again."""


class Roster:
    """The live roster, written to ``snapshot_file`` after every change so a post-mortem sees it.

    A roster built over a ``snapshot_file`` an earlier run of the same session directory left takes up its branches,
    the ids it handed out and whether it closed, so that run's record is carried rather than written over.
    Branch ids are ``b01``, ``b02``, ... in the order they are handed out, and an id is never handed out twice.
    """

    def __init__(self, caps: RosterCaps, snapshot_file: Path, clock: Clock) -> None:
        snapshot = _read_snapshot(snapshot_file)
        self.caps = caps
        self._snapshot_file = snapshot_file
        self._clock = clock
        self._entries: dict[str, BranchEntry] = {entry.branch: entry for entry in snapshot.entries}
        self._issued = snapshot.issued_branch_ids
        self._closed = snapshot.closed
        self._held = dict(snapshot.held_slots)
        self._rounds = snapshot.rounds
        self._persist()

    @property
    def closed(self) -> bool:
        return self._closed

    def entries(self) -> tuple[BranchEntry, ...]:
        return tuple(self._entries.values())

    def entry(self, branch: str) -> BranchEntry:
        return self._entries[branch]

    def free_slots(self, origin: BranchOrigin | None = None) -> int:
        """The slots a branch may still be opened in; a branch of ``origin`` an agent drives may also take the ones
        kept for the next map round (:meth:`hold_round`), which are free to no other branch."""

        if self._closed:
            return 0
        taken = sum(1 for entry in self._entries.values() if entry.counts_toward_cap) + sum(self._held.values())
        return max(self.caps.max_branches - taken - (0 if _agents(origin) else self._kept_for_round()), 0)

    def agents_slots(self) -> int:
        """The slots the agents' branches take now: each that is admitted or running, and each a mapping branch holds
        for a share (:meth:`hold`)."""

        live = sum(1 for entry in self._entries.values() if entry.counts_toward_cap and _agents(entry.origin))
        return live + sum(self._held.values())

    def _kept_for_round(self) -> int:
        return max(self._rounds.held - self.agents_slots(), 0)

    def hold(self, branch: str, slots: int) -> None:
        """Keep ``slots`` free for the share branches the mapping branch ``branch`` will ask for, beside its own slot,
        which its first share takes once it ends: no branch opened meanwhile takes them. The hold is given back slot by
        slot as the shares are asked (:meth:`unhold`), and whole when ``branch`` stops."""

        if slots > 0:
            self._held[branch] = slots
            self._persist()

    def unhold(self, branch: str) -> None:
        """Give back one slot ``branch`` holds, if it holds any, for a share it asks for to take."""

        left = self._held.get(branch, 0) - 1
        if left >= 0:
            if left:
                self._held[branch] = left
            else:
                del self._held[branch]
            self._persist()

    @property
    def rounds(self) -> RoundSlots:
        return self._rounds

    def hold_round(self, slots: int) -> None:
        """Keep ``slots`` for the agents' branches of the session and of its next map round: a slot one of them leaves
        is kept from that moment, and no branch a specialist drives is opened or admitted into it. None gives them
        back."""

        if max(slots, 0) != self._rounds.held:
            self._rounds = replace(self._rounds, held=max(slots, 0))
            self._persist()

    def count_round(self, step: int) -> int:
        """Count a further map round (``step`` 1), or take back one that did not open (-1); the slots kept for it stay
        kept (:meth:`hold_round`). How many further rounds the session has opened then."""

        self._rounds = replace(self._rounds, opened=self._rounds.opened + step)
        self._persist()
        return self._rounds.opened

    def open_refusal(self, origin: BranchOrigin | None = None) -> str:
        """Why no branch of ``origin`` may be opened now, or ``""`` when one may (:meth:`free_slots`); :meth:`open`
        raises :class:`RosterFull` with it."""

        if self._closed:
            return "the session is stopping"
        if self.free_slots(origin):
            return ""
        kept = " or kept for the next map round" if self._kept_for_round() and not _agents(origin) else ""
        return f"all {self.caps.max_branches} branch slots are taken{kept}"

    def next_branch_id(self) -> str:
        self._issued += 1
        self._persist()
        return f"b{self._issued:02d}"

    def close(self) -> None:
        """Nothing is opened or admitted after this; the branches already on the roster are stopped by their owner."""

        self._closed = True
        self._persist()

    def reopen(self) -> bool:
        """Open again what :meth:`close` and the stop of the integration branch closed, for a resumed session: branches
        may be opened and admitted, and the integration branch runs. Every specialist branch stays stopped. Whether the
        integration branch was stopped."""

        self._closed = False
        integration = self._entries[INTEGRATION_BRANCH]
        if integration.stop is not None:
            self._update(integration, stop=None)
        self._persist()
        return integration.stop is not None

    def add_integration(self, root_commit: str, k: int) -> BranchEntry:
        entry = BranchEntry(
            INTEGRATION_BRANCH,
            BranchKind.INTEGRATION,
            BranchOrigin.ROOT,
            root_commit,
            self.caps.clamp_k(k, BranchKind.INTEGRATION),
            self._clock.now(),
        )
        return self._add(entry)

    def open(
        self, branch: str, *, origin: BranchOrigin, start_commit: str, k: int, from_branch: str = ""
    ) -> BranchEntry:
        """A specialist branch; an admitted branch passes an empty ``start_commit`` and is started by :meth:`started`."""

        refusal = self.open_refusal(origin)
        if refusal:
            raise RosterFull(f"cannot open {branch}: {refusal}")
        entry = BranchEntry(
            branch,
            BranchKind.SPECIALIST,
            origin,
            start_commit,
            self.caps.clamp_k(k, BranchKind.SPECIALIST),
            self._clock.now(),
            from_branch=from_branch,
        )
        return self._add(entry)

    def placed(self, branch: str, node: str) -> BranchEntry:
        """``branch`` runs on ``node`` (:attr:`BranchEntry.node`): said as a branch that opens started is issued, when
        it runs on another node than the session's."""

        return self._update(self._live(branch), node=node)

    def started(self, branch: str, start_commit: str, node: str = "") -> BranchEntry:
        """An admitted branch starts at ``start_commit``, on ``node`` (:attr:`BranchEntry.node`)."""

        if not start_commit:
            raise ValueError(f"{branch} cannot start without a commit")
        return self._update(self._live(branch), start_commit=start_commit, node=node)

    def set_k(self, branch: str, k: int) -> BranchEntry:
        entry = self._live(branch)
        return self._update(entry, k=self.caps.clamp_k(k, entry.kind))

    def stop(self, branch: str, stop: BranchStop) -> BranchEntry:
        """Stops ``branch``; stopping it again keeps the first stop."""

        entry = self._entries[branch]
        if entry.stop is not None:
            return entry
        self._held.pop(branch, None)
        return self._update(entry, stop=stop)

    def ended_there(self, branch: str) -> None:
        """The node ``branch`` was placed on confirmed that nothing of it runs there any more."""

        self._update(self._entries[branch], ended_there=True)

    def left_on_nodes(self) -> tuple[tuple[str, str], ...]:
        """Each branch placed on another node than the session's, with that node, until its end there is confirmed: a
        branch an earlier run of the session placed is among them."""

        return tuple(
            (entry.branch, entry.node) for entry in self._entries.values() if entry.node and not entry.ended_there
        )

    def quota_policy(self, busy: Collection[str], deadlines: Mapping[str, float]) -> QueuePolicy:
        """The toolbox's queue policy under the global cap on running tests: the K of every running branch, and of
        every stopped branch whose stop lets its tests finish while ``busy``, the branches the toolbox holds a test of,
        names it; each of them with its entry of ``deadlines``, the clock time its exploration ends, when it has one.

        Only the branches listed may submit, so the toolbox refuses a test of a branch that is not started or is
        stopped, except while a stopped branch's tests last: those run under the K they were queued under rather than
        the toolbox's default. The session measurements of PRELUDE and FINAL take no slot of the integration branch's K.
        """

        ks = {
            entry.branch: entry.k
            for entry in self._entries.values()
            if entry.status is BranchStatus.RUNNING or (entry.finishes_tests and entry.branch in busy)
        }
        return QueuePolicy(
            global_concurrency=self.caps.max_parallel_tests,
            branch_k=ks,
            listed_branches_only=True,
            branch_deadline={branch: deadlines[branch] for branch in ks if branch in deadlines},
        )

    def _live(self, branch: str) -> BranchEntry:
        entry = self._entries[branch]
        if entry.stop is not None:
            raise BranchStopped(f"{branch} is stopped ({entry.stop.summary})")
        return entry

    def _add(self, entry: BranchEntry) -> BranchEntry:
        if entry.branch in self._entries:
            raise ValueError(f"{entry.branch} is already on the roster")
        self._entries[entry.branch] = entry
        self._persist()
        return entry

    def _update(self, entry: BranchEntry, **changes: object) -> BranchEntry:
        updated = replace(entry, **changes)
        self._entries[entry.branch] = updated
        self._persist()
        return updated

    def _persist(self) -> None:
        """Write the roster. ``map_rounds`` is there only once a further round was held for or opened, so the roster of a
        session of one map round reads as it always did."""

        document: dict[str, object] = {
            "caps": asdict(self.caps),
            "closed": self._closed,
            "issued_branch_ids": self._issued,
            "held_slots": self._held,
            "entries": [_entry_record(entry) for entry in self._entries.values()],
        }
        if self._rounds != RoundSlots():
            document["map_rounds"] = asdict(self._rounds)
        atomic_write_json(self._snapshot_file, document, options=SHARED)


def final_quota(caps: RosterCaps) -> QueuePolicy:
    """The quota of a run that validates FINAL's candidates and nothing else: the integration branch alone may submit,
    under the same cap on tests in flight, and FINAL's own measurements take no slot of its K."""

    return QueuePolicy(
        global_concurrency=caps.max_parallel_tests, branch_k={INTEGRATION_BRANCH: 1}, listed_branches_only=True
    )


@dataclass(frozen=True)
class _Snapshot:
    """``MB-roster.json`` as a roster takes it up again; the empty roster when no run has written one."""

    entries: tuple[BranchEntry, ...] = ()
    issued_branch_ids: int = 0
    closed: bool = False
    held_slots: Mapping[str, int] = field(default_factory=dict)
    rounds: RoundSlots = RoundSlots()


def _read_snapshot(snapshot_file: Path) -> _Snapshot:
    if not snapshot_file.is_file():
        return _Snapshot()
    document = read_json_strict(snapshot_file, require_dict=True)
    entries = tuple(_entry_from_record(record) for record in document["entries"])
    held = {str(branch): int(slots) for branch, slots in document.get("held_slots", {}).items()}
    kept = document.get("map_rounds", {})
    rounds = RoundSlots(int(kept.get("held", 0)), int(kept.get("opened", 0)))
    return _Snapshot(entries, int(document["issued_branch_ids"]), bool(document["closed"]), held, rounds)


def _entry_from_record(record: dict[str, Any]) -> BranchEntry:
    stop = record["stop"]
    return BranchEntry(
        record["branch"],
        BranchKind(record["kind"]),
        BranchOrigin(record["origin"]),
        record["start_commit"],
        int(record["k"]),
        float(record["opened_at"]),
        from_branch=record["from_branch"],
        stop=None if stop is None else BranchStop(StopCause(stop["cause"]), stop["reason"], float(stop["at"])),
        node=str(record.get("node", "")),
        ended_there=bool(record.get("ended_there", False)),
    )


def _entry_record(entry: BranchEntry) -> dict[str, object]:
    """``entry`` as ``MB-roster.json`` keeps it. ``node`` and ``ended_there`` are written only for a branch placed on
    another node than the session's, so the roster of a session on one node reads as it always did."""

    stop = entry.stop
    record: dict[str, object] = {
        "branch": entry.branch,
        "kind": entry.kind.value,
        "origin": entry.origin.value,
        "status": entry.status.value,
        "start_commit": entry.start_commit,
        "k": entry.k,
        "opened_at": entry.opened_at,
        "from_branch": entry.from_branch,
        "stop": None if stop is None else {"cause": stop.cause.value, "reason": stop.reason, "at": stop.at},
    }
    if entry.node:
        record.update(node=entry.node, ended_there=entry.ended_there)
    return record


__all__ = [
    "QUOTA_POLICY_VERSION",
    "BranchEntry",
    "BranchOrigin",
    "BranchStatus",
    "BranchStop",
    "BranchStopped",
    "Roster",
    "RosterFull",
    "RoundSlots",
    "final_quota",
]
