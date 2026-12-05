# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which processes hold a GPU card, read from the kernel's own list of the processes that use the GPUs.

A measurement is only worth anything when nothing else runs on its cards. The kernel lists every process that has a
compute queue or resident memory on a GPU (the rule pack's ``kfd_process_listing``), and that list is what the ROCm tools
print as well, so it is read here directly: no tool whose output changes between releases, and no root.

A card is *held* by a process that has a queue on it or memory resident on it. A process that only opened the interface
(``rocminfo``, a monitor) holds nothing. Cards are numbered the way ``ROCR_VISIBLE_DEVICES`` numbers them, which is the
order of the GPU nodes of the kernel's topology; the card pool hands out the same numbers.

The probe says what it saw or why it cannot say: an answer of "nobody holds it" is only ever given for a list that was
read. It cannot say where ``/proc`` hides other accounts' processes, nor where the kernel's list is not there.

A container is shown only its own GPUs: the kernel refuses (permission denied) the ``gpu_id`` and ``properties`` of every
other GPU node, and the ROCm runtime leaves those nodes out when it numbers the cards. The probe does the same, so a card
is numbered among the GPUs this view can read, and every holder of such a card is still listed (the process list covers
the whole machine). A view that is refused every GPU node, a card it is asked about or the list itself is not one in
which nobody holds the cards: its reading is ``denied`` (the card guard calls it *unobservable*).

In a container with a pid namespace of its own the kernel names processes by their id in the host's namespace, and those
cannot be matched to what the container sees. The probe then does not name whose a holder is: it counts. Before a test
starts nothing may hold a card, so any holder is foreign. While it runs, each of its cards may have one process with
memory on it, the test's on that card, and on the card where a launcher of the test (a process of the test that holds
memory and started processes that hold their own) holds memory, a second one with no more than a launcher's memory
(:data:`LAUNCHER_VRAM`); every holder beyond that is foreign, unless every holder of the card pairs one to one, by its
memory, with a process of the test by what that process's open DRM files on the card's render node say it holds there (a
server and the processes it spawned, a rank of a server with several on each of its cards). Memory is the only evidence
on this path, the kernel's process ids being the host's and its records naming no process the container can see: a
process of the test that no holder pairs with does not count against the card. Every rank of a server with several
reports its memory on the render node of every card of the server, while the kernel lists it on its own card only, so
each process of the test pairs with one holder across all the cards, and the lone holders of the other cards pair first;
the holders of a card passed by a launcher's place keep the processes they pair with as well. A process of the test
pairs only on the card where it is expected to hold memory of its own: where it reports its most, which is the one card
of a process with memory on one card and the own card of a rank whose files say more there; of the processes that report
memory on several cards (the ranks of a server, whichever cards their files are on) at most one pairs on each card, as
each card is the own card of one; and on each card re-pairing adds no more than :data:`UNACCOUNTED_VRAM_TOLERANCE`: the
holders paired there are together no more than the tolerance further from the figures they pair with than each is from
the nearest figure it could pair with, unless the card pairs in full: every holder of the card and every process of the
test with memory on that card only pair there, and so does one of the processes that report memory on several cards
where any is expected there (at most one of them can), which memory cannot tell from the test's own holders each
drifting onto a neighbour's figure. A card whose holders are all the test's own and all listed is therefore not crowded
for the kernel's figures drifting from the files, whatever each one's drift within the tolerance and however close their
figures; nor is one whose holders each sit nearest their own process's figure. The bound refuses a card of the test only
where it does not pair in full, its own holders sit nearer another process's figure than their own and pairing them back
adds more than the tolerance (unless the card passes by a launcher's place). Memory alone leaves a window on a card with
several holders: while a process of the test is not paired with its own holder (the kernel does not list it yet, or
lists it more than the tolerance from what its files say), one foreign holder passes on that process's expected card,
and only there: on its one card, on a rank's own card, or, for a rank whose files do not say which card is its own, on
the card of the server none of the other ranks pairs on. With the test's own holders listed at what their files say, on
a card that does not pair in full, the foreign holder is within 1 GiB (twice the tolerance: the tolerance of the figure
nearest it, and the tolerance re-pairing may add) of what a process left free reports there, however many are left free
on the card; on a card that pairs in full, no re-pairing bound applies and it is within the tolerance for each holder of
the card of what the process it stands in for reports. Ranks whose files say as much on every card (a loading server)
can pass it on from card to card, up to 512 MiB further for each holder of each card it passes through, as a card that
pairs in full has no re-pairing bound of its own. Where the test's own holders drift from their files no fixed distance
holds: a re-pairing through such a holder can carry the foreign holder up to twice that holder's drift further; what
holds then is that each holder is within the tolerance of the figure it pairs with. A foreign holder that no process of
the test left free comes near is counted at any size on a card with several holders. None of this bounds the lone holder
of a card while the test runs: it is the one resident allowed there and passes at any size up to what the processes of
this container report on that card plus the tolerance, beyond which its memory is unaccounted for (below).
Beyond that pairing, what the test's processes report on a card's render node does not count as holders of that card: a
rank of a server with several reports its whole memory on every render node of the server, while the kernel lists it on
its own card only. A holder with almost no memory (:data:`NEGLIGIBLE_VRAM`) and no queue, such as a launcher that only
initialised the GPU, is not counted; nor is one with almost no memory and a queue whose process, by the kernel's id, holds
more on another of the cards read, such as a rank of a server copying to a peer card: it is that card's holder, counted
there. Memory on a card that no process the container sees accounts for is foreign as well
(:mod:`hyperloom.sandbox.drm_fdinfo`) when it is more than the tolerance for each holder of more than almost no memory
on the card (once on a card with none): the kernel lists each holder's memory a few hundred MiB off what its files say,
so a card whose holders are all the test's own is not reported for their summed drift, a server and a probe served
beside it each 300 MiB above their files among them. The allowance passes no holder the crowded rule refuses: every
holder beyond the test's own still counts as crowded unless it pairs with a process of the test as above, takes a
launcher's place, or is such a small context of a process that holds another card read. Processes that only opened the interface hold nothing and are not counted.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import NamedTuple

from hyperloom.common.env_safety import redact_secret_values
from hyperloom.common.outside_facts import (
    INITIAL_PID_NAMESPACE,
    KFD_NODE_GPU_ID,
    KFD_NODE_PROPERTIES,
    KFD_NODES,
    KFD_PROCESSES,
    KFD_QUEUE_GPU_ID,
    KFD_QUEUES,
    KFD_RENDER_MINOR_KEY,
    KFD_ROOT,
    KFD_VRAM_PREFIX,
    PID_NAMESPACE_LINK,
)
from hyperloom.sandbox import drm_fdinfo
from hyperloom.sandbox.launcher import LAUNCHER_SOURCE

__all__ = [
    "CARD_GUARD_ENV",
    "COMMAND_CHARS",
    "EXCESS_SETTLE_SEC",
    "KFD_PATH",
    "LAUNCHER_VRAM",
    "METHOD_CENSUS",
    "METHOD_CENSUS_FDINFO",
    "METHOD_PID_MATCH",
    "NEGLIGIBLE_VRAM",
    "PROC_PATH",
    "SANDBOX_TAG_ENV",
    "UNACCOUNTED_VRAM_TOLERANCE",
    "CardGuard",
    "CardReading",
    "Holder",
    "Intrusion",
    "OwnProcesses",
    "RenderClient",
    "card_guard",
    "own_sandbox_processes",
    "read_holders",
    "read_settled_holders",
    "read_listed",
]

#: The directory the kernel's list is under, and ``/proc``. :func:`read_holders` and :func:`read_listed` read these names
#: when they are called, not when they are defined, so a test points both at a tree of its own for every reader of the
#: machine at once (a test of the toolbox must not see the cards of the host it runs on).
KFD_PATH = Path(KFD_ROOT)
PROC_PATH = Path("/proc")
#: The environment variable every process of a sandbox carries, whatever it did to its parentage since.
SANDBOX_TAG_ENV = "E2B_SANDBOX_ID"
#: Names what the guard does with what the probe finds: the toolbox sets it for itself and for the runners it starts.
CARD_GUARD_ENV = "HYPERLOOM_CARD_GUARD"
#: How a reading told whose a holder is: by matching the kernel's process ids to ``/proc``; by counting the holders of a
#: card (a pid namespace of its own); and by counting them and setting the kernel's memory total of a card against what
#: the processes the reader sees hold.
METHOD_PID_MATCH = "pid-match"
METHOD_CENSUS = "census"
METHOD_CENSUS_FDINFO = "census+fdinfo"
#: Memory on a card the kernel lists and no process this reader sees holds, up to which, for each holder of the card, it
#: is not a foreign holder's: what a process allocates between the two reads, what the driver keeps for itself, and how far
#: the kernel's figure for a holder drifts from what its files say. It also bounds how far a holder may be from the figure
#: of the process of the test it pairs with.
UNACCOUNTED_VRAM_TOLERANCE = 512 << 20
#: Memory on a card up to which a holder has almost none: what a process keeps that opened the GPU and initialised the
#: runtime (a server's launcher beside its schedulers lists a few MiB and no queue). While a test runs such a holder does
#: not make a card crowded unless it has queues: a process that runs work on the card is counted however little it holds.
NEGLIGIBLE_VRAM = 32 << 20
#: Memory on a card up to which a holder beside a test's process may be that test's launcher, while the test runs and only
#: on the card where its launcher holds memory: a server's launcher that initialised its first card, which the kernel lists
#: with about 0.7 GiB there once that card's rank has its memory. A holder with more is a second resident.
LAUNCHER_VRAM = 1 << 30
#: How long a holder found on a card is read again before it counts (the reader of a reading reads again, here one read is
#: one look). A process that ended stays in the kernel's list, its queues gone and its memory still there, while the
#: driver frees that memory: a server that has exited can keep its whole allocation listed for seconds, which an
#: immediate second read still sees. The settle time leaves a margin.
EXCESS_SETTLE_SEC = 6.0
_SETTLE_STEP_SEC = 0.5
_GIB = 1 << 30
#: A command line is kept to this many characters: it names the process, it is not a record of its arguments.
COMMAND_CHARS = 160
#: How much of a command line the record of a crowded card keeps per process.
_DETAIL_COMMAND_CHARS = 80
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")
#: Text read from another process's files: what is not valid text is replaced, never raised on.
_LOSSY_TEXT = {"encoding": "utf-8", "errors": "replace"}
#: What a process that is gone while the list is read raises: the entry went with it, so it holds nothing.
_GONE = (FileNotFoundError, ProcessLookupError, NotADirectoryError)
_ZOMBIE = "Z"
_ROOT_ACCOUNT = 0
_HIDDEN_OPTION = "hidepid="
_NOT_HIDING = ("0", "off")
_PERMISSION_DENIED = "permission denied"


class CardGuard(str, Enum):
    """What is done about a process that holds a card.

    ``ENFORCE``, the default, refuses a result that was measured beside such a process, ends a test at the first look
    that finds one, and does not hand out a card some process holds. ``OBSERVE`` looks and records, and refuses nothing:
    a result is kept and says what was seen, a card is handed out and the log says who holds it.
    """

    OBSERVE = "observe"
    ENFORCE = "enforce"


def card_guard(environ: Mapping[str, str]) -> CardGuard:
    """The guard ``environ`` names (:data:`CARD_GUARD_ENV`); ``ENFORCE`` when it names none.

    Enforcing is the default since the probe was shown right on a GPU machine: no false ``foreign`` in tests that had no
    intruder, and every intruder, before a test and during one, caught by the next look.

    Raises:
        ValueError: When it names something that is not a guard: a misspelling must not read as either one.
    """
    named = environ.get(CARD_GUARD_ENV, "").strip()
    if not named:
        return CardGuard.ENFORCE
    try:
        return CardGuard(named)
    except ValueError:
        raise ValueError(f"{CARD_GUARD_ENV} is {named!r}, not one of {[guard.value for guard in CardGuard]}") from None


class _Unreadable(Exception):
    """The kernel's list cannot be read as the probe needs it; the message says why, and ``denied`` whether it is because
    this reader's view refuses it (permission denied) rather than because it is missing or malformed."""

    def __init__(self, message: str, *, denied: bool = False) -> None:
        super().__init__(message)
        self.denied = denied


@dataclass(frozen=True)
class Holder:
    """One process holding one card. ``command`` is the process's command line, shortened, with credentials masked and
    no environment; empty when it could not be read (and always, for a holder of a reading that could not match ids, as is
    ``pid``: then it is the id the host gives it). ``vram`` is the bytes resident on the card, ``queues`` the compute
    queues on it."""

    card: int
    pid: int
    command: str
    vram: int = 0
    queues: int = 0


@dataclass(frozen=True)
class Intrusion:
    """Something on a card that is not the test's. ``key`` tells one intrusion from another across looks, ``what`` says it
    and ``command`` names the process when the reading could."""

    key: tuple[str | int, ...]
    what: str
    command: str = ""


@dataclass(frozen=True)
class RenderClient:
    """An open DRM file on ``card``'s render node, of processes this reader sees (a census reading's, from their fdinfo):
    the video memory it holds and the ``(pid, command)`` of each process that has a descriptor of it, ids as this
    reader sees them and commands as :class:`Holder` keeps them (empty when unreadable)."""

    card: int
    vram: int
    processes: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class CardReading:
    """What the probe found on some cards: the processes that hold them, or why it cannot say (then there are none
    listed, and none were ruled out).

    ``method`` says how a holder's ownership can be told. ``unaccounted`` maps a card to the bytes of memory the kernel lists
    on it that no process the reader sees holds, and is empty when that could not be read (``accounting_gap`` says why).
    ``denied`` is set with ``unavailable`` when the reason is that this reader's view refuses the list (permission denied).
    ``render_clients`` are the open DRM files of the processes this reader sees on the cards' render nodes, read with
    ``unaccounted`` (empty with it).
    """

    holders: tuple[Holder, ...] = ()
    unavailable: str | None = None
    denied: bool = False
    method: str = METHOD_PID_MATCH
    unaccounted: Mapping[int, int] = field(default_factory=dict)
    accounting_gap: str | None = None
    render_clients: tuple[RenderClient, ...] = ()

    def held_cards(self) -> frozenset[int]:
        return frozenset(holder.card for holder in self.holders)

    def foreign(self, own: OwnProcesses) -> tuple[Holder, ...]:
        """The holders that are not ``own``'s."""
        return tuple(holder for holder in self.holders if not own.owns(holder.pid))

    def intrusions(
        self, own: OwnProcesses, *, before_test: bool, accounted: frozenset[tuple[int, int]] = frozenset()
    ) -> tuple[Intrusion, ...]:
        """What on the cards is not the test's: holders that are not ``own``'s when ids could be matched; otherwise any
        holder before the test starts, and while it runs a card with a process holding memory on it (see
        :func:`_has_memory`) beyond what the test may have there (see :meth:`_crowded`) or with more memory no process
        this reader sees accounts for than its holders' figures may drift (see :meth:`_excess_on`), unless every holder
        of memory on that card is among ``accounted`` (``(card, kernel id)`` pairs an earlier look found accounted for,
        see :meth:`accounted_holders`)."""
        if self.method == METHOD_PID_MATCH:
            return tuple(
                Intrusion(("pid", h.pid, h.card), f"pid {h.pid} on card {h.card}", h.command) for h in self.foreign(own)
            )
        if before_test:
            return tuple(_host_holder(holder) for holder in self.holders)
        return (*self._crowded(own), *self._unexplained(accounted))

    def accounted_holders(self) -> frozenset[tuple[int, int]]:
        """``(card, kernel id)`` of the holders of memory on each card whose memory the processes this reader sees
        account for, to within the tolerance for each holder (:meth:`_excess_on`): processes of this container. When one
        of them ends, the kernel lists its memory for a while after its descriptors closed; that memory is then
        unaccounted for, and it is still not a foreign holder's. Empty when the memory could not be set against the
        processes'."""
        return frozenset(
            (holder.card, holder.pid)
            for holder in self.holders
            if holder.vram > 0 and holder.card in self.unaccounted and not self._excess_on(holder.card)
        )

    def _excess_on(self, card: int) -> bool:
        """Whether more memory on ``card`` is unaccounted for than its holders' figures may drift: the tolerance
        (:data:`UNACCOUNTED_VRAM_TOLERANCE`) for each holder of more than almost no memory (:data:`NEGLIGIBLE_VRAM`) on
        the card, and once on a card with none, as the kernel lists each holder's memory a few hundred MiB off what its
        files say. A holder beyond the test's own still counts as crowded on its own (:meth:`_crowded`)."""
        holders = sum(1 for holder in self.holders if holder.card == card and holder.vram > NEGLIGIBLE_VRAM)
        return self.unaccounted.get(card, 0) > UNACCOUNTED_VRAM_TOLERANCE * max(1, holders)

    def _crowded(self, own: OwnProcesses) -> tuple[Intrusion, ...]:
        """Cards with a holder of memory that is not the test's own. The kernel's ids cannot be matched, so the holders of
        each card are counted against what the test may have on that card: one resident, its process on that card, and
        beside it one holder with a launcher's memory (:data:`LAUNCHER_VRAM`) on a card where one of the test's launchers
        (:meth:`_own_launchers`) holds memory on the render node. Each launcher is allowed so on one card only, the
        lowest-numbered one that needs it, as its runtime keeps its memory on its first card. Every holder beyond that is
        not the test's, unless each holder of the card is matched to a process of the test by what it holds on the card
        (:meth:`_own_memory`), to within :data:`UNACCOUNTED_VRAM_TOLERANCE` and one to one across all the cards (each
        process with one holder), with as many lone holders of the other cards and the holders of the cards that passed
        so before still matched (:func:`_pairs`): a server and the processes it spawned that each hold memory on the
        card, ranks of a server with several among them, are the test's, whatever their memory. The holders of a card
        that passes by a launcher's place and pair keep their processes for the cards after it (:func:`_still_paired`),
        so a rank there vouches for no holder elsewhere.

        Each process of the test pairs only on a card where it is expected to hold memory of its own
        (:func:`_own_cards`); of the processes that report memory on several cards (the ranks of a server, whichever
        cards their files are on) at most one pairs on each card; and on each card re-pairing adds no more than the
        tolerance: the holders paired there are together no more than the tolerance further from the figures they pair
        with than each is from the nearest figure it could pair with, unless the card pairs in full (every holder of the
        card and every single-card process there pair, and so does one of the several-card processes expected there,
        where any is), which memory cannot tell from the test's own holders each drifting onto a neighbour's figure. A
        card whose holders are all the test's own and all listed is not crowded, whatever each one's drift within the
        tolerance and however close their figures. Memory alone cannot tell a foreign holder from a process of the test
        that no holder pairs with: on a card with several holders, while one is not listed by the kernel, or listed more
        than the tolerance from what its files say, one foreign holder passes on its expected card, and on no other
        card: a single-card process's card, a rank's own card, or for ranks whose files say as much on every card, the
        card none of the server's other ranks pairs on. With the test's own holders listed at what their files say, that
        holder is within 1 GiB (twice the tolerance) of what a process left free reports there, however many are left
        free on the card, where the card does not pair in full; where it does, it is within the tolerance for each
        holder of the card of what the process it stands in for reports. Ranks whose files say as much on every card can
        pass it on from card to card, up to the tolerance further for each holder of each card it passes through. Where
        the test's own holders drift from their files no fixed distance holds: a re-pairing through such a holder can
        carry it up to twice that holder's drift further. The bound refuses a card of the test only where it does not
        pair in full, its own holders sit nearer another process's figure than their own and pairing them back adds more
        than the tolerance, unless the card passes by a launcher's place. A card with one holder is not looked at here:
        its lone holder passes at any size up to what the processes of this container report on the card plus the
        tolerance (:meth:`_excess_on`).
        A holder with almost no memory on a card whose process, by the kernel's id, holds more on another card read
        (:func:`_holding_elsewhere`) is that card's holder, counted there, and is not a holder of this one.

        The test's open DRM files on a card's render node do not raise what is allowed there: each rank of a server with
        several reports its whole memory on every render node of the server, while the kernel lists it on its own card
        only."""
        launchers = self._own_launchers(own)
        spare = len(launchers)
        memory = self._own_memory(own)
        elsewhere = _holding_elsewhere(self.holders)
        residents = {
            card: [
                holder
                for holder in self.holders
                if holder.card == card
                and _has_memory(holder)
                and (holder.vram > NEGLIGIBLE_VRAM or not elsewhere(holder))
            ]
            for card in sorted(self.held_cards())
        }
        alone = [listed[0] for listed in residents.values() if len(listed) == 1]
        paired: list[Holder] = []
        alone_paired = _pairs(alone, memory)
        found = []
        for card, resident in residents.items():
            if len(resident) <= 1:
                continue
            if _pairs([*alone, *paired, *resident], memory) == alone_paired + len(paired) + len(resident):
                paired.extend(resident)
                continue
            if spare and len(resident) == 2 and self._launcher_beside(card, resident, launchers):
                spare -= 1
                paired.extend(_still_paired(resident, [*alone, *paired], alone_paired + len(paired), memory))
                continue
            named = ", ".join(f"host pid {h.pid} with {h.vram / _GIB:.1f} GiB" for h in resident)
            found.append(
                Intrusion(
                    ("crowded", card),
                    f"{len(resident)} processes with memory on card {card} at once ({named}); "
                    f"{self._describe_render_users(self._render_users(card, own))}",
                )
            )
        return tuple(found)

    def _launcher_beside(self, card: int, resident: Sequence[Holder], launchers: frozenset[int]) -> bool:
        """Whether a holder of ``card`` has a launcher's memory and one of ``launchers`` holds memory on its render
        node."""
        return any(holder.vram <= LAUNCHER_VRAM for holder in resident) and any(
            client.card == card and client.vram > NEGLIGIBLE_VRAM and pid in launchers
            for client in self.render_clients
            for pid, _ in client.processes
        )

    def _own_memory(self, own: OwnProcesses) -> dict[int, dict[int, int]]:
        """What each of ``own``'s processes holds on each card, by its open DRM files on that card's render node: the
        sum of what they say, kept where it is more than almost none (:data:`NEGLIGIBLE_VRAM`), keyed by process.

        A render node is one card's (the topology names the node of each card), so a process's files on it say what it
        reports on that card: a rank of a server with several has files on every render node of the server and has an
        entry for each card. Processes that share an open file (a child forked after its parent opened the GPU) are one
        process here, with what their files say once, as the kernel lists only the one that opened it; such a group
        counts only when every process in it is ``own``'s. Empty when the descriptors were not read (the reading then
        has no render clients)."""
        group: dict[int, int] = {}

        def root(pid: int) -> int:
            while group.setdefault(pid, pid) != pid:
                pid = group[pid]
            return pid

        for client in self.render_clients:
            first = root(client.processes[0][0])
            for pid, _ in client.processes[1:]:
                other = root(pid)
                if other != first:
                    group[other] = first
        memory: dict[int, dict[int, int]] = {}
        owned: dict[int, bool] = {}
        for client in self.render_clients:
            key = root(client.processes[0][0])
            on = memory.setdefault(key, {})
            on[client.card] = on.get(client.card, 0) + client.vram
            owned[key] = owned.get(key, True) and all(own.owns(pid) for pid, _ in client.processes)
        return {
            key: {card: vram for card, vram in on.items() if vram > NEGLIGIBLE_VRAM}
            for key, on in sorted(memory.items())
            if owned[key]
        }

    def _own_launchers(self, own: OwnProcesses) -> frozenset[int]:
        """The test's processes that hold memory on a render node and started a process that holds memory through an open
        DRM file of its own (a server's launcher above its ranks). A child forked after its parent opened the GPU shares
        the parent's file, so it makes no launcher of its parent."""
        if self.method != METHOD_CENSUS_FDINFO:
            return frozenset()
        clients = [
            frozenset(pid for pid, _ in client.processes if own.owns(pid))
            for client in self.render_clients
            if client.vram > NEGLIGIBLE_VRAM
        ]
        holding: frozenset[int] = frozenset().union(*clients)
        return frozenset(
            parent
            for parent in holding
            if any(
                parent not in pids and any(_descends(own.procfs, pid, frozenset({parent})) for pid in pids)
                for pids in clients
            )
        )

    def _render_users(self, card: int, own: OwnProcesses) -> tuple[_RenderUser, ...]:
        """The processes of this container with more than almost no memory (:data:`NEGLIGIBLE_VRAM`) on ``card``'s render
        node, each marked whether it is ``own``'s; none when the descriptors were not read."""
        if self.method != METHOD_CENSUS_FDINFO:
            return ()
        return tuple(
            _RenderUser(pid, command, client.vram, own.owns(pid))
            for client in self.render_clients
            if client.card == card and client.vram > NEGLIGIBLE_VRAM
            for pid, command in client.processes
        )

    def _describe_render_users(self, users: Sequence[_RenderUser]) -> str:
        """``users``, each with its id, whether it is the test's, its memory and command, for the record of a crowded card;
        or why there are none."""
        if self.method != METHOD_CENSUS_FDINFO:
            gap = f" ({self.accounting_gap})" if self.accounting_gap else ""
            return f"the render node's descriptors were not read{gap}"
        if not users:
            return "no process of this container has memory on its render node"
        return "this container's processes with memory on its render node: " + "; ".join(
            f"pid {user.pid} ({'the test' if user.own else 'not the test'}) with {user.vram / _GIB:.1f} GiB"
            + (f": {user.command[:_DETAIL_COMMAND_CHARS]}" if user.command else "")
            for user in users
        )

    def _unexplained(self, accounted: frozenset[tuple[int, int]]) -> tuple[Intrusion, ...]:
        found = []
        for card, extra in sorted(self.unaccounted.items()):
            resident = {(card, holder.pid) for holder in self.holders if holder.card == card and holder.vram > 0}
            if self._excess_on(card) and not (resident and resident <= accounted):
                found.append(
                    Intrusion(
                        ("unaccounted", card),
                        f"{extra / _GIB:.1f} GiB on card {card} that no process this container sees accounts for",
                    )
                )
        return tuple(found)


class _RenderUser(NamedTuple):
    """A process of this container with memory on a card's render node: its id here, command and memory, and whether it
    is the test's own."""

    pid: int
    command: str
    vram: int
    own: bool


def _has_memory(holder: Holder) -> bool:
    """Whether ``holder`` counts toward a crowded card: it has more than almost no memory on it (:data:`NEGLIGIBLE_VRAM`),
    or it has some memory and runs work there (queues)."""
    return holder.vram > NEGLIGIBLE_VRAM or (holder.vram > 0 and holder.queues > 0)


def _holding_elsewhere(holders: Sequence[Holder]) -> Callable[[Holder], bool]:
    """Whether a holder's process, by the kernel's id, holds more than almost no memory (:data:`NEGLIGIBLE_VRAM`) on
    another of the cards read. A rank of a server keeps a context with almost no memory on each peer card of the server
    and may run work there (a copy to a peer), so the kernel lists it there with a queue beside that card's own rank: it
    is the same process as the holder of its own card, which is counted there, and not a second holder of this one."""
    holding: dict[int, set[int]] = {}
    for holder in holders:
        if holder.vram > NEGLIGIBLE_VRAM:
            holding.setdefault(holder.pid, set()).add(holder.card)
    return lambda holder: bool(holding.get(holder.pid, set()) - {holder.card})


def _own_cards(on: Mapping[int, int]) -> frozenset[int]:
    """The cards where a process of the test that reports ``on`` (what it holds on each card) is expected to hold memory
    of its own: the cards where it reports its most, to within :data:`NEGLIGIBLE_VRAM`. A process with memory on one
    card has that card; a rank of a server with several, whose files say on its own card more than on the others, has
    its own card; and a rank whose files say as much on every card of the server (while it loads, or as each rank reads
    at once) has every one of them, of which it is the server's rank on one only (:func:`_pairs`)."""
    top = max(on.values(), default=0)
    return frozenset(card for card, vram in on.items() if top - vram <= NEGLIGIBLE_VRAM)


def _pairs(holders: Sequence[Holder], memory: Mapping[int, Mapping[int, int]]) -> int:
    """How many of ``holders`` pair at most with the processes of ``memory`` (what each process of the test holds on
    each card, see :meth:`CardReading._own_memory`), by three rules checked holder by holder: a holder pairs with a
    process that holds memory on its card within :data:`UNACCOUNTED_VRAM_TOLERANCE` of the holder's, on a card where
    that process is expected to hold its own (:func:`_own_cards`); each process pairs with one holder across all cards,
    as the kernel lists a rank of a server with several on its own card only while it reports its memory on every card
    of the server; and of the processes that report memory on several cards (the ranks of a server, whichever cards
    their files are on) at most one pairs on each card, as each card is the own card of one rank only. So a process that
    no holder pairs with vouches for a holder only on a card where it is expected: a process with memory on one card on
    that card, a rank on its own card, and a rank whose files do not say which card is its own on a card none of the
    other ranks pairs on.

    On each card re-pairing also adds no more than the tolerance (:func:`_card_pairs`): the holders paired there are
    together no more than the tolerance further from the figures they pair with than each is from the nearest figure it
    could pair with, unless the card pairs in full (every holder of the card and every single-card process there pair,
    and so does one of the several-card processes expected there, where any is), so a card whose holders are all the
    test's own and all listed pairs whatever each one's drift within the tolerance. On a card with several holders, with
    the test's own holders at their files, a foreign holder stays within twice the tolerance of a process left free on
    its card, however many are left free there, where the card does not pair in full, and within the tolerance for each
    holder of the card of the process it stands in for where it does; a rank whose files say as much on every card
    passes it on up to the tolerance further for each holder of each card it passes through; where the test's own
    holders drift from their files no fixed distance holds. A card's lone holder is not bounded by this
    (:meth:`CardReading._crowded` does not look at it). The count is exact: each card's pairings are tried in full and
    the cards are joined over the sets of several-card processes they use (the holders and processes of a round are
    few)."""
    expected = {process: _own_cards(on) for process, on in memory.items()}
    states: dict[frozenset[int], int] = {frozenset(): 0}
    for card in sorted({holder.card for holder in holders}):
        vrams = [holder.vram for holder in holders if holder.card == card]
        options = _card_options(card, vrams, memory, expected)
        joined: dict[frozenset[int], int] = {}
        for used, count in states.items():
            for process, more in options.items():
                if process not in used:
                    key = used if process is None else used | {process}
                    joined[key] = max(joined.get(key, -1), count + more)
        states = joined
    return max(states.values(), default=0)


def _card_options(
    card: int, vrams: Sequence[int], memory: Mapping[int, Mapping[int, int]], expected: Mapping[int, frozenset[int]]
) -> dict[int | None, int]:
    """The most holders of ``card``, with ``vrams``, that pair there (see :func:`_pairs`): under ``None`` with the
    single-card processes of the test only, and under each process that reports memory on several cards and is
    ``expected`` on ``card`` with that process pairing one of them as well. A process under which none pair is left
    out."""
    alone = [on[card] for on in memory.values() if len(on) == 1 and card in on]
    figures = [*alone, *(on[card] for process, on in memory.items() if len(on) > 1 and card in expected[process])]
    nearest = [min((abs(vram - figure) for figure in figures), default=0) for vram in vrams]
    ranks = len(figures) > len(alone)
    options: dict[int | None, int] = {None: _card_pairs(vrams, nearest, alone, 0, complete=not ranks)}
    for process, on in memory.items():
        if len(on) == 1 or card not in expected[process]:
            continue
        for index, vram in enumerate(vrams):
            if abs(vram - on[card]) > UNACCOUNTED_VRAM_TOLERANCE:
                continue
            rest = _card_pairs(
                [*vrams[:index], *vrams[index + 1 :]],
                [*nearest[:index], *nearest[index + 1 :]],
                alone,
                abs(vram - on[card]) - nearest[index],
                complete=True,
            )
            options[process] = max(options.get(process, 0), rest + 1)
    return options


def _card_pairs(
    vrams: Sequence[int], nearest: Sequence[int], figures: Sequence[int], added: int, *, complete: bool
) -> int:
    """How many of the holders of one card with ``vrams`` pair at most, one to one, with the single-card processes of
    the test that report ``figures`` there, each within :data:`UNACCOUNTED_VRAM_TOLERANCE`, while what re-pairing adds
    stays within the tolerance: how much further each paired holder is from the figure it pairs with than from the
    nearest figure it could pair with on the card (``nearest``, by holder), summed with ``added`` (a pairing made
    already on the card, itself within the tolerance). Pairing none keeps it so.

    A pairing that leaves no holder of the card and none of ``figures`` over, where ``complete`` (no process that reports
    memory on several cards is expected on the card, or one of them pairs there already: at most one can), is not
    bounded by what re-pairing
    adds: memory cannot tell it from the test's own holders each drifting onto a neighbour's figure, which is what the
    holders of a card that are all the test's own and all listed read as."""
    best = 0

    def search(index: int, free: tuple[int, ...], count: int, more: int) -> None:
        nonlocal best
        whole = complete and count == index and len(free) == len(vrams) - index
        if (more > UNACCOUNTED_VRAM_TOLERANCE and not whole) or count + len(vrams) - index <= best:
            return
        if index == len(vrams):
            best = count
            return
        vram = vrams[index]
        for at, figure in enumerate(free):
            if abs(vram - figure) <= UNACCOUNTED_VRAM_TOLERANCE:
                search(index + 1, free[:at] + free[at + 1 :], count + 1, more + abs(vram - figure) - nearest[index])
        search(index + 1, free, count, more)

    search(0, tuple(figures), 0, added)
    return best


def _still_paired(
    resident: Sequence[Holder], kept: Sequence[Holder], count: int, memory: Mapping[int, Mapping[int, int]]
) -> list[Holder]:
    """The holders of ``resident``, largest first, that pair (:func:`_pairs`) beside ``kept``, of which ``count`` pair,
    and beside each other: what a card passed by a launcher's place takes from the test's processes, so that a process
    whose holder is on that card cannot vouch for a holder of another card."""
    taken: list[Holder] = []
    for holder in sorted(resident, key=lambda h: -h.vram):
        if _pairs([*kept, *taken, holder], memory) == count + len(taken) + 1:
            taken.append(holder)
    return taken


def _descends(procfs: Path, pid: int, roots: frozenset[int]) -> bool:
    """Whether ``pid`` is one of ``roots`` or under one of them, however deep."""
    seen: set[int] = set()
    while pid > 1 and pid not in seen:
        if pid in roots:
            return True
        seen.add(pid)
        stat = _stat(procfs, pid)
        if stat is None:
            return False
        pid = stat[1]
    return False


def _host_holder(holder: Holder) -> Intrusion:
    detail = f"{holder.vram / _GIB:.1f} GiB resident, {holder.queues} queues"
    return Intrusion(("host-pid", holder.pid, holder.card), f"host pid {holder.pid} on card {holder.card} ({detail})")


@dataclass(frozen=True)
class OwnProcesses:
    """The processes that belong to a test: those under ``roots`` however deep, and any process whose environment holds
    ``tag`` (``NAME=value``), which a process that detached from its parent still carries."""

    roots: frozenset[int]
    tag: str = ""
    procfs: Path = PROC_PATH

    def owns(self, pid: int) -> bool:
        return _descends(self.procfs, pid, self.roots) or self._tagged(pid)

    def _tagged(self, pid: int) -> bool:
        if not self.tag:
            return False
        try:
            environment = (self.procfs / str(pid) / "environ").read_bytes()
        except OSError:
            return False
        return self.tag.encode() in environment.split(b"\0")


def own_sandbox_processes(
    environ: Mapping[str, str], *, pid: int | None = None, procfs: Path = PROC_PATH
) -> OwnProcesses:
    """The processes of the sandbox that process ``pid`` (this one) runs in: what runs under it, what runs under the
    launcher that started it (a child subreaper, so a process that detached is still under it) and what carries the
    sandbox's tag."""
    me = os.getpid() if pid is None else pid
    roots = {me}
    seen = {me}
    stat = _stat(procfs, me)
    while stat is not None and stat[1] > 1 and stat[1] not in seen:
        parent = stat[1]
        seen.add(parent)
        if _is_launcher(procfs, parent):
            roots.add(parent)
        stat = _stat(procfs, parent)
    sandbox = environ.get(SANDBOX_TAG_ENV, "")
    return OwnProcesses(frozenset(roots), f"{SANDBOX_TAG_ENV}={sandbox}" if sandbox else "", procfs)


def _is_launcher(procfs: Path, pid: int) -> bool:
    try:
        arguments = (procfs / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return LAUNCHER_SOURCE.encode() in arguments


def _stat(procfs: Path, pid: int) -> tuple[str, int] | None:
    """``(state, parent pid)`` of a process, or ``None`` when it is gone."""
    try:
        text = (procfs / str(pid) / "stat").read_text(**_LOSSY_TEXT)
        fields = text.rsplit(")", 1)[-1].split()
        return fields[0], int(fields[1])
    except (OSError, ValueError, IndexError):
        return None


def _command(procfs: Path, pid: int) -> str:
    """The command line of a process, cleaned for a record: no control characters, credentials masked, shortened."""
    try:
        raw = (procfs / str(pid) / "cmdline").read_bytes()
        if not raw:
            raw = b"[" + (procfs / str(pid) / "comm").read_bytes().strip() + b"]"
    except OSError:
        return ""
    text = redact_secret_values(raw.decode(**_LOSSY_TEXT).replace("\0", " "))
    return _CONTROL_CHARS.sub(" ", text).strip()[:COMMAND_CHARS]


def _read_int(path: Path) -> int | None:
    """The number in a file of the kernel's list; ``None`` when the entry went away while it was read."""
    try:
        return int(path.read_text(encoding="ascii").strip())
    except _GONE:
        return None
    except PermissionError as exc:
        raise _Unreadable(f"{path} cannot be read: {_PERMISSION_DENIED}", denied=True) from exc
    except (OSError, ValueError) as exc:
        raise _Unreadable(f"{path} does not hold a number ({type(exc).__name__})") from exc


def _hides_processes(procfs: Path) -> bool:
    """Whether ``procfs`` is mounted so that this account does not see the processes of others."""
    if os.geteuid() == _ROOT_ACCOUNT:
        return False
    for line in (procfs / "self" / "mountinfo").read_text(**_LOSSY_TEXT).splitlines():
        kind, _, rest = line.partition(" - ")[2].partition(" ")
        if kind != "proc":
            continue
        for option in rest.rpartition(" ")[2].split(","):
            if option.startswith(_HIDDEN_OPTION) and option[len(_HIDDEN_OPTION) :] not in _NOT_HIDING:
                return True
    return False


class _PidView(Enum):
    """What this reader's ``/proc`` shows of the processes the kernel's list names."""

    HOST = "host"
    OWN_NAMESPACE = "own namespace"
    HIDDEN = "hidden"


def _driver_absent(kfd: Path) -> str | None:
    if (kfd / KFD_PROCESSES).is_dir():
        return None
    return f"{kfd / KFD_PROCESSES} is not there: no AMD GPU driver is loaded in this machine or container"


def _pid_view(procfs: Path) -> _PidView:
    """Whether the kernel's process ids can be matched to ``procfs``: they can in the host's pid namespace unless ``procfs``
    hides other accounts' processes; in a namespace of its own they cannot be matched at all.

    Raises:
        OSError: When the namespace or the mount options cannot be read.
    """
    namespace = os.readlink(procfs / PID_NAMESPACE_LINK)
    if namespace != INITIAL_PID_NAMESPACE:
        return _PidView.OWN_NAMESPACE
    return _PidView.HIDDEN if _hides_processes(procfs) else _PidView.HOST


class _GpuNode(NamedTuple):
    """A GPU of the kernel's topology: its node number and the id the kernel's process list names it by."""

    node: int
    gpu_id: int


class _Topology(NamedTuple):
    """The GPUs of the topology this reader can read, in the order the runtime numbers them, and how many GPU nodes its
    view refuses."""

    gpus: list[_GpuNode]
    denied: int


def _gpu_nodes(kfd: Path) -> _Topology:
    """The GPUs of the topology, in the order the runtime numbers them: the nodes that are not a CPU, by node number,
    leaving out those this reader's view refuses (another container's GPUs), as the runtime does.

    Raises:
        _Unreadable: When the topology cannot be listed, a node goes away, or every GPU node is refused (``denied``).
    """
    try:
        nodes = sorted(int(entry.name) for entry in (kfd / KFD_NODES).iterdir() if entry.name.isdigit())
    except OSError as exc:
        raise _Unreadable(f"the GPU topology of {kfd} cannot be listed ({type(exc).__name__})") from exc
    found = []
    denied = 0
    for node in nodes:
        try:
            gpu_id = _read_int(kfd / KFD_NODES / str(node) / KFD_NODE_GPU_ID)
        except _Unreadable as exc:
            if not exc.denied:
                raise
            denied += 1
            continue
        if gpu_id is None:
            raise _Unreadable(f"node {node} of the GPU topology went away while it was read")
        if gpu_id:
            found.append(_GpuNode(node, gpu_id))
    if denied and not found:
        raise _Unreadable(
            f"every one of the {denied} GPU nodes of {kfd} is refused to this view: {_PERMISSION_DENIED}", denied=True
        )
    return _Topology(found, denied)


def _render_minor(kfd: Path, node: int) -> int | None:
    """The minor of the render node of a GPU's topology node, or ``None`` when its properties do not say."""
    try:
        text = (kfd / KFD_NODES / str(node) / KFD_NODE_PROPERTIES).read_text(**_LOSSY_TEXT)
    except OSError:
        return None
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if key == KFD_RENDER_MINOR_KEY:
            return int(value) if value.strip().isdigit() and int(value) > 0 else None
    return None


@dataclass(frozen=True)
class _Holding:
    """What one process has on one card: the bytes resident there and the compute queues on it."""

    vram: int
    queues: int


def _holdings(process: Path, card_of: dict[int, int]) -> dict[int, _Holding]:
    """What the process has on the cards among ``card_of`` (kernel id to card); a card it has neither memory nor a queue on
    is not in the answer."""
    vram: dict[int, int] = {}
    queues: dict[int, int] = {}
    for name in _listing(process):
        suffix = name[len(KFD_VRAM_PREFIX) :]
        if name.startswith(KFD_VRAM_PREFIX) and suffix.isdigit() and int(suffix) in card_of:
            vram[card_of[int(suffix)]] = _read_int(process / name) or 0
    for queue in _listing(process / KFD_QUEUES):
        gpu_id = _read_int(process / KFD_QUEUES / queue / KFD_QUEUE_GPU_ID)
        if gpu_id in card_of:
            queues[card_of[gpu_id]] = queues.get(card_of[gpu_id], 0) + 1
    return {
        card: _Holding(vram.get(card, 0), queues.get(card, 0))
        for card in sorted(vram.keys() | queues.keys())
        if vram.get(card, 0) > 0 or queues.get(card, 0) > 0
    }


def _listing(directory: Path) -> list[str]:
    try:
        return [entry.name for entry in directory.iterdir()]
    except _GONE:
        return []
    except PermissionError as exc:
        raise _Unreadable(f"{directory} cannot be listed: {_PERMISSION_DENIED}", denied=True) from exc


def _live(procfs: Path, pid: int) -> bool:
    """Whether the process is there and has not died (a dead process holds nothing, however long its entry lingers)."""
    stat = _stat(procfs, pid)
    return stat is not None and stat[0] != _ZOMBIE


def read_settled_holders(cards: Sequence[int], *, kfd: Path | None = None, procfs: Path | None = None) -> CardReading:
    """:func:`read_holders`, read again every 0.5 s while a card holds more memory than nothing accounts for may drift
    (:meth:`CardReading._excess_on`), until the excess is gone or ``EXCESS_SETTLE_SEC`` has passed; the last reading
    decides. For a reader that does not settle a reading itself (the pool, before it hands a card out): a process that
    ended (a test's server, as it stops) keeps its memory listed for a few seconds after it is gone from ``/proc``. The
    card watch settles its own looks and reads with :func:`read_holders`, so one look has one budget."""
    reading = read_holders(cards, kfd=kfd, procfs=procfs)
    deadline = time.monotonic() + EXCESS_SETTLE_SEC
    while _has_excess(reading) and time.monotonic() < deadline:
        time.sleep(_SETTLE_STEP_SEC)
        reading = read_holders(cards, kfd=kfd, procfs=procfs)
    return reading


def _has_excess(reading: CardReading) -> bool:
    return any(reading._excess_on(card) for card in reading.unaccounted)


def read_holders(cards: Sequence[int], *, kfd: Path | None = None, procfs: Path | None = None) -> CardReading:
    """The processes that hold any of ``cards``, or why that cannot be said; ``kfd`` and ``procfs`` are
    :data:`KFD_PATH` and :data:`PROC_PATH` unless given.

    ``cards`` are numbered the way ``ROCR_VISIBLE_DEVICES`` numbers them. A card the kernel does not list as a GPU makes
    the whole reading unavailable: a card that is not there is not a card nobody holds. In a pid namespace of its own the
    holders are counted, not named (see the module's description).
    """
    kfd = KFD_PATH if kfd is None else kfd
    procfs = PROC_PATH if procfs is None else procfs
    absent = _driver_absent(kfd)
    if absent is not None:
        return CardReading(unavailable=absent)
    try:
        view = _pid_view(procfs)
    except OSError as exc:
        return CardReading(
            unavailable=f"the pid namespace or the mount options of {procfs} cannot be read ({type(exc).__name__})"
        )
    if view is _PidView.HIDDEN:
        return CardReading(
            unavailable=f"{procfs} hides the processes of other accounts from this one, so a process on a card may not be seen"
        )
    try:
        selected = _selected(kfd, cards)
        if view is _PidView.OWN_NAMESPACE:
            return _census_once(kfd, procfs, selected)
        return CardReading(
            holders=_holders(kfd, procfs, {gpu.gpu_id: card for card, gpu in selected.items()}, named=True)
        )
    except _Unreadable as exc:
        return CardReading(unavailable=str(exc), denied=exc.denied)
    except OSError as exc:
        return CardReading(unavailable=f"the kernel's list cannot be read ({type(exc).__name__}: {exc.strerror})")


def read_listed(cards: Sequence[int], *, kfd: Path | None = None) -> CardReading:
    """Every process the kernel lists with memory or a queue on any of ``cards``, running or ended, or why that cannot be
    said. A process that ended stays listed with its memory until the driver has freed it, and a card is free for the next
    holder only once nothing is listed on it. The holders are not named: ``pid`` is the kernel's id and the reading's
    ``method`` is :data:`METHOD_CENSUS`. ``kfd`` is :data:`KFD_PATH` unless given."""
    kfd = KFD_PATH if kfd is None else kfd
    absent = _driver_absent(kfd)
    if absent is not None:
        return CardReading(unavailable=absent)
    try:
        selected = _selected(kfd, cards)
        card_of = {gpu.gpu_id: card for card, gpu in selected.items()}
        return CardReading(holders=_holders(kfd, PROC_PATH, card_of, named=False), method=METHOD_CENSUS)
    except _Unreadable as exc:
        return CardReading(unavailable=str(exc), denied=exc.denied)
    except OSError as exc:
        return CardReading(unavailable=f"the kernel's list cannot be read ({type(exc).__name__}: {exc.strerror})")


def _selected(kfd: Path, cards: Sequence[int]) -> dict[int, _GpuNode]:
    """The GPU of the topology each of ``cards`` is.

    Raises:
        _Unreadable: When a card is not among the GPUs the kernel lists: a card that is not there is not a free one. It is
            ``denied`` when this view is refused GPU nodes, one of which may be that card.
    """
    gpus, denied = _gpu_nodes(kfd)
    missing = [card for card in cards if not 0 <= card < len(gpus)]
    if missing and denied:
        raise _Unreadable(
            f"card(s) {missing} are not among the {len(gpus)} GPUs this view can read ({denied} more are refused to it: "
            f"{_PERMISSION_DENIED})",
            denied=True,
        )
    if missing:
        raise _Unreadable(f"card(s) {missing} are not among the {len(gpus)} GPUs the kernel lists")
    return {card: gpus[card] for card in cards}


def _holders(kfd: Path, procfs: Path, card_of: dict[int, int], *, named: bool) -> tuple[Holder, ...]:
    """The holders of the cards among ``card_of``; ``named`` when the kernel's process ids are this reader's own, so a
    process that is not alive is left out and the live ones are given their command lines."""
    try:
        pids = sorted(int(entry.name) for entry in (kfd / KFD_PROCESSES).iterdir() if entry.name.isdigit())
    except PermissionError as exc:
        raise _Unreadable(f"the process list of {kfd} cannot be read: {_PERMISSION_DENIED}", denied=True) from exc
    except OSError as exc:
        raise _Unreadable(f"the process list of {kfd} cannot be read ({type(exc).__name__})") from exc
    found = []
    for pid in pids:
        for card, holding in sorted(_holdings(kfd / KFD_PROCESSES / str(pid), card_of).items()):
            if not named:
                found.append(Holder(card, pid, "", holding.vram, holding.queues))
            elif _live(procfs, pid):
                found.append(Holder(card, pid, _command(procfs, pid), holding.vram, holding.queues))
    return tuple(found)


def _census_once(kfd: Path, procfs: Path, selected: Mapping[int, _GpuNode]) -> CardReading:
    """One look of the census. The kernel's list is read before the processes' descriptors, so memory a process takes in
    between shows in the descriptors and not as an excess. A look is not read again here: an excess that a process which
    ended still leaves listed is the reader's to read again (the card watch's own settle, or
    :func:`read_settled_holders`), each for up to ``EXCESS_SETTLE_SEC``."""
    holders = _holders(kfd, procfs, {gpu.gpu_id: card for card, gpu in selected.items()}, named=False)
    minors = {card: _render_minor(kfd, gpu.node) for card, gpu in selected.items()}
    if any(minor is None for minor in minors.values()):
        return CardReading(holders, method=METHOD_CENSUS, accounting_gap="a GPU of the topology lists no render node")
    try:
        clients = drm_fdinfo.clients_by_render_minor(procfs, {minor for minor in minors.values() if minor is not None})
    except drm_fdinfo.FdinfoUnreadable as exc:
        return CardReading(holders, method=METHOD_CENSUS, accounting_gap=str(exc))
    seen = {minor: sum(client.vram for client in listed) for minor, listed in clients.items()}
    listed = {card: sum(h.vram for h in holders if h.card == card) for card in selected}
    unaccounted = {card: max(0, listed[card] - seen.get(minor or 0, 0)) for card, minor in minors.items()}
    render_clients = tuple(
        RenderClient(card, client.vram, tuple((pid, _command(procfs, pid)) for pid in client.pids))
        for card, minor in sorted(minors.items())
        for client in clients.get(minor or 0, ())
        if client.vram > 0
    )
    return CardReading(holders, method=METHOD_CENSUS_FDINFO, unaccounted=unaccounted, render_clients=render_clients)
