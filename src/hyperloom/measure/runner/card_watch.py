# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner's watch on its own cards: nothing but the test may hold them, before it starts, while it runs and after it ends.

A throughput measured on a card another process was using is not the candidate's number, and nothing in the result would
say so. The runner therefore reads who holds its cards (:mod:`hyperloom.sandbox.card_occupancy`) before the test starts,
at a fixed interval while it runs, and once more when it has ended. A holder that is not a process of this sandbox is
remembered with the time it was first seen. Before the test, a holder is read again for up to ``EXCESS_SETTLE_SEC`` and
counts only if it is still there: the previous test's server, as it exits, stays listed for a few seconds. While the test
runs and after it, what the first read of a look finds is always remembered; an enforcing guard reads the cards again for
up to ``EXCESS_SETTLE_SEC`` from that read, and a holder gone by then (a short-lived process that opened a card for a
moment, the test's own process as it exits) refuses nothing: the signed result says ``clean`` for it and the runner's note
names what the first read saw, the card and when. That is the one re-read: :func:`card_occupancy.read_holders` reads
once.

While the test runs and after it, the test's own server stops: its descriptors close and the kernel still lists its memory
for as long as the driver takes to free it, which can be longer for hundreds of GiB. In a pod
that memory is then accounted for by no process the container sees, as a foreign holder's would be. The watch therefore
remembers every holder a look found accounted for on a card (the test's own) and does not count memory on a card all of
whose holders it remembers; a holder it never saw accounted for, or a second one, still counts, however long the first one
takes to go.

What is done about it is the card guard's say. Enforcing, which is the default, the result is refused as
``foreign_process_on_card``: an infrastructure failure, whatever the test itself did, because a failure it showed may be the
intruder's doing as much as a number may. A holder first seen by the look after a test that completed, its measured work
done and its server stopped, refuses nothing: no look found it while the test measured, and the kept result says it was
seen (the signed result says ``foreign`` and the runner leaves a note); after a test that failed it refuses as before, as
it may be the failure's cause. The first look during the test that finds such a process, and still finds it when it reads
again, ends the test then, as
a boot limit does, rather than at its end: a test that runs beside another process's matrix multiply is slowed many times
over, and would otherwise run its whole course before it could be refused. Observing, nothing is refused and the test runs
to its end: the signed result says ``foreign`` with the process, the card and when, and the runner leaves a note.

Where the probe cannot say who holds the cards (no driver list, ``/proc`` hiding other accounts' processes), the test goes
on in both modes and the signed result says ``unknown`` and why; it is never written as clean. Where the runner's view of
the machine refuses it the list for its cards (a container that is shown no GPU node, not its card's, or no process list),
the result is ``unobservable`` and why: enforcing, it is refused as ``cards_unobservable`` before the test starts while
:data:`REFUSE_UNOBSERVABLE` is set, and kept with a note when it is not; observing, it is kept with a note. In a pid namespace of its
own the probe counts instead of naming (before the test nothing may hold a card; during it one process may hold memory
on each, and beside it, on the one card where a launcher of the test's server holds memory, one with no more than a
launcher's memory, not counting one with a few MiB and no queue; more than that only when every holder of the card pairs
one to one, by memory within 512 MiB, with a process of the test by what its open DRM files on that card's render node
say it holds there, such as a server and the processes it spawned, a rank of a server with several on each of its cards,
each process of the test pairing with one holder across all the cards (a rank reports its memory on every render node of
its server), the holders of a card passed by a launcher's place keeping their processes too, memory being the only
evidence, each process pairing only on the card where it is expected to hold memory (where it reports its most), at most
one of the processes that report memory on several cards pairing on each card, and re-pairing on a card adding no more
than 512 MiB (the holders paired there together no further from the figures they pair with than 512 MiB beyond how far
each is from the nearest figure it could pair with) unless the card pairs in full (every holder of the card and every
single-card process there pair, and one of the several-card processes expected there, where any is), so a card whose
holders are all the test's own and all listed is not crowded whatever each drifts within 512 MiB and however close their
figures: on a card with several holders, while a process of the test is not listed, or listed more than 512 MiB from
what its files say, one foreign holder passes on its expected card and on no other (a single-card process's card, a
rank's own card, or the card of the server none of the other ranks pairs on), within 1 GiB of what a process left free
reports there when the test's own holders are listed at what their files say and the card does not pair in full, however
many are left free on the card, and within 512 MiB for each holder of the card of the process it stands in for when it
does (ranks whose files say as much on every card can pass it on from card to card, up to 512 MiB further for each
holder of each card it passes through; where the test's own holders drift from their files no fixed distance holds, a
re-pairing through such a holder carrying it up to twice that drift further); a card's lone holder passes at any size up
to what the processes of this container report on that card plus 512 MiB; and no memory may be held that no process of
this container accounts for beyond 512 MiB for each holder with more than a few MiB (32 MiB) on the card, and 512 MiB on
a card with none, as each holder's kernel figure drifts from its files, so a server and a probe served beside it each
300 MiB above their files are not reported; a holder with a few MiB on a card whose process, by the kernel's id, holds
more on another of the cards is that card's holder and not a second one here, such as a rank of a server copying to a
peer card): the result says so in its ``method``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from hyperloom.contracts.measurement import CARD_CLEAN, CARD_FOREIGN, CARD_UNKNOWN, CARD_UNOBSERVABLE
from hyperloom.measure.failures import CARDS_UNOBSERVABLE, FOREIGN_PROCESS_ON_CARD
from hyperloom.measure.runner.service import RunnerFailure
from hyperloom.sandbox import card_occupancy
from hyperloom.sandbox.card_occupancy import (
    CARD_GUARD_ENV,
    EXCESS_SETTLE_SEC,
    METHOD_CENSUS,
    METHOD_CENSUS_FDINFO,
    METHOD_PID_MATCH,
    CardGuard,
    CardReading,
    Intrusion,
    OwnProcesses,
)

__all__ = [
    "AFTER_TEST",
    "BEFORE_TEST",
    "CARD_POLL_SEC",
    "DURING_TEST",
    "ENDED_AT_SIGHTING",
    "GONE_ON_REREAD",
    "REFUSE_UNOBSERVABLE",
    "CardStatement",
    "CardWatch",
]

log = logging.getLogger(__name__)


#: How often a running test's cards are looked at. A look is a few small file reads, so it is made every second: a
#: process that holds a card and is gone before the next look is not seen, which is the limit of looking at all.
CARD_POLL_SEC = 1.0
BEFORE_TEST = "before the test"
DURING_TEST = "during the test"
AFTER_TEST = "after the test"
#: What a refusal adds when the enforcing watch ended the test at the look that found the intruder.
ENDED_AT_SIGHTING = "the test was ended at that look"
#: What the record of a holder adds when an enforcing look no longer found it when it read the cards again.
GONE_ON_REREAD = "gone when read again"
#: Whether an enforcing guard refuses a result whose cards it could not look at because the runner's view of the machine
#: refused it the kernel's list (``unobservable``). Refused, nothing is signed that the guard could not check; kept, the
#: result says ``unobservable`` and why, and carries a warning. The one switch for it.
REFUSE_UNOBSERVABLE = True
#: How many intruders the failure names, and how much of each one's command line.
_NAMED = 2
_COMMAND_CHARS = 80
_STOP_WAIT_SEC = 10.0
_SETTLE_STEP_SEC = 0.5
_NEVER_LOOKED = "the cards were not looked at"


#: The methods of a reading from the one that says least to the one that says most; a result states the least any look used.
_METHOD_RANK = {METHOD_CENSUS: 0, METHOD_CENSUS_FDINFO: 1, METHOD_PID_MATCH: 2}


@dataclass(frozen=True)
class Sighting:
    """An intruder: something outside the test on one of its cards, with when it was first seen there."""

    intrusion: Intrusion
    first_seen_unix: float
    when: str
    #: Whether it counts against an enforcing guard: it was still there when the look read the cards again (or the look
    #: does not read again: before the test, where the look settled, and under an observing guard).
    confirmed: bool = True

    def describe(self) -> str:
        seen = datetime.fromtimestamp(self.first_seen_unix, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        gone = "" if self.confirmed else f", {GONE_ON_REREAD}"
        command = f": {self.intrusion.command[:_COMMAND_CHARS]}" if self.intrusion.command else ""
        return f"{self.intrusion.what}, first seen {seen} {self.when}{gone}{command}"


@dataclass(frozen=True)
class CardStatement:
    """What the signed result says of the test's cards: ``clean``, ``foreign`` with what was seen, ``unobservable`` with
    what this view of the machine refused, or ``unknown`` with the reason a look could not say. ``checks`` is how many looks read the list, and ``method`` how they told a holder from the
    test's own (the least one a look used; ``None`` when none read the list)."""

    state: str
    reason: str | None
    checks: int
    method: str | None = None

    def to_document(self) -> dict[str, object]:
        return {"state": self.state, "reason": self.reason, "checks": self.checks, "method": self.method}


class CardWatch:
    """Watches ``cards`` for processes that are not ``own``'s, and applies ``guard`` to what it sees.

    ``cards`` are numbered as ``ROCR_VISIBLE_DEVICES`` numbers them. With none (a test that has no card) there is nothing
    to watch and the result states nothing about its cards.
    """

    def __init__(
        self,
        cards: Sequence[int],
        own: OwnProcesses,
        guard: CardGuard,
        *,
        poll_sec: float = CARD_POLL_SEC,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._cards = tuple(cards)
        self._own = own
        self._guard = guard
        self._poll_sec = poll_sec
        self._clock = clock
        self._lock = threading.Lock()
        self._sightings: dict[tuple[str | int, ...], Sighting] = {}
        self._unavailable = ""
        self._unobservable = ""
        self._checks = 0
        self._method: str | None = None
        self._accounted: frozenset[tuple[int, int]] = frozenset()
        self._ended_early = False

    def check(self, when: str) -> None:
        """Look at who holds the cards now; ``when`` says which stage of the test this is, for the record."""
        if not self._cards:
            return
        first_seen = self._clock()
        with self._lock:
            accounted = self._accounted
        reading, found = self._look(when, accounted)
        if when == BEFORE_TEST:
            reading, found = self._settled(when, reading, found, accounted)
        confirmed = self._confirmed(when, reading, found, accounted)
        with self._lock:
            if reading.unavailable is not None and reading.denied:
                self._unobservable = self._unobservable or reading.unavailable
                return
            if reading.unavailable is not None:
                self._unavailable = self._unavailable or reading.unavailable
                return
            if when != BEFORE_TEST:
                self._accounted |= reading.accounted_holders()
            self._checks += 1
            self._method = _weaker(self._method, reading.method)
            for intrusion in found:
                self._remember(Sighting(intrusion, first_seen, when, intrusion.key in confirmed))

    def _remember(self, sighting: Sighting) -> None:
        """Keep ``sighting`` unless its holder is known; a known one gone when read again counts once a look confirms it."""
        key = sighting.intrusion.key
        known = self._sightings.get(key)
        if known is None:
            self._sightings[key] = sighting
        elif sighting.confirmed and not known.confirmed:
            self._sightings[key] = dataclasses.replace(known, confirmed=True)

    def _confirmed(
        self, when: str, reading: CardReading, found: tuple[Intrusion, ...], accounted: frozenset[tuple[int, int]]
    ) -> frozenset[tuple[str | int, ...]]:
        """The keys of ``found`` that count against the guard. During and after the test an enforcing guard reads the cards
        again (:meth:`_settled`, from this look's ``reading``) and only what it still finds counts, or everything when the
        last read could not say; before the test (which settled already) and observing, all of ``found`` counts."""
        keys = frozenset(intrusion.key for intrusion in found)
        if when == BEFORE_TEST or self._guard is not CardGuard.ENFORCE or not found:
            return keys
        last, still = self._settled(when, reading, found, accounted)
        if last.unavailable is not None:
            return keys
        return keys & frozenset(intrusion.key for intrusion in still)

    def _look(
        self, when: str, accounted: frozenset[tuple[int, int]] = frozenset()
    ) -> tuple[CardReading, tuple[Intrusion, ...]]:
        """One reading of the cards and what on them is not the test's; ``accounted`` are the holders earlier looks found
        to be the test's own."""
        reading = card_occupancy.read_holders(self._cards)
        if reading.unavailable is not None:
            return reading, ()
        return reading, reading.intrusions(self._own, before_test=when == BEFORE_TEST, accounted=accounted)

    def _settled(
        self, when: str, reading: CardReading, found: tuple[Intrusion, ...], accounted: frozenset[tuple[int, int]]
    ) -> tuple[CardReading, tuple[Intrusion, ...]]:
        """Read the cards again while something is on them, until it is gone or ``EXCESS_SETTLE_SEC`` has passed; the
        last reading decides. A process that is exiting (the previous test's server, a process that opened a card for a
        moment) stays listed for a few seconds and is not an intruder; one that is still there after that is."""
        deadline = time.monotonic() + EXCESS_SETTLE_SEC
        while found and time.monotonic() < deadline:
            time.sleep(_SETTLE_STEP_SEC)
            reading, found = self._look(when, accounted)
        return reading, found

    @contextlib.contextmanager
    def watching(self, end_test: Callable[[], None] | None = None) -> Iterator[None]:
        """Look at the cards every ``poll_sec`` for as long as the block runs, then once more when it has ended.

        Enforcing, the first look that finds a process outside the test, still there when the look reads again, calls
        ``end_test``, once, and the watch stops looking until the block has ended: the result is refused whatever else is
        seen.
        """
        stop = threading.Event()
        failure: Exception | None = None

        def watch() -> None:
            nonlocal failure
            try:
                while not stop.wait(self._poll_sec):
                    self.check(DURING_TEST)
                    if end_test is not None and self._guard is CardGuard.ENFORCE and self._refusing():
                        self._ended_early = True
                        end_test()
                        return
            except Exception as exc:  # kept and raised once the block has ended: the cards went unwatched
                log.exception("the card watch stopped; the test's cards went unwatched")
                failure = exc

        thread = threading.Thread(target=watch, name="hl-card-watch", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=_STOP_WAIT_SEC)
            self.check(AFTER_TEST)
        if failure is not None:
            raise failure

    def enforce_guard(self, *, test_failed: bool = False) -> None:
        """Raise the failure that refuses the result when the guard enforces and a process outside the test held a card
        and was still there when the look read again, at a look before the test had ended or, for a test that failed, at
        any look; or (while :data:`REFUSE_UNOBSERVABLE` is set) a look was refused the list. Observing, do nothing
        (:meth:`observation` and :meth:`statement` carry what was seen)."""
        if self._guard is not CardGuard.ENFORCE:
            return
        found = self._refusing(test_failed)
        if found:
            ended = f"; {ENDED_AT_SIGHTING}" if self._ended_early else ""
            raise RunnerFailure(FOREIGN_PROCESS_ON_CARD, _describe(found) + ended)
        unobservable = self._unobservable_reason()
        if unobservable and REFUSE_UNOBSERVABLE:
            raise RunnerFailure(CARDS_UNOBSERVABLE, f"the test's cards cannot be looked at: {unobservable}")

    def observation(self) -> str | None:
        """The note a runner leaves when it keeps a result the guard did not refuse although a process outside the test
        held a card (observing), or one the enforcing guard did not refuse (gone when read again, or first seen once a
        test that completed had ended), or no look could see the cards (``unobservable``, kept), else ``None``."""
        found = self._seen()
        if self._guard is CardGuard.OBSERVE and found:
            return (
                f"CARD GUARD OBSERVES ONLY ({CARD_GUARD_ENV}=observe): this result was kept although {_describe(found)}"
            )
        if found and not self._refusing():
            return f"CARD GUARD DID NOT REFUSE: this result was kept although {_describe(found)}"
        unobservable = self._unobservable_reason()
        if unobservable and not found:
            return (
                f"CARD GUARD COULD NOT LOOK: this result was kept although its cards are unobservable: {unobservable}"
            )
        return None

    def _unobservable_reason(self) -> str:
        with self._lock:
            return self._unobservable

    def _refusing(self, test_failed: bool = False) -> list[Sighting]:
        """The sightings that refuse an enforcing guard's result: those still there when the look read again, but for
        one first seen once a test that completed had ended."""
        return [s for s in self._seen() if s.confirmed and (test_failed or s.when != AFTER_TEST)]

    def _seen(self) -> list[Sighting]:
        with self._lock:
            return sorted(self._sightings.values(), key=lambda s: (s.first_seen_unix, str(s.intrusion.key)))

    def statement(self) -> CardStatement | None:
        """What the signed result says of its cards: ``foreign`` and who when a process outside the test held one (enforcing,
        one still there when the look read again), ``clean`` for a test every look of which read the list and found none
        but holders gone when read again (which the runner's note names), ``unobservable`` and why when this view
        of the machine refused a look the list, ``unknown`` and why when a look could not read it for another reason;
        ``None`` for a test with no card."""
        if not self._cards:
            return None
        found = [sighting for sighting in self._seen() if sighting.confirmed]
        with self._lock:
            checks, unavailable, method = self._checks, self._unavailable, self._method
            unobservable = self._unobservable
        if found:
            return CardStatement(CARD_FOREIGN, _describe(found), checks, method)
        if unobservable:
            return CardStatement(CARD_UNOBSERVABLE, unobservable, checks, method if checks else None)
        if not checks:
            return CardStatement(CARD_UNKNOWN, unavailable or _NEVER_LOOKED, 0)
        if unavailable:
            return CardStatement(CARD_UNKNOWN, unavailable, checks, method)
        return CardStatement(CARD_CLEAN, None, checks, method)


def _weaker(known: str | None, method: str) -> str:
    return method if known is None or _METHOD_RANK.get(method, 0) < _METHOD_RANK.get(known, 0) else known


def _describe(found: Sequence[Sighting]) -> str:
    named = "; ".join(sighting.describe() for sighting in found[:_NAMED])
    more = f"; and {len(found) - _NAMED} more" if len(found) > _NAMED else ""
    return f"{len(found)} held the test's cards: {named}{more}"
