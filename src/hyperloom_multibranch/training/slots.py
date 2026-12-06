# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The cards of a training session's node, shared between its measured tests and the jobs of its slot tools.

A measured test holds every card. A slot job (a kernel check, a command, a GEMM tuning) takes cards in an idle slot:
while no test runs or waits. One-card jobs run up to one per card at once; a job that needs several cards takes them
together, and while it waits no smaller job is lent a card, so the cards it needs come free. A test that arrives takes
the node back at once: the toolbox stops every job on it, starts no test until their cards are back
(:attr:`NodeSlots.blocks_tests`), and each stopped job waits in line for the next idle slot.

Branches that keep the queue stocked leave no idle slot, so a job's wait is bounded: once one has waited
:data:`TURN_SECONDS`, the toolbox starts no further test, the job takes its cards when the running test ends, and it is
not stopped. A stopped job, taken again, is not stopped either: tests wait for it to end, or a queue that never empties
would stop it every time.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass

#: How often a waiting job looks again at whether the node is idle, besides being woken when a card comes back.
POLL_SECONDS = 5.0
#: How long a job waits for an idle slot before tests wait for it instead.
TURN_SECONDS = 15 * 60.0


@dataclass(eq=False)
class _Ask:
    count: int
    since: float


class NodeSlots:
    """The node's ``cards``, lent to slot jobs once the toolbox that measures on the node attaches itself."""

    def __init__(
        self,
        cards: int,
        poll_seconds: float = POLL_SECONDS,
        turn_seconds: float = TURN_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cards < 1:
            raise ValueError(f"a node has at least one card, got {cards}")
        self._cards = cards
        self._free = list(range(cards))
        self._held: dict[int, Callable[[], None]] = {}
        self._wanted: list[_Ask] = []
        self._testing: Callable[[], bool] = lambda: True
        self._tests_wait: Callable[[], bool] = lambda: True
        self._on_free: Callable[[], None] = lambda: None
        self._poll = poll_seconds
        self._turn = turn_seconds
        self._clock = clock
        self._wake = asyncio.Event()

    def attach(self, testing: Callable[[], bool], tests_wait: Callable[[], bool], on_free: Callable[[], None]) -> None:
        """Lend cards while ``testing`` says no test runs and ``tests_wait`` that none waits (or a job's turn has come),
        and call ``on_free`` whenever the last held card comes back (the toolbox starts the tests waiting for it). Until
        then no card is lent."""
        self._testing = testing
        self._tests_wait = tests_wait
        self._on_free = on_free
        self._wake.set()

    @property
    def cards(self) -> int:
        return self._cards

    @property
    def busy(self) -> bool:
        """Whether a job holds a card."""
        return bool(self._held)

    @property
    def waiting(self) -> int:
        """How many jobs wait for cards."""
        return len(self._wanted)

    @property
    def blocks_tests(self) -> bool:
        """Whether the toolbox starts no test: a job holds cards, or one has waited its turn."""
        return self.busy or any(self._overdue(ask) for ask in self._wanted)

    def _overdue(self, ask: _Ask) -> bool:
        return self._clock() - ask.since >= self._turn

    def _may_take(self, ask: _Ask) -> bool:
        if self._testing() or len(self._free) < ask.count:
            return False
        overdue = [other for other in self._wanted if self._overdue(other)]
        if overdue:
            return ask in overdue and ask.count >= max(other.count for other in overdue)
        return not self._tests_wait() and ask.count >= max(other.count for other in self._wanted)

    async def take(self, stop: Callable[[], None] | None, count: int = 1) -> tuple[int, ...]:
        """``count`` cards for one job, once the node is idle (or the job's turn has come), they are free and no waiting
        job wants more; ``stop`` ends the job when a test takes the node back. A job without one, or whose turn came,
        keeps the cards until it ends."""

        if not 1 <= count <= self._cards:
            raise ValueError(f"a job takes from 1 to {self._cards} cards, not {count}")
        ask = _Ask(count, self._clock())
        self._wanted.append(ask)
        try:
            while not self._may_take(ask):
                self._wake.clear()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), self._poll)
            turn = self._overdue(ask)
        finally:
            self._wanted.remove(ask)
        cards, self._free = tuple(self._free[:count]), self._free[count:]
        self._held[cards[0]] = _no_stop if turn or stop is None else stop
        self._held.update(dict.fromkeys(cards[1:], _no_stop))
        self._wake.set()
        return cards

    def give_back(self, card: int) -> None:
        del self._held[card]
        self._free = sorted((*self._free, card))
        self._wake.set()
        if not self._held:
            self._on_free()

    def stop_all(self) -> int:
        """Stop every job that holds cards and may be stopped; returns how many. Their cards come back as each ends."""
        stops = [stop for stop in self._held.values() if stop is not _no_stop]
        for stop in stops:
            stop()
        return len(stops)

    def poke(self) -> None:
        """Have waiting jobs look again (a test ended)."""
        self._wake.set()


def _no_stop() -> None:
    """The stop of a job that is not stopped, and of a job's cards after its first, which holds the job's own stop."""


__all__ = ["POLL_SECONDS", "TURN_SECONDS", "NodeSlots"]
