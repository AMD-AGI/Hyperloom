# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's account of the cards of the other nodes it is given, and where an agent's branch can start.

The toolbox's own pool holds the home node's cards: every test that judges a commit runs on them, and an agent's branch
at home takes its cards from them for as long as it lives. A session that is given other nodes
(:mod:`hyperloom.session.nodes`) can run an agent's branch on one of them instead. Nothing on this host reads another
node's cards, so the session keeps the account itself: a :class:`~hyperloom.sandbox.gpu_pool.GpuPool` for each node,
which is a list of card numbers with no tie to a host. A node is proved once, when the session starts, before it joins
the account; one that cannot serve is left out (:meth:`NodeCards.leave_out`).

:meth:`NodeCards.node_for_agent` is what the scheduler asks before it issues an agent's branch. It answers, in this
order: another node that has an agent's cards free; the home node, when a lease there would still leave the cards one
test needs; ``None``. Another node comes first because the home cards are the ones every branch's tests wait for. It
never answers the home node for a lease that would have to wait there: with other nodes a branch that fits nowhere
waits unissued. The call reaches no node and no scheduler, so it may be asked at every tick.

Asking takes no card. So that two branches asked in one tick are not sent to the same cards, each answer is noted
against its node until :data:`PLACE_HOLD_SEC` passed, the time a branch has to start, or the branch it was given to has
its lease there (:meth:`NodeCards.take`, :meth:`NodeCards.taken_at_home`). A branch is placed once and may lease again
later, as one installed again in a new sandbox does: only its first lease ends a note, and one that is refused ends
none.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence

from hyperloom.contracts.lifecycle import HOME
from hyperloom.sandbox.gpu_pool import GpuPool

__all__ = ["PLACE_HOLD_SEC", "NodeCards"]

logger = logging.getLogger(__name__)

#: How long an answer is counted against its node while no lease has been taken for it: a branch's start limit.
PLACE_HOLD_SEC = 300.0


class NodeCards:
    """The cards of the session's other nodes, ``nodes`` by name in the order they were given, and the place of the
    next agent's branch. ``cards_per_agent`` is how many cards an agent's lease takes; ``home_fits`` says whether
    leases of that many cards in all could still be granted at home (the toolbox's leases'
    :meth:`~hyperloom.toolbox.branch_leases.BranchLeases.can_lease`). All state is guarded by one lock: a lease and
    its release may come from any task or thread."""

    def __init__(
        self,
        nodes: Mapping[str, Sequence[int]],
        cards_per_agent: int,
        home_fits: Callable[[int], bool],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._pools = {name: GpuPool(cards) for name, cards in nodes.items()}
        self._cards = cards_per_agent
        self._home_fits = home_fits
        self._clock = clock
        self._guard = threading.Lock()
        self._noted: dict[str, list[float]] = {}
        self._leased: set[str] = set()
        self._left_out: dict[str, str] = {}

    async def node_for_agent(self) -> str | None:
        """The node an agent's branch can start on now: another node's name, :data:`HOME`, or ``None`` when no node
        has an agent's cards free. Nothing is taken; the answer is noted against the node (see the module)."""

        with self._guard:
            now = self._clock()
            for node, pool in self._pools.items():
                if node not in self._left_out and len(pool.free_cards()) >= self._cards * (self._notes(node, now) + 1):
                    self._noted.setdefault(node, []).append(now + PLACE_HOLD_SEC)
                    return node
            if self._home_fits(self._cards * (self._notes(HOME, now) + 1)):
                self._noted.setdefault(HOME, []).append(now + PLACE_HOLD_SEC)
                return HOME
            return None

    def take(self, branch: str, node: str, cards: int) -> tuple[int, ...]:
        """Take ``cards`` cards of ``node`` for ``branch``, placed there; the cards, as the node numbers them.

        Raises:
            ValueError: When ``node`` is not a node of the account, or was left out: no wait will give its cards.
            SandboxUnavailable: When the node has not that many cards free.
        """

        with self._guard:
            pool = self._pool(node)
            if node in self._left_out:
                raise ValueError(f"{node} was left out of the session: {self._left_out[node]}")
            gpu_ids = pool.acquire(cards, 0)
            self._end_note(branch, node)
            return gpu_ids

    def taken_at_home(self, branch: str) -> None:
        """``branch``, placed at home, took a lease from the toolbox's own pool: its answer is no longer noted."""

        with self._guard:
            self._end_note(branch, HOME)

    def give_back(self, node: str, gpu_ids: Iterable[int]) -> None:
        """Give the cards ``gpu_ids`` of ``node`` back.

        Raises:
            ValueError: When ``node`` is not a node of the account, or a card is not one it gave out.
        """

        with self._guard:
            self._pool(node).release(gpu_ids)

    def leave_out(self, node: str, why: str) -> None:
        """Place no branch on ``node`` from now on, because of ``why``; what runs there keeps its cards. The first
        reason given stands.

        Raises:
            ValueError: When ``node`` is not a node of the account.
        """

        with self._guard:
            self._pool(node)
            if node in self._left_out:
                return
            self._left_out[node] = why
        logger.warning("no branch is placed on %s from now on: %s", node, why)

    def nodes(self) -> tuple[str, ...]:
        """The nodes a branch may still be placed on, in the order they were given."""

        with self._guard:
            return tuple(node for node in self._pools if node not in self._left_out)

    def free(self, node: str) -> tuple[int, ...]:
        """The cards of ``node`` no branch holds.

        Raises:
            ValueError: When ``node`` is not a node of the account.
        """

        with self._guard:
            return self._pool(node).free_cards()

    def _pool(self, node: str) -> GpuPool:
        try:
            return self._pools[node]
        except KeyError:
            raise ValueError(f"{node!r} is not a node the session was given") from None

    def _notes(self, node: str, now: float) -> int:
        """How many answers are still noted against ``node``; the ones whose time passed are dropped."""

        live = [until for until in self._noted.get(node, ()) if until > now]
        self._noted[node] = live
        return len(live)

    def _end_note(self, branch: str, node: str) -> None:
        """End the note of ``branch``'s answer at its first lease; a later one of the branch would end another's."""

        noted = self._noted.get(node)
        if noted and branch not in self._leased:
            noted.pop(0)
        self._leased.add(branch)
