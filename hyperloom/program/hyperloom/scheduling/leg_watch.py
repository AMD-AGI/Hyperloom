# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The end of a leg's time, for the session that runs in the leg.

A session that is told when its leg is over hands itself over one CLOSE grace before that time. EXPLORE ends itself
then (:func:`~hyperloom.scheduling.explore.in_leg`), FINAL starts no step that would end later
(:class:`~hyperloom.scheduling.final_steps.FinalWindow`), and whatever still runs is cut; CLOSE has the grace. A
session that is told no such time watches for nothing: :meth:`LegWatch.over` never returns.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Iterator

from hyperloom.scheduling.resumption import baseline_decided
from hyperloom.session.clock import Clock
from hyperloom.session.layout import SessionLayout

#: Why a session whose leg's time was over before PRELUDE recorded its baseline is not handed over.
NOTHING_TO_HAND_OVER = (
    "the leg's time was over before PRELUDE recorded the baseline, so there is nothing to hand over: "
    "start a new session in a leg that has the time for it"
)


class LegWatch:
    """The leg the session in ``layout`` runs in: over at ``hand_off``, a time of ``clock``, or ``math.inf`` for a
    session that is told no time."""

    def __init__(self, layout: SessionLayout, clock: Clock, hand_off: float) -> None:
        self.hand_off = hand_off
        self._layout = layout
        self._clock = clock
        self._cuts = asyncio.Event()
        self._cuts.set()

    async def over(self, grace_seconds: float) -> None:
        """Return ``grace_seconds`` before the leg's time is over: what still runs then is cut, and CLOSE has the
        grace. Not while what ends itself runs (:meth:`ends_itself`)."""

        if math.isinf(self.hand_off):
            await asyncio.get_running_loop().create_future()
        await self._clock.sleep(max(self.hand_off - grace_seconds - self._clock.now(), 0.0))
        await self._cuts.wait()

    @contextlib.contextmanager
    def ends_itself(self) -> Iterator[None]:
        """The block ends by itself at the end of the leg's time, and is not cut. What runs after it is, at once when
        the time is over by then."""

        self._cuts.clear()
        try:
            yield
        finally:
            self._cuts.set()

    async def nothing_to_hand_over(self) -> str:
        """Why the session cannot be handed over now, as the error it ends with; ``""`` when it can.

        The next leg goes on from the baseline PRELUDE recorded: ``run --resume`` refuses a session without one. Such
        a session must not end as one that goes on (exit 75): with this error it ends failed, exit 1, its stop
        reason still the leg's time."""

        return "" if await asyncio.to_thread(baseline_decided, self._layout) else NOTHING_TO_HAND_OVER


__all__ = ["NOTHING_TO_HAND_OVER", "LegWatch"]
