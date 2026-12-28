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

from hyperloom.scheduling.final_steps import FinalWindow
from hyperloom.scheduling.resumption import baseline_decided
from hyperloom.session.clock import Clock
from hyperloom.session.layout import SessionLayout

#: Why a session whose leg's time was over before PRELUDE recorded its baseline is not handed over.
NOTHING_TO_HAND_OVER = (
    "the leg's time was over before PRELUDE recorded the baseline, so there is nothing to hand over: "
    "start a new session in a leg that has the time for it"
)
#: What makes a container the node an earlier one was.
SAME_NODE = "containers of one machine are one node when given the same NODE_NAME"
#: What spares the next leg the baseline's tests, for the error of a leg that measured them again.
KEEPS_BASELINE = f"or on the baseline's node: {SAME_NODE}"
#: What a run that takes the session up goes on from: the number of its tests that ended, and what else is kept.
Held = tuple[int, object]


class LegWatch:
    """The leg the session in ``layout`` runs in: over at ``hand_off``, a time of ``clock``, or ``math.inf`` for a
    session that is told no time."""

    def __init__(self, layout: SessionLayout, clock: Clock, hand_off: float) -> None:
        self.hand_off = hand_off
        self._started = clock.now()
        self._began: float | None = None
        self._worked = False
        #: When the measuring of the baseline on this node began, and how long it takes, while it goes on.
        self._baseline: tuple[float, float] | None = None
        #: Whether its first test was started, which leaves the baseline no node's until its last one ended.
        self._measuring = False
        #: How much longer the baseline's tests can take on another node than they took on this one.
        self._spared = 0.0
        #: When this leg had measured the baseline again, and what the session held then; ``None`` in any other leg.
        self._measured_again: tuple[float, Held] | None = None
        #: Whether the baseline's tests in this leg left the integration head without a value on this node.
        self.unsettled = False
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

    def begins(self, grace_seconds: float) -> None:
        """A phase begins: the leg runs something when there is time before the ``grace_seconds`` CLOSE has."""

        now = self._clock.now()
        self._began = now if self._began is None else self._began
        self._worked = self._worked or now < self.hand_off - grace_seconds

    def holds_baseline(self, takes: float, grace_seconds: float) -> bool:
        """The baseline is to be measured on this node, which takes ``takes`` seconds: whether that ends before the
        ``grace_seconds`` CLOSE has."""

        now = self._clock.now()
        self._baseline = (now, takes)
        self._measuring = now + takes <= self.hand_off - grace_seconds
        return self._measuring

    def head_not_measured(self, takes: float) -> None:
        """The baseline's tests are over on this node and gave the integration head no value: what the leg does after
        them says how it ends, and the next leg measures them again, on this node too, in at most ``takes``
        seconds."""

        self._baseline_over(takes)
        self.unsettled = True

    def baseline_measured(self, held: Held, takes: float) -> None:
        """The baseline is this node's, and the session holds ``held``: the leg has a step forward to show once it
        holds something else (:meth:`without_anything_new`). By what this node measured, another takes at most
        ``takes`` seconds for it."""

        self._baseline_over(takes)
        self._measured_again = (self._clock.now(), held)

    def _baseline_over(self, takes: float) -> None:
        if self._baseline is not None:
            began, _expected = self._baseline
            self._spared = max(began + takes - self._clock.now(), 0.0)
        self._baseline, self._worked = None, True

    @property
    def measured_again(self) -> bool:
        """Whether this leg measured the baseline again on its node."""

        return self._measured_again is not None

    def without_baseline(self, grace_seconds: float) -> str:
        """The error of a leg that did not get through the baseline's tests on its node; ``""`` for any other.

        Another leg of its length on another node than the baseline's would not either, so the session is not handed
        over, as in :meth:`without_headway`."""

        if self._baseline is None:
            return ""
        began, takes = self._baseline
        needs = began - self._started + takes + grace_seconds
        kept = "" if self._measuring else ", or on the baseline's node"
        return (
            "the baseline was measured on another node, and measuring it on this one takes about"
            f" {_minutes(takes)} minutes: a leg needs {_minutes(needs)} minutes from the start of its run to the end of"
            f" CLOSE: take the session up with run --resume in a leg that has them{kept}"
        )

    def without_anything_new(self, held: Held, test_seconds: float, grace_seconds: float) -> str:
        """The error of a leg that measured the baseline again and leaves the session with ``held``, what it held then;
        ``""`` when that is something else. ``test_seconds`` is how long a test takes.

        The next leg on a node of its own would spend its time on the baseline too, and so on without end. So the
        session is not handed over, as in :meth:`without_headway`."""

        if self._measured_again is None or self._measured_again[1] != held:
            return ""
        leg = self.hand_off - self._started
        needs = self._measured_again[0] - self._started + self._spared + test_seconds + grace_seconds
        return (
            f"this leg of {_minutes(leg)} minutes measured the baseline again on its node, and no other test ended in"
            f" it: a leg on another node than the baseline's needs more than {_minutes(max(leg, needs))} minutes: take"
            f" the session up with run --resume in a longer leg, {KEEPS_BASELINE}"
        )

    def without_work(self, grace_seconds: float) -> str:
        """The error of a leg whose time was over before a phase began in it; ``""`` when one ran.

        The next leg of its length would run nothing either, with as much of the session's time left. So the session
        is not handed over, as in :meth:`without_headway`, and a longer leg goes on with it."""

        if self._worked:
            return ""
        began = self._clock.now() if self._began is None else self._began
        needs = grace_seconds + began - self._started
        return (
            f"this leg of {_minutes(max(self.hand_off - self._started, 0.0))} minutes had no time to run anything:"
            f" a leg needs more than {_minutes(needs)} minutes, which its start and CLOSE take: take the session up with"
            " run --resume in a longer leg"
        )

    def without_headway(self, window: FinalWindow | None) -> str:
        """The error of a leg that had nothing but FINAL to run, which had ``window`` (``None`` when the leg was over
        before it), and kept nothing of it that no leg had kept before; ``""`` when it kept a step, or the first two
        cold starts of a reproduction that needs a third.

        The next leg would have the same steps to run, and one as long as this would end as this one did, and so on
        without end. So the session is not handed over: it ends failed, exit 1, its stop reason still the leg's time,
        and says how long a leg must be. A ``run --resume`` in such a leg goes on with FINAL."""

        if window is not None and window.progressed:
            return ""
        leg = self.hand_off - self._started
        said = f"FINAL ended no step in this leg of {_minutes(leg)} minutes"
        if window is None:
            return f"{said}, which was over before it began: it needs a longer leg"
        if window.again:
            takes, short = window.on_another_node()
            longer = short + self._spared
            needs = f"{_minutes(leg + longer)} minutes from the start of its run" if short > 0 else "more time"
            if window.unsettled:
                return (
                    f"{said} that no leg had ended before: the test of the integration head gave no value, so each leg"
                    " measures the baseline again, and what is held to it, and must hold all of FINAL's tests. Those"
                    f" known now take {_minutes(takes)}, so a leg needs {needs}: take the session up with run --resume"
                    " in a leg that has them, or see why the test of the head fails"
                )
            return (
                f"{said} that no leg had ended before: it measured again what a leg on another node had, and a leg on"
                f" a node of its own must hold all of FINAL's tests. Those known now take {_minutes(takes)}, so a leg"
                f" needs {needs}: take the session up with run --resume in a leg that has them, or on the same node as"
                f" the leg before: {SAME_NODE}"
            )
        left = window.longest_left()
        if left is not None and left[2] > 0:
            name, takes, short = left
            longer = short + self._spared
            return (
                f"{said}: {name} takes {_minutes(takes)}, so a leg needs {_minutes(leg + longer)} minutes from the start"
                " of its run: take the session up with run --resume in a leg that has them"
            )
        if left is not None and not window.running:
            return f"{said} with an answer about its candidate: see why its tests failed before another leg runs them"
        return f"{said}, and what it ran had not ended when that time was over: it needs a longer leg"


def _minutes(seconds: float) -> int:
    return math.ceil(seconds / 60)


__all__ = ["KEEPS_BASELINE", "NOTHING_TO_HAND_OVER", "Held", "LegWatch"]
