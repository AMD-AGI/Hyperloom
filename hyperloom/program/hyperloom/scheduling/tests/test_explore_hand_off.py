# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""EXPLORE in a leg that is told its hand-off time: it ends no later than that time, says the leg's time is used up
when that is the bound it ended at, and then waits for no merge; when its own end comes first, it ends for its own
time and waits for a merge only up to the hand-off; and in a session told no hand-off time, it ends as it always
did."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pytest

from hyperloom.scheduling.explore import EXPLORE_TICK_SECONDS, ExploreWindow, clock_end, confirm_seconds, in_leg
from hyperloom.scheduling.stops import ABORTED_REASONS, COMPLETED_REASONS, SessionStopReason
from hyperloom.scheduling.tests.loop_doubles import NotedIntegrator, QuietEvents, doubled_loop
from hyperloom.scheduling.tests.peer_fakes import VirtualClock
from hyperloom.scheduling.tests.test_branches import NOW

END = NOW + 120.0
MIDWAY = NOW + 60.0
TEST_SECONDS = 5.0
LEG = SessionStopReason.LEG_TIME_EXHAUSTED
OWN = SessionStopReason.TIME_EXHAUSTED


def _window(hand_off: float = math.inf) -> ExploreWindow:
    """Two minutes of EXPLORE from ``NOW``, in a session whose deadline leaves a merge's confirm its time after
    them, handed over at ``hand_off``."""

    return ExploreWindow("root", "root", END, END + 600.0, TEST_SECONDS, math.inf, math.inf, (), (), hand_off=hand_off)


def _never_merging() -> asyncio.Future[None]:
    return asyncio.get_running_loop().create_future()


class _RoundThatDoesNotEnd(NotedIntegrator):
    """An integrator whose round holds a merge test that outlasts the time it is given, and then a regression set
    that outlasts the session."""

    def __init__(self, noted: list[str], time: VirtualClock) -> None:
        super().__init__(noted)
        self._time = time

    async def finish_round(self) -> None:
        await super().finish_round()
        await self._time.sleep(24 * 3600.0)

    def unfinished(self) -> tuple[str, ...]:
        return ("b01",)

    async def withdraw_unfinished(self) -> bool:
        self._noted.append("merge tests withdrawn")
        return True


def test_in_a_leg_explore_ends_no_later_than_the_hand_off() -> None:
    assert in_leg(_window(MIDWAY)).explore_end == MIDWAY
    assert in_leg(_window(MIDWAY)).session_deadline == END + 600.0

    later, none = _window(END + 1.0), _window()

    assert in_leg(later) is later and in_leg(none) is none


@pytest.mark.parametrize(
    ("hand_off", "reason"),
    [(MIDWAY, LEG), (END, LEG), (END + 1.0, OWN), (math.inf, OWN)],
    ids=["the hand-off first", "both at once", "its own end first", "no hand-off time"],
)
def test_the_clock_ends_explore_for_the_legs_time_only_when_the_hand_off_is_the_bound_it_ended_at(
    hand_off: float, reason: SessionStopReason
) -> None:
    assert clock_end(in_leg(_window(hand_off))) is reason


def test_the_legs_time_is_neither_a_session_that_ran_its_course_nor_an_aborted_one() -> None:
    assert LEG.value == "leg_time_exhausted"
    assert LEG not in COMPLETED_REASONS and LEG not in ABORTED_REASONS


def test_no_merge_is_waited_for_once_the_legs_time_is_used_up() -> None:
    window, in_time = in_leg(_window(MIDWAY)), MIDWAY - TEST_SECONDS

    assert confirm_seconds(window, OWN, in_time) == TEST_SECONDS
    assert confirm_seconds(window, LEG, in_time) == 0.0


def test_a_merge_whose_test_would_end_past_the_hand_off_is_not_waited_for() -> None:
    window = in_leg(_window(END + TEST_SECONDS - 1.0))

    assert clock_end(window) is OWN, "EXPLORE's own end comes first, less than one test before the hand-off"
    assert confirm_seconds(window, OWN, END) == 0.0
    assert confirm_seconds(window, OWN, END - 1.0) == TEST_SECONDS, "a test that ends at the hand-off fits"


async def test_the_loop_ends_at_the_hand_off_and_says_the_legs_time_is_used_up(tmp_path: Path) -> None:
    loop = doubled_loop(tmp_path)

    reason = await loop.explorer._steer(in_leg(_window(MIDWAY)), _never_merging())

    assert reason is LEG and loop.time.now() == MIDWAY
    assert loop.noted.count("fill") == 12, "a tick every five seconds of the minute"


async def test_the_loop_ends_for_its_own_time_when_that_comes_before_the_hand_off(tmp_path: Path) -> None:
    loop = doubled_loop(tmp_path)

    reason = await loop.explorer._steer(in_leg(_window(END + 60.0)), _never_merging())

    assert reason is OWN and loop.time.now() == END


async def test_explore_in_a_leg_opens_by_the_hand_off_ends_there_and_waits_for_no_merge(tmp_path: Path) -> None:
    loop = doubled_loop(tmp_path)

    reason = await loop.explorer.run(_window(MIDWAY))

    assert reason is LEG and loop.time.now() == MIDWAY
    assert loop.noted[0] == "batch of 0 to start by +60", "the opening batch reads the leg's end"
    assert loop.noted[-2:] == ["exploration ended: leg_time_exhausted", "integrator abandoned"]
    assert "confirm waited for" not in loop.noted


async def test_explore_told_no_hand_off_time_ends_for_its_own_time_and_waits_for_a_merges_confirm(
    tmp_path: Path,
) -> None:
    loop = doubled_loop(tmp_path)

    reason = await loop.explorer.run(_window())

    assert reason is OWN and loop.time.now() == END
    assert loop.noted[0] == "batch of 0 to start by +120"
    assert loop.noted[-3:] == ["exploration ended: time_exhausted", "confirm waited for", "integrator abandoned"]


async def test_explore_that_ended_for_its_own_time_waits_for_no_merge_past_the_hand_off(tmp_path: Path) -> None:
    loop = doubled_loop(tmp_path)

    reason = await loop.explorer.run(_window(END + TEST_SECONDS - 1.0))

    assert reason is OWN and loop.time.now() == END
    assert loop.noted[-2:] == ["exploration ended: time_exhausted", "integrator abandoned"]
    assert "confirm waited for" not in loop.noted, "its test would end a second past the hand-off"


async def test_a_round_still_in_its_regression_set_is_left_a_tick_before_the_hand_off(tmp_path: Path) -> None:
    loop = doubled_loop(tmp_path)
    loop.explorer._integrator = _RoundThatDoesNotEnd(loop.noted, loop.time)  # type: ignore[assignment]
    hand_off = END + 60.0

    reason = await loop.explorer.run(_window(hand_off))

    assert reason is OWN
    assert loop.noted[-4:] == [
        "confirm waited for",
        "merge tests withdrawn",
        "confirm waited for",
        "integrator abandoned",
    ], "the merge test got its time, was taken back, and the round went on in its regression set"
    assert loop.time.now() == hand_off - EXPLORE_TICK_SECONDS, "and not the session's deadline, ten minutes on"


class _ProfileSlowToTakeBack(QuietEvents):
    """The session's events with a profile of the head running, whose take-back takes ``seconds`` of the clock."""

    def __init__(self, time: VirtualClock, seconds: float) -> None:
        self._time = time
        self._seconds = seconds

    async def stop_profiling(self) -> None:
        seconds, self._seconds = self._seconds, 0.0
        await self._time.sleep(seconds)


async def test_the_wait_for_a_confirm_ends_by_the_hand_off_however_long_the_head_s_profile_took_to_take_back(
    tmp_path: Path,
) -> None:
    loop = doubled_loop(tmp_path)
    loop.explorer._integrator = _RoundThatDoesNotEnd(loop.noted, loop.time)  # type: ignore[assignment]
    loop.explorer._events = _ProfileSlowToTakeBack(loop.time, 3.0)  # type: ignore[assignment]
    hand_off = END + TEST_SECONDS

    reason = await loop.explorer.run(_window(hand_off))

    assert reason is OWN and "merge tests withdrawn" in loop.noted
    assert loop.time.now() == hand_off, "the three seconds the take-back took come off the confirm's time"


@pytest.mark.parametrize("hand_off", [NOW, NOW - 30.0], ids=["now", "already past"])
async def test_explore_that_begins_at_or_after_the_hand_off_opens_nothing_and_says_the_legs_time_is_used_up(
    tmp_path: Path, hand_off: float
) -> None:
    loop = doubled_loop(tmp_path)

    reason = await loop.explorer.run(_window(hand_off))

    assert reason is LEG and loop.time.now() == NOW
    assert loop.noted == ["exploration ended: leg_time_exhausted", "integrator abandoned"]
