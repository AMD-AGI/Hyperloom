# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a leg that is told its time says when it did not get through the baseline of its node, or not far past it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hyperloom.scheduling.final_steps import FinalWindow, StepTime
from hyperloom.scheduling.leg_watch import LegWatch
from hyperloom.session.clock import Clock
from hyperloom.session.layout import SessionLayout

TEST_SECONDS, GRACE_SECONDS = 4800.0, 120.0
MOST_TESTS = 5


@pytest.mark.parametrize(("minutes", "started"), [(40, False), (70, True)], ids=["not started", "cut in its tests"])
def test_the_baseline_s_node_is_named_only_while_the_record_still_names_it(
    tmp_path: Path, minutes: int, started: bool
) -> None:
    """The first of its tests takes the baseline from the node it was measured on: that node measures it again too."""

    leg = LegWatch(SessionLayout(tmp_path), Clock(now=lambda: 0.0), minutes * 60.0)

    assert leg.holds_baseline(50 * 60.0, 5 * 60.0) is started

    said = leg.without_baseline(5 * 60.0)
    assert "a leg needs 55 minutes" in said and ("on the baseline's node" in said) is not started


def _measured_again(
    tmp_path: Path, seconds: float, tests: int, test_seconds: float = TEST_SECONDS
) -> tuple[LegWatch, list[float], Clock]:
    """A leg of ``seconds`` that measured the baseline again in ``tests`` of the ``MOST_TESTS`` it can take, each of
    them ``test_seconds`` long where ``TEST_SECONDS`` were expected."""
    at = [0.0]
    clock = Clock(now=lambda: at[0])
    leg = LegWatch(SessionLayout(tmp_path), clock, seconds)
    assert leg.holds_baseline(MOST_TESTS * TEST_SECONDS, GRACE_SECONDS)
    at[0] += tests * test_seconds
    leg.baseline_measured((0, None), MOST_TESTS * test_seconds)
    return leg, at, clock


def _final_alone(tmp_path: Path, seconds: float, tests: int, step_tests: int, again: bool) -> str:
    """What such a leg says after what it had time for of three FINAL steps, each of ``step_tests`` tests in turn, which
    a leg on another node had ended where ``again``; "" when it need not run again."""
    leg, at, clock = _measured_again(tmp_path, seconds, tests)
    window = FinalWindow(seconds - GRACE_SECONDS, clock.now, TEST_SECONDS)
    step = StepTime.in_turn(step_tests, TEST_SECONDS)
    for label in ("root", "integration", "branch"):
        if window.starts(label, "reproduction", step):
            at[0] += step_tests * TEST_SECONDS
            window.ended(label, "reproduction")
            window.again.extend([step] if again else [])
            window.progressed = not again
    return leg.without_headway(window) if window.left else ""


@pytest.mark.parametrize(("step_tests", "again"), [(1, True), (3, False)], ids=["measured again", "never ended"])
def test_a_leg_of_the_length_asked_for_gets_on_with_final_however_many_tests_its_baseline_takes(
    tmp_path: Path, step_tests: int, again: bool
) -> None:
    said = _final_alone(tmp_path, 5.5 * TEST_SECONDS, 3, step_tests, again)

    minutes = int(re.findall(r"so a leg needs (\d+) minutes", said)[0])

    asked = [_final_alone(tmp_path, minutes * 60.0, tests, step_tests, again) for tests in (3, 4, MOST_TESTS)]
    assert asked == ["", "", ""]


@pytest.mark.parametrize("slower", [1.0, 1.25], ids=["as expected", "slower node"])
def test_a_leg_of_the_length_asked_for_has_a_test_s_time_left_after_the_longest_baseline(
    tmp_path: Path, slower: float
) -> None:
    test_seconds = slower * TEST_SECONDS
    leg, _at, _clock = _measured_again(tmp_path, 5.5 * TEST_SECONDS, 3, test_seconds)

    said = leg.without_anything_new((0, None), test_seconds, GRACE_SECONDS)

    [minutes] = re.findall(r"needs more than (\d+) minutes", said)
    assert int(minutes) * 60.0 >= (MOST_TESTS + 1) * test_seconds + GRACE_SECONDS
