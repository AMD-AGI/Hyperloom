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


def _measured_again(tmp_path: Path, seconds: float, tests: int) -> tuple[LegWatch, list[float], Clock]:
    """A leg of ``seconds`` that measured the baseline again in ``tests`` of the ``MOST_TESTS`` it can take."""
    at = [0.0]
    clock = Clock(now=lambda: at[0])
    leg = LegWatch(SessionLayout(tmp_path), clock, seconds)
    assert leg.holds_baseline(MOST_TESTS * TEST_SECONDS, GRACE_SECONDS)
    at[0] += tests * TEST_SECONDS
    leg.baseline_measured((0, None))
    return leg, at, clock


def _final_alone(tmp_path: Path, seconds: float, tests: int) -> str:
    """What such a leg says after the three FINAL steps a leg on another node had ended; "" when it ran them all."""
    leg, at, clock = _measured_again(tmp_path, seconds, tests)
    window = FinalWindow(seconds - GRACE_SECONDS, clock.now, TEST_SECONDS)
    step = StepTime.in_turn(1, TEST_SECONDS)
    for label in ("root", "integration", "branch"):
        if window.starts(label, "reproduction", step):
            at[0] += TEST_SECONDS
            window.ended(label, "reproduction")
            window.again.append(step)
    return leg.without_headway(window) if window.left else ""


def test_a_leg_of_the_length_asked_for_ends_final_however_many_tests_its_baseline_takes(tmp_path: Path) -> None:
    said = _final_alone(tmp_path, 5.5 * TEST_SECONDS, tests=3)

    minutes = int(re.findall(r"so a leg needs (\d+) minutes", said)[0])

    assert [_final_alone(tmp_path, minutes * 60.0, tests) for tests in (3, 4, MOST_TESTS)] == ["", "", ""]


def test_a_leg_of_the_length_asked_for_has_a_test_s_time_left_after_the_longest_baseline(tmp_path: Path) -> None:
    leg, _at, _clock = _measured_again(tmp_path, 5.5 * TEST_SECONDS, tests=3)

    said = leg.without_anything_new((0, None), TEST_SECONDS, GRACE_SECONDS)

    [minutes] = re.findall(r"needs more than (\d+) minutes", said)
    assert int(minutes) * 60.0 >= (MOST_TESTS + 1) * TEST_SECONDS + GRACE_SECONDS
