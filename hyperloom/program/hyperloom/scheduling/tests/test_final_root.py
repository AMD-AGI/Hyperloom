# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which of the root's two values FINAL's gains are over."""

from __future__ import annotations

import pytest

from hyperloom.scheduling.final_root import RootBeside, RootStart, root_beside


@pytest.mark.parametrize(
    ("value", "reference"),
    [(1200.0, 1200.0), (1010.0, 1010.0), (1000.0, 1000.0), (990.0, 1000.0), (800.0, 1000.0)],
)
def test_the_gains_are_over_the_higher_of_the_two_however_near_they_are(value: float, reference: float) -> None:
    assert root_beside(RootStart(value), 1000.0) == RootBeside(1000.0, value, reference)


def test_a_root_that_was_not_measured_leaves_nothing_to_take_a_gain_over_and_says_why() -> None:
    root = root_beside(RootStart(error="the cards were lost"), 1000.0)

    assert root == RootBeside(1000.0, None, None, "the cards were lost")
