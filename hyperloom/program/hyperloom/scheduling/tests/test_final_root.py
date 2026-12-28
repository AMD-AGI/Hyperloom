# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""When the root's cold starts in FINAL are enough, what they say it measures, and what the reader is warned of."""

from __future__ import annotations

import pytest

from hyperloom.scheduling.final_root import DRIFT_PCT, drift_bar, root_beside, settled


@pytest.mark.parametrize(
    ("values", "enough"),
    [
        ((), False),
        ((1010.0,), True),
        ((980.4,), True),
        ((1050.0,), False),
        ((1050.0, 1060.0), True),
        ((1050.0, 1000.0), False),
        ((1050.0, 1000.0, 1055.0), True),
        ((1050.0, 1000.0, 1100.0), False),
    ],
)
def test_one_start_that_reads_the_baseline_is_enough_and_so_are_two_that_agree(
    values: tuple[float, ...], enough: bool
) -> None:
    assert settled(values, 1000.0, DRIFT_PCT) is enough


def test_the_bar_is_the_smallest_gain_of_the_session_and_no_less_than_two_percent() -> None:
    assert (drift_bar(0.5), drift_bar(3.0)) == (DRIFT_PCT, 3.0)


def test_the_median_counts_and_one_start_that_was_off_warns_of_nothing() -> None:
    root = root_beside((900.0, 1004.0, 1000.0), 1000.0, DRIFT_PCT)

    assert (root.value, root.baseline_off_pct, root.warning) == (1000.0, pytest.approx(0.0), "")


@pytest.mark.parametrize(
    ("baseline", "says", "so"), [(950.0, "5.0% below", "too high"), (1050.0, "5.0% above", "too low")]
)
def test_a_baseline_off_the_root_is_warned_about_with_which_way_the_gains_are_off(
    baseline: float, says: str, so: str
) -> None:
    root = root_beside((1000.0, 1000.0), baseline, DRIFT_PCT)

    assert says in root.warning and root.warning.endswith(so)


@pytest.mark.parametrize("values", [(1050.0,), (900.0, 1100.0)])
def test_a_value_no_two_tests_agree_on_says_so_and_why_there_was_no_other(values: tuple[float, ...]) -> None:
    root = root_beside(values, 1000.0, DRIFT_PCT, "the cards were lost")

    assert root.value is not None
    assert root.warning.endswith(f"no two tests of the root agree on {root.value:.2f} (the cards were lost)")


def test_three_tests_that_all_read_apart_say_so_beside_the_median() -> None:
    root = root_beside((900.0, 1100.0, 1010.0), 1000.0, DRIFT_PCT)

    assert (root.value, root.warning) == (1010.0, "no two tests of the root agree on 1010.00")


def test_a_root_that_was_not_measured_says_why() -> None:
    root = root_beside((), 1000.0, DRIFT_PCT, "the cards were lost")

    assert root.value is None and "the cards were lost" in root.warning
