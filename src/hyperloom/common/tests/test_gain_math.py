# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The gain arithmetic's edge branches."""

from __future__ import annotations


import pytest


def test_gain_math_branches() -> None:
    from hyperloom.common import gain_math

    assert gain_math.gain_pct(0, 100.0) is None
    assert gain_math.gain_pct(120.0, 0.0) is None
    assert gain_math.gain_pct(110.0, 100.0) == pytest.approx(10.0)

    assert gain_math.gain_pct_or_zero(120.0, 0.0) == 0.0
    assert gain_math.gain_pct_or_zero(90.0, 100.0) == pytest.approx(-10.0)

    assert gain_math.incremental_gain_pct(120.0, 0.0) is None
    assert gain_math.incremental_gain_pct(110.0, 100.0) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("baseline", "candidate", "threshold", "passed"),
    [
        (0.0, 0.42, None, True),
        (-0.1, 0.0, None, True),
        (0.80, 0.76, None, True),
        (0.80, 0.70, None, False),
        (0.80, 0.70, 0.11, True),
        (0.80, 0.68, 0.10, False),
    ],
    ids=["zero baseline", "negative baseline", "inside default", "outside default", "inside custom", "outside custom"],
)
def test_a_candidate_passes_within_the_threshold_of_a_scored_baseline(baseline, candidate, threshold, passed) -> None:
    from hyperloom.common.gain_math import accuracy_passed

    kwargs = {} if threshold is None else {"threshold": threshold}
    assert accuracy_passed(baseline, candidate, **kwargs) is passed


@pytest.mark.parametrize(
    ("score", "floor", "expected"),
    [
        (0.5, 0.2, True),
        (0.2, 0.2, True),
        (0.19, 0.2, False),
        (0.0, 0.0, False),
        (-0.1, 0.0, False),
        (None, 0.0, False),
        (True, 0.0, False),
        (float("nan"), 0.0, False),
        (float("inf"), 0.0, False),
        ("0.5", 0.2, False),
    ],
)
def test_a_score_meets_the_floor_only_when_it_is_a_positive_finite_number_at_or_above_it(
    score, floor, expected
) -> None:
    from hyperloom.common.gain_math import accuracy_meets_floor

    assert accuracy_meets_floor(score, floor) is expected


def test_the_default_floor_rejects_a_collapsed_model() -> None:
    from hyperloom.common.gain_math import DEFAULT_ENABLEMENT_ACCURACY_FLOOR, accuracy_meets_floor

    assert DEFAULT_ENABLEMENT_ACCURACY_FLOOR > 0.0
    assert not accuracy_meets_floor(0.00076, DEFAULT_ENABLEMENT_ACCURACY_FLOOR)
