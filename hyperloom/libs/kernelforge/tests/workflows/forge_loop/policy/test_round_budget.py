# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether the remaining campaign budget admits another round."""

from __future__ import annotations

from kernelforge.workflows.forge_loop.policy.round_budget import (
    DISPATCH_FLOOR_SEC,
    DISPATCH_SESSION_SEC,
    MAX_HARVEST_RESERVE_FRACTION,
    MEASUREMENT_SEC,
    MERGE_RESERVE_SEC,
    admit_dispatch,
    lane_round_timeout_sec,
    merge_session_timeout_sec,
)


def test_a_round_is_admitted_when_a_session_and_its_measurement_fit():
    required = max(DISPATCH_FLOOR_SEC, DISPATCH_SESSION_SEC + MEASUREMENT_SEC)

    admitted = admit_dispatch(remaining_sec=required)
    refused = admit_dispatch(remaining_sec=required - 1.0)

    assert (admitted.admitted, admitted.required_sec) == (True, required)
    assert refused.admitted is False
    assert f"{required / 60:.0f} min needed" in refused.summary()
    assert f"{(required - 1.0) / 60:.0f} min remain" in refused.summary()


def test_a_rounds_price_does_not_depend_on_how_many_lanes_it_runs():
    """The lanes of a round run side by side, so a wider round costs no more of the clock."""
    assert admit_dispatch(remaining_sec=10_000.0).required_sec == admit_dispatch(remaining_sec=1.0).required_sec


def test_lane_round_timeout_holds_back_measurement_and_native_build_reserve():
    assert lane_round_timeout_sec(remaining_sec=3600.0) == 3600.0 - (MEASUREMENT_SEC + MERGE_RESERVE_SEC)
    assert lane_round_timeout_sec(remaining_sec=7200.0, measurement_reserve_sec=MEASUREMENT_SEC + 900.0) == 5700.0


def test_lane_round_timeout_caps_reserve_on_short_budgets_and_floors_at_zero():
    assert lane_round_timeout_sec(remaining_sec=100.0) == 100.0 * (1.0 - MAX_HARVEST_RESERVE_FRACTION)
    assert lane_round_timeout_sec(remaining_sec=0.0) == 0.0
    assert lane_round_timeout_sec(remaining_sec=-5.0) == 0.0


def test_merge_session_timeout_leaves_measurement_reserve():
    assert merge_session_timeout_sec(remaining_sec=1000.0) == 1000.0 - MEASUREMENT_SEC
    assert merge_session_timeout_sec(remaining_sec=MEASUREMENT_SEC) == 0.0
    assert merge_session_timeout_sec(remaining_sec=100.0) == 0.0
