# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A measurement's graded axes: what its snapshot carries, and the axis each backend grades on."""

from __future__ import annotations


import pytest

from hyperloom.common.perf_metric import (
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_INTVTY_P50,
    TPOT_P50_MS,
    decode_speed_of,
    graded_axes_of,
)


# A measured AgentX round: prefill dominates, so the two axes cannot be confused.
# e2e_norm_intvty_p90 is P10 of per-request OSL/E2EL_s (the slow-tail users).
_ANCHOR = {
    "tput": 183.44,
    "input_throughput": 25801.36,
    "output_throughput": 183.44,
    "total_throughput": 25984.80,
    "e2e_norm_intvty_p90": 22.56,
    "e2e_norm_intvty_p50": 56.55,
    "duration_seconds": 924.98,
    "request_error_rate": 0.0,
}


# --- both sides, one axis ---


def test_the_decode_speed_is_derived_from_the_tpot():
    assert decode_speed_of({**_ANCHOR, TPOT_P50_MS: 20.0}) == pytest.approx(50.0)
    assert decode_speed_of({**_ANCHOR, TPOT_P50_MS: 0.0}) is None


# --- the interactivity constraint travels with the objective ---


# --- grading against the session baseline ---


# --- the native integrate lane reads the same chokepoint ---


# --- the anchor chokepoint stays on the output axis ---


# --- a KEEP must not strip the axes off the anchor ---


def test_graded_axes_of_omits_what_was_not_measured():
    assert graded_axes_of({"output_throughput": 190.0}) == {}
    assert graded_axes_of({"total_token_throughput": 26500.0}) == {"total_throughput": 26500.0}
    assert graded_axes_of(None) == {}


# --- the persisted marker reaches the chokepoint ---


# --- what a baseline promotion leaves for the next comparison ---


# Comparability inputs ride the same snapshot as the graded axes, so an anchor carries what the gates read.
_COMPARABILITY = {
    GRADED_INTVTY_P50: 56.55,
    GRADED_DURATION: 924.98,
    GRADED_ERROR_RATE: 0.0,
}


def test_graded_axes_keep_a_zero_error_rate():
    """Zero is a measured flawless run, not a missing reading; dropping it would fail the gate on a perfect round."""
    axes = graded_axes_of({**_ANCHOR, GRADED_ERROR_RATE: 0.0})
    assert axes[GRADED_ERROR_RATE] == 0.0


def test_graded_axes_omit_an_unreported_error_rate():
    """Absent stays absent: a round that reported no rate must not read as a flawless one."""
    assert GRADED_ERROR_RATE not in graded_axes_of({**_ANCHOR, GRADED_ERROR_RATE: None})


def test_graded_axes_stamp_the_comparability_inputs_onto_a_winner():
    """A KEEP's current_best becomes the next anchor, so it must carry what the next round compares against."""
    axes = graded_axes_of({**_ANCHOR, **_COMPARABILITY})
    assert axes[GRADED_INTVTY_P50] == 56.55
    assert axes[GRADED_DURATION] == 924.98
    assert axes[GRADED_ERROR_RATE] == 0.0
