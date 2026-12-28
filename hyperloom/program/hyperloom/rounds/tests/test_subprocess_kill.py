# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The round time budgets: the operator's benchmark caps, and the sentinel returncodes of a round the run stopped
(``round_stops``)."""

from __future__ import annotations


import pytest

from hyperloom.rounds.round_stops import SESSION_TIME_EXHAUSTED_RETURNCODE


@pytest.mark.parametrize("name", ["HYPERLOOM_BENCHMARK_SILENCE_TIMEOUT_SEC", "HYPERLOOM_BENCHMARK_TIMEOUT_SEC"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf", "bad", ""])
def test_benchmark_timeouts_reject_invalid_overrides(name, value):
    from hyperloom.rounds import subprocess_kill as sk

    with pytest.raises(ValueError, match=name):
        sk.resolve_benchmark_timeouts({name: value})


def test_benchmark_timeouts_have_one_finite_positive_policy():
    from hyperloom.rounds import subprocess_kill as sk

    assert sk.resolve_benchmark_timeouts({}) == (600.0, 7800.0)
    assert sk.resolve_benchmark_timeouts({"HYPERLOOM_BENCHMARK_TIMEOUT_SEC": "42.5"}) == (600.0, 42.5)


def _sentinel_returncodes() -> dict[int, set[str]]:
    """Map every sentinel returncode to the qualified names that claim it."""
    from hyperloom.rounds import round_stops

    assigned: dict[int, set[str]] = {}
    for name, value in vars(round_stops).items():
        if not isinstance(value, int) or isinstance(value, bool):
            continue
        if not (name.endswith(("_RETURNCODE", "_RC"))):
            continue
        assigned.setdefault(value, set()).add(f"round_stops.{name}")
    return assigned


def test_every_sentinel_returncode_names_exactly_one_cause():
    """A sentinel shared by two causes makes attribution a coin flip.

    The codes all arrive at their consumer as a plain ``returncode``, so a new
    one can quietly reuse a number already taken.
    """
    assigned = _sentinel_returncodes()

    collisions = {code: sorted(names) for code, names in assigned.items() if len(names) > 1}
    assert not collisions, f"sentinel return codes collide: {collisions}"
    assert SESSION_TIME_EXHAUSTED_RETURNCODE in assigned
