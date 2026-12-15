# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The round time budgets: the operator's benchmark caps, a session deadline handed to another process, and the
sentinel returncodes of a round the run stopped (``round_stops``)."""

from __future__ import annotations

import time

import pytest

from hyperloom.rounds.round_stops import SESSION_TIME_EXHAUSTED_RETURNCODE
from hyperloom.rounds.subprocess_kill import session_deadline_to_remaining_sec


@pytest.mark.parametrize(
    "name", ["INFERENCE_OPTIMIZER_BENCHMARK_SILENCE_TIMEOUT_SEC", "INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC"]
)
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf", "bad", ""])
def test_benchmark_timeouts_reject_invalid_overrides(name, value):
    from hyperloom.rounds import subprocess_kill as sk

    with pytest.raises(ValueError, match=name):
        sk.resolve_benchmark_timeouts({name: value})


def test_benchmark_timeouts_have_one_finite_positive_policy():
    from hyperloom.rounds import subprocess_kill as sk

    assert sk.resolve_benchmark_timeouts({}) == (600.0, 7800.0)
    assert sk.resolve_benchmark_timeouts({"INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC": "42.5"}) == (600.0, 42.5)


class TestSessionDeadlineCrossesAProcessBoundary:
    """A ``time.monotonic()`` instant is only meaningful in the process that read it.

    Handing the absolute deadline to another process would name an instant on its
    own clock, whose origin is unrelated -- an immediate kill or one
    that never fires, both silently. Only a duration survives the trip.
    """

    def test_an_unbounded_budget_stays_unbounded(self):
        assert session_deadline_to_remaining_sec(None) is None

    def test_a_deadline_becomes_the_seconds_it_has_left(self, monkeypatch):
        monkeypatch.setattr(time, "monotonic", lambda: 1000.0)
        assert session_deadline_to_remaining_sec(1300.0) == pytest.approx(300.0)

    def test_a_spent_budget_crosses_as_a_non_positive_duration(self, monkeypatch):
        """Not floored at zero: the receiver must reap, not read it as "no budget given"."""
        monkeypatch.setattr(time, "monotonic", lambda: 1000.0)
        assert session_deadline_to_remaining_sec(940.0) == pytest.approx(-60.0)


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
