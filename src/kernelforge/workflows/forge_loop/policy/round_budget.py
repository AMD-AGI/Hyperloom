# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether the remaining campaign budget can pay for another round."""

from __future__ import annotations

from dataclasses import dataclass

# What a round's sessions are priced at: the median production session (12.3 min). A round's lanes run side by side,
# so its width does not change what it costs on the clock.
DISPATCH_SESSION_SEC = 738.0

# The floor under the requirement: the p90 production session (34.6 min) less the 15-minute grace a 10.75 h budget
# left before an 11 h external kill.
DISPATCH_FLOOR_SEC = 1176.0

# What the canonical validation and benchmark of a round's candidate are priced at.
MEASUREMENT_SEC = 600.0

# Time held back for a multi-lane merge session before canonical validation runs.
MERGE_RESERVE_SEC = 300.0

# Cap the harvest reserve at a quarter of what remains so short budgets still give lanes time to run.
MAX_HARVEST_RESERVE_FRACTION = 0.25


@dataclass(frozen=True)
class DispatchAdmission:
    """The decision on starting a round, and every number it was made from."""

    admitted: bool
    remaining_sec: float
    required_sec: float

    def summary(self) -> str:
        """One line naming the decision's cost breakdown, in minutes."""
        return (
            f"{self.required_sec / 60:.0f} min needed (session {DISPATCH_SESSION_SEC / 60:.0f}, measurement "
            f"{MEASUREMENT_SEC / 60:.0f}); {self.remaining_sec / 60:.0f} min remain"
        )


def admit_dispatch(*, remaining_sec: float) -> DispatchAdmission:
    """Decide whether a round may start its sessions with enough budget left to run and measure them."""
    required_sec = max(DISPATCH_FLOOR_SEC, DISPATCH_SESSION_SEC + MEASUREMENT_SEC)
    return DispatchAdmission(
        admitted=remaining_sec >= required_sec, remaining_sec=remaining_sec, required_sec=required_sec
    )


def lane_round_timeout_sec(
    *,
    remaining_sec: float,
    measurement_reserve_sec: float = MEASUREMENT_SEC + MERGE_RESERVE_SEC,
    max_reserve_fraction: float = MAX_HARVEST_RESERVE_FRACTION,
) -> float:
    """Wall-clock ceiling for a round's parallel lane sessions, holding back room to merge and validate winners.

    Reserves ``measurement_reserve_sec`` (default: :data:`MEASUREMENT_SEC` + :data:`MERGE_RESERVE_SEC`, or a
    caller-provided estimate adding ``build_timeout_sec`` for native compiled backends), capped at
    ``max_reserve_fraction`` of ``remaining_sec`` so short budgets still let lanes run. Returns ``0.0`` when
    ``remaining_sec <= 0``.
    """
    if remaining_sec <= 0:
        return 0.0
    reserve = min(max(0.0, measurement_reserve_sec), remaining_sec * max(0.0, min(1.0, max_reserve_fraction)))
    return max(0.0, remaining_sec - reserve)


def merge_session_timeout_sec(
    *,
    remaining_sec: float,
    measurement_reserve_sec: float = MEASUREMENT_SEC,
) -> float:
    """Wall-clock ceiling for the post-round merge session, leaving ``measurement_reserve_sec`` for canonical scoring.

    Returns ``0.0`` when the remaining budget can only pay for canonical measurement of the best already-applied lane.
    """
    return max(0.0, float(remaining_sec) - max(0.0, float(measurement_reserve_sec)))
