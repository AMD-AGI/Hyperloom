# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How an enablement ended: whether the combo is enabled, what its baseline measured, and why it stopped."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from hyperloom.enablement.bringup.boot_observation import ENV_FAULT
from hyperloom.common.gain_math import DEFAULT_ENABLEMENT_ACCURACY_FLOOR

VERDICT_SCHEMA = "hyperloom-enablement-verdict/1"


class Origin(str, Enum):
    """What the first baseline showed: it passed, its server did not serve, or it served below the accuracy floor."""

    NONE = "none"
    BOOT = "boot"
    EVAL = "eval"


class StopReason(str, Enum):
    """Why a combo was left not enabled."""

    #: As many rounds in a row as the driver allows changed nothing the gate keeps.
    ATTEMPTS_EXHAUSTED = "enablement_attempts_exhausted"
    #: The host cannot hold the combo; no round ran.
    ENVIRONMENT_FAULT = ENV_FAULT
    #: A test ended for a reason that is the machine's, which says nothing of the combo.
    MEASUREMENT_FAILED = "measurement_failed"
    #: A setup command replaced a component of the stack the tests are measured on.
    STACK_CHANGED = "stack_changed"
    #: An install was made in this environment, and the repair cannot go on from what it left.
    ENVIRONMENT_CHANGED = "environment_changed"
    TIME_EXHAUSTED = "time_exhausted"
    SIGNAL = "signal"
    #: The combo passed, but its launch or its patches cannot be left for the next session.
    NOT_HANDED_OVER = "not_handed_over"


@dataclass(frozen=True)
class Reading:
    """What a baseline measured: its graded metric and value, and its accuracy; ``None`` where it measured none."""

    metric: str = ""
    value: float | None = None
    accuracy: float | None = None


@dataclass(frozen=True)
class Verdict:
    """The conclusion of one run. ``enabled`` says a base launch was handed over; ``reading`` is the last baseline
    that served; ``unsupported`` are the installs a specialist asked for that no round of this framework carries out;
    ``left_in_place`` names what the run left in the environment that no launch carries, as a recipe names it."""

    enabled: bool
    origin: Origin
    rounds: int
    reading: Reading = Reading()
    stop_reason: StopReason | None = None
    detail: str = ""
    unsupported: tuple[Mapping[str, object], ...] = ()
    left_in_place: tuple[str, ...] = ()

    @property
    def exit_code(self) -> int:
        return 0 if self.enabled else 1

    def to_document(self) -> dict[str, object]:
        return {
            "schema": VERDICT_SCHEMA,
            "enabled": self.enabled,
            "origin": self.origin.value,
            "rounds": self.rounds,
            "metric": self.reading.metric,
            "value": self.reading.value,
            "accuracy": self.reading.accuracy,
            "accuracy_floor": DEFAULT_ENABLEMENT_ACCURACY_FLOOR,
            "stop_reason": "" if self.stop_reason is None else self.stop_reason.value,
            "detail": self.detail,
            "unsupported": [dict(request) for request in self.unsupported],
            "left_in_place": list(self.left_in_place),
        }


__all__ = ["VERDICT_SCHEMA", "Origin", "Reading", "StopReason", "Verdict"]
