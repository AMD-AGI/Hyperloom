# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's root measured again in FINAL, beside the candidates.

The session's baseline is measured at its start, hours before FINAL measures the commit it hands on. A machine that was
slow then leaves a baseline that is too low, and a gain over it that is too high. So FINAL cold-starts the root once, in
the same queue as its candidates, and the gain it reports is over the higher of the two values
(:attr:`RootBeside.reference`): what slows a server down lowers what it reads, at either time.
"""

from __future__ import annotations

from dataclasses import dataclass

from hyperloom.scheduling.final_steps import Step

#: What the root is called among FINAL's steps.
ROOT_LABEL = "root"


@dataclass(frozen=True)
class RootStart:
    """What the root's cold start left: the ``value`` it read, or in ``error`` why it read none."""

    value: float | None = None
    error: str = ""


#: The root's cold start, a step of its own: a FINAL that a leg cut does not run it again once it gave a value.
COLD_START = Step("cold-start", RootStart, undecided=lambda start: start.value is None)


@dataclass(frozen=True)
class RootBeside:
    """The root as FINAL measured it: ``value``, ``None`` when that gave none and ``error`` says why; the session's
    ``baseline``; and ``reference``, the higher of the two, which the gains are over, ``None`` without a ``value``."""

    baseline: float
    value: float | None = None
    reference: float | None = None
    error: str = ""


def root_beside(start: RootStart, baseline: float) -> RootBeside:
    """What the root's cold start ``start`` says beside the session's ``baseline``."""

    reference = None if start.value is None else max(start.value, baseline)
    return RootBeside(baseline, start.value, reference, start.error)


__all__ = [
    "COLD_START",
    "ROOT_LABEL",
    "RootBeside",
    "RootStart",
    "root_beside",
]
