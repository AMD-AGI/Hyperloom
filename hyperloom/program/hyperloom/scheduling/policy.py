# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The scheduling policy a session runs under: the tuned values its decisions rest on, and the version naming them.

Each value stays a constant in the module that uses it; this module only lists which of them are policy, so that two
sessions run under different values tell apart in their manifest fingerprints. Values the run settings or the
manifest already carry, and constants that mirror the round library's own bounds, are not policy and stay out. A step
that adds or changes a policy constant adds it here in the same change.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import MappingProxyType

from hyperloom.blackboard import STALL_TESTS
from hyperloom.blackboard.rsi.frontier import PROBATION_SHARE, PROBATION_TESTS, SETTLED_TESTS
from hyperloom.blackboard.rsi.open_areas import CRASHED_OUT_FACTOR, FAILED_OP_LIMIT
from hyperloom.scheduling.budget import EXPLORE_SHARE, FINAL_SHARE
from hyperloom.scheduling.events import BIG_GAIN_BARS, BOTTLENECK_SHIFT_PP
from hyperloom.scheduling.explore import JUDGE_INTERVAL_SECONDS
from hyperloom.scheduling.final import SWEEP_DEGRADATION_PCT
from hyperloom.scheduling.widening import MIN_USEFUL_COLD_STARTS
from hyperloom.specialist.prompts import text_version

SCHEDULING_POLICY: Mapping[str, float] = MappingProxyType(
    {
        "MB_BIG_GAIN_BARS": BIG_GAIN_BARS,
        "MB_BOTTLENECK_SHIFT_PP": BOTTLENECK_SHIFT_PP,
        "MB_BRANCH_GRACE_TESTS": SETTLED_TESTS,
        "MB_CRASHED_OUT_FACTOR": CRASHED_OUT_FACTOR,
        "MB_EXPLORE_SHARE": EXPLORE_SHARE,
        "MB_FAILED_OP_LIMIT": FAILED_OP_LIMIT,
        "MB_FINAL_SHARE": FINAL_SHARE,
        "MB_JUDGE_INTERVAL_SECONDS": JUDGE_INTERVAL_SECONDS,
        "MB_MIN_USEFUL_COLD_STARTS": MIN_USEFUL_COLD_STARTS,
        "MB_PROBATION_SHARE": PROBATION_SHARE,
        "MB_PROBATION_TESTS": PROBATION_TESTS,
        "MB_SWEEP_DEGRADATION_PCT": SWEEP_DEGRADATION_PCT,
        "STALL_TESTS": STALL_TESTS,
    }
)


def policy_version(policy: Mapping[str, float]) -> str:
    """The first hex digits of the sha256 of ``policy``'s values by name, the same length as the prompt versions."""
    text = json.dumps(dict(policy), sort_keys=True)
    return text_version(text)


__all__ = ["SCHEDULING_POLICY", "policy_version"]
