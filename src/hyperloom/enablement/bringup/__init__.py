# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bring-up of a combo that does not serve: classify an attempt's boot, pin the trees it ran against, and the
mandate, setup-command rules and handed-over launch of its repair."""

from __future__ import annotations

from hyperloom.enablement.bringup.argv_refusal import ARGV_INVALID, argv_invalid_observation
from hyperloom.enablement.bringup.env_preflight import (
    ENV_FAULT,
    EnvVerdict,
    check_environment,
)
from hyperloom.enablement.bringup.ladder import observation_summary
from hyperloom.enablement.bringup.observe import (
    observe_bringup,
    recorded_verdict,
    round_advanced,
    round_outcome_unchanged,
    session_root,
    verdict_of,
)
from hyperloom.enablement.bringup.persist import (
    DEGRADED_NO_PATH,
    DEGRADED_UNREADABLE,
    load_boot_observation,
    write_boot_observation,
)
from hyperloom.enablement.bringup.trees import resolve_trees, write_trees

__all__ = [
    "ARGV_INVALID",
    "DEGRADED_NO_PATH",
    "DEGRADED_UNREADABLE",
    "ENV_FAULT",
    "EnvVerdict",
    "argv_invalid_observation",
    "check_environment",
    "load_boot_observation",
    "observation_summary",
    "observe_bringup",
    "recorded_verdict",
    "resolve_trees",
    "round_advanced",
    "round_outcome_unchanged",
    "session_root",
    "verdict_of",
    "write_boot_observation",
    "write_trees",
]
