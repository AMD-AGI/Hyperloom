# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bring-up of a combo that does not serve: classify an attempt's boot, pin the trees it ran against, and the
mandate, setup-command rules and handed-over launch of its repair."""

from __future__ import annotations

from hyperloom.enablement.bringup.env_preflight import EnvVerdict, check_environment
from hyperloom.enablement.bringup.ladder import observation_summary
from hyperloom.enablement.bringup.log_reader import DEGRADED_UNREADABLE
from hyperloom.enablement.bringup.observe import observe_bringup, round_advanced
from hyperloom.enablement.bringup.persist import write_boot_observation
from hyperloom.enablement.bringup.trees import resolve_trees, write_trees

__all__ = [
    "DEGRADED_UNREADABLE",
    "EnvVerdict",
    "check_environment",
    "observation_summary",
    "observe_bringup",
    "resolve_trees",
    "round_advanced",
    "write_boot_observation",
    "write_trees",
]
