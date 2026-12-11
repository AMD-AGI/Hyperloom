# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the PR Monitor tool surface."""

from __future__ import annotations

from hyperloom.orchestrator.policy.gate import PR_MONITOR_TOOL_NAMES as _PR_MONITOR_TOOL_NAMES


def test_pr_monitor_tool_names_count():
    assert len(_PR_MONITOR_TOOL_NAMES) == 12
