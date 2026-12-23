# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Compatibility: the analysis moved to ruppell.engine (numpy, several processes)."""

from ruppell.engine import Analysis, Proc, analyze_run, demangle, merge_report, short_name

__all__ = ["Analysis", "Proc", "analyze_run", "demangle", "merge_report", "short_name"]
