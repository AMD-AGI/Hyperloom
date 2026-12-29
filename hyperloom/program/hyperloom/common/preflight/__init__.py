# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a run checks of its operator environment before it starts: the checkout's ``.env`` and the kernel-agent env
file loaded under the shell's own variables, the LLM credentials and endpoints, and the gateway's model catalog.

The session (:mod:`hyperloom.session.environment`) and ``hyperloom setup`` both read these, so they live
below either.
"""

from __future__ import annotations


class PreflightRefused(Exception):
    """The operator environment cannot run a session; the message, worded for the operator, says why."""
