# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coverage for specialist prompt builder focus templates + section branches."""

from __future__ import annotations


class TestTheAgentXWorkloadBranch:
    """A specialist on an agentic replay must not be handed the ISL/OSL knobs: they are inert placeholders there."""
