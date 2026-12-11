# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coverage for specialist prompt builder focus templates + section branches."""

from __future__ import annotations


from hyperloom.common.failure_signature import classify_failure


# Every enablement round is dispatched on a classified verdict.
_DISPATCHED = classify_failure("ValueError: Model architectures ['MixtralForCausalLM'] are not supported.").to_dict()


class TestTheAgentXWorkloadBranch:
    """A specialist on an agentic replay must not be handed the ISL/OSL knobs: they are inert placeholders there."""
