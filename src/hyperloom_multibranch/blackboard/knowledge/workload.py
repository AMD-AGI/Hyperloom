# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The kind of workload a session profile names, which decides what the knowledge records say it was graded on: a
scriptable framework's script (xDiT) runs one, an AgentX trace replay names no input length, and any other session is
an InferenceX one."""

from __future__ import annotations

from hyperloom.inference_optimizer.framework_registry import is_scriptable
from hyperloom_multibranch.contracts.blackboard.records import SessionProfile
from hyperloom_multibranch.contracts.toolbox import WorkloadKind

__all__ = ["session_workload"]


def session_workload(profile: SessionProfile) -> WorkloadKind:
    """The kind of workload ``profile`` names."""

    if is_scriptable(profile.framework):
        return WorkloadKind.SCRIPTABLE
    return WorkloadKind.AGENTX if profile.isl is None else WorkloadKind.INFERENCEX
