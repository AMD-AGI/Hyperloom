# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The workload shape the Coordinator's session recorded, as the round library takes it."""

from __future__ import annotations

from hyperloom.common.workspace import session_dir
from hyperloom.rounds.workload.workload_envs import WorkloadShape

from .shared_state import SharedState


def session_workload_shape() -> WorkloadShape:
    """The shape the current session's saved state records."""
    state = SharedState.load_or_init(session_dir())
    return WorkloadShape(
        tp=state.tp,
        ep=state.ep,
        conc=state.conc,
        isl=state.isl,
        osl=state.osl,
        max_model_len=state.max_model_len,
        precision=state.precision,
        profile_osl=state.profile_osl,
        benchmark_mode=state.benchmark_mode,
    )
