# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The AgentX MLPerf client switch."""

from __future__ import annotations

import os
from typing import Any

from hyperloom.rounds.agentx_workload import is_agentx_client_key, pin_mlperf_round_concurrency


def apply_agentx_switch(
    bench: dict[str, Any],
    model_path: str | None = None,
    *,
    active: bool,
) -> None:
    """Switch serving-framework benchmarks to the independent MLPerf client when ``active`` (an AgentX session).

    The AgentX derivations read the process environment, which already holds the operator's ``--extra-env`` pins
    (exported by ``_export_operator_launch_shape``), so they resolve each knob as every other reader does.
    """
    from hyperloom.rounds.agentx_workload import is_mlperf_backend

    if not active or not is_mlperf_backend():
        return
    from hyperloom.frameworks import framework_registry

    framework = str(bench.get("framework") or "").strip().lower()
    if not framework or framework_registry.is_scriptable(framework):
        return
    envs = bench.setdefault("envs", {})
    from hyperloom.rounds.agentx_workload import (
        BACKEND_ENV,
        MLPERF_PORT,
        MLPERF_SERVED_MODEL,
        agentx_client_script,
        mlperf_flow,
        mlperf_trajectories,
    )

    _agentx_env = dict(os.environ)
    bench["benchmark_script"] = agentx_client_script(_agentx_env)
    envs["RUN_EVAL"] = "false"
    envs["MODEL"] = str(model_path or bench.get("model") or os.environ.get("MODEL_PATH", "")).strip()
    envs["FRAMEWORK"] = framework
    for key, value in _agentx_env.items():
        if is_agentx_client_key(key, _agentx_env):
            envs[key] = value
    envs[BACKEND_ENV] = "mlperf"
    # The harness dials a fixed port and model name. Pinning both here is the
    # one place they are enforced, so a recipe PORT cannot leave the server
    # and the client on different sockets.
    envs["PORT"] = str(MLPERF_PORT)
    envs["MLPERF_AGENTIC_MODEL"] = MLPERF_SERVED_MODEL
    # Settled once here; the client reads these back.
    envs["MLPERF_AGENTIC_FLOW"] = mlperf_flow(envs)
    envs["AGENTIC_NUM_TRAJECTORIES"] = str(mlperf_trajectories(envs))
    envs.setdefault("MLPERF_ENDPOINTS_DIR", os.environ.get("MLPERF_ENDPOINTS_DIR") or "/opt/mlperf-endpoints")
    envs.setdefault(
        "MLPERF_AGENTIC_HARDWARE", os.environ.get("MLPERF_AGENTIC_HARDWARE") or os.environ.get("GPU_TYPE", "")
    )
    # The round's CONC is what the measurement is recorded under. A baseline
    # YAML that already carries AGENTIC_CONCURRENCY must not freeze it.
    envs["CONC"] = str(envs.get("CONC") or os.environ.get("CONC") or 16)
    pin_mlperf_round_concurrency(envs)
