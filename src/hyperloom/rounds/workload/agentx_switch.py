# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The AgentX MLPerf client switch."""

from __future__ import annotations

import os
from typing import Any, Mapping

from hyperloom.common.agentx_workload import is_agentx_client_key, pin_mlperf_round_concurrency

from ..serving.server_argv import add_server_arg_unless_pinned


def agentx_env_for_conc(conc: int | None = None) -> "Mapping[str, str]":
    """The environment the AgentX derivations read, carrying a rung's own CONC.

    The operator's ``--extra-env`` pins are already in the process environment,
    exported by ``_export_operator_launch_shape``, so no layer over it is needed
    here -- re-merging them would make this reader resolve a knob differently
    from every other one.

    The AgentX warmup scales with ``CONC``, so every bound derived from it is
    linear in the concurrency being measured, not in the one the session was
    launched at.

    Args:
        conc: The rung's concurrency, or ``None`` to read the session's.

    Returns:
        The process environment, with ``CONC`` replaced when a rung concurrency
        is given.
    """
    env = dict(os.environ)
    if conc and conc > 0:
        env["CONC"] = str(conc)
    return env


def apply_agentx_switch(
    bench: dict[str, Any],
    model_path: str | None = None,
    *,
    conc: Any = None,
    active: bool,
) -> None:
    """Switch serving-framework benchmarks to the independent MLPerf client when ``active`` (an AgentX session).

    ``conc`` is the concurrency this round will run at; the inner benchmark cap
    and the client's warmup grace are derived from it (see :func:`agentx_env_for_conc`).
    """
    from hyperloom.common.agentx_workload import is_mlperf_backend

    if not active or not is_mlperf_backend():
        return
    from hyperloom.frameworks import framework_registry

    framework = str(bench.get("framework") or "").strip().lower()
    if not framework or framework_registry.is_scriptable(framework):
        return
    envs = bench.setdefault("envs", {})
    from hyperloom.common.agentx_workload import (
        BACKEND_ENV,
        MLPERF_PORT,
        MLPERF_SERVED_MODEL,
        agentx_client_script,
        mlperf_flow,
        mlperf_trajectories,
    )

    _agentx_env = agentx_env_for_conc(conc)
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
    envs["CONC"] = str(conc or envs.get("CONC") or os.environ.get("CONC") or 16)
    pin_mlperf_round_concurrency(envs)
    add_server_arg_unless_pinned(
        envs,
        framework,
        f"--served-model-name {MLPERF_SERVED_MODEL}",
        pinned_by=("--served-model-name", "--served_model_name"),
    )
