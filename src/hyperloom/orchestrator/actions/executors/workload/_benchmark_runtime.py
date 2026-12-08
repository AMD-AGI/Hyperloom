# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runtime benchmark overrides shared by grid, baseline and profile launches."""

from __future__ import annotations

from typing import Any

from hyperloom.common.agentx_workload import is_agentx_client_script, pin_mlperf_round_concurrency
from hyperloom.inference_optimizer.session.paths import session_dir
from hyperloom.orchestrator.state.base_launch import session_cards

from ._agentx_switch import apply_agentx_switch
from ._framework_runtime import apply_scriptable_runtime_defaults
from ..gpu._gpu_pin import pin_rocr_visible_devices


def apply_runtime_benchmark_overrides(
    bench: dict[str, Any],
    *,
    model_path: str | None = None,
    gpu_type: str | None = None,
    benchmark_script: str | None = None,
    conc: Any = None,
) -> dict[str, Any]:
    """Apply the run's model, script and runner overrides to a rendered point YAML, whose shape it keeps."""
    agentx_mode = True if is_agentx_client_script(str(bench.get("benchmark_script") or "")) else None

    if model_path:
        bench["model"] = str(model_path)

    if benchmark_script:
        bench["benchmark_script"] = str(benchmark_script)

    apply_agentx_switch(bench, model_path, conc=conc, active=agentx_mode)

    envs: dict[str, Any] = bench.setdefault("envs", {})
    apply_scriptable_runtime_defaults(
        bench,
        envs,
        gpu_type=gpu_type,
        explicit_benchmark_script=bool(benchmark_script),
    )
    pin_mlperf_round_concurrency(envs)
    pin_rocr_visible_devices(envs, cards=session_cards(session_dir(), int(envs.get("TP", 1) or 1)))

    return envs
