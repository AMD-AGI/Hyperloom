# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The native AgentX workload file a session writes for the workload its flags name, and what makes one valid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hyperloom.common.benchmark_config import is_agentx
from hyperloom.common.session_files import shared_options
from hyperloom.launch.speculative import DraftLimits
from hyperloom_common.io import atomic_write_text

_CANONICAL = "canonical"


def validate_agentx_benchmark(benchmark: dict) -> None:
    """Raise ``ValueError`` unless ``benchmark`` is a canonical AgentX workload a session can be measured on."""
    if not is_agentx(benchmark):
        raise ValueError("--benchmark-config currently requires benchmark.agentx: enable")
    agentx = benchmark["agentx"]
    if isinstance(agentx, dict) and agentx.get("mode", _CANONICAL) != _CANONICAL:
        raise ValueError("Optimization requires canonical AgentX; fast runs are diagnostic only")
    capture = benchmark.get("profiler", {}).get("torch_profiler", {})
    if capture.get("enabled"):
        raise ValueError("Disable torch_profiler in the benchmark YAML; the profile phase enables it separately")
    if capture.get("num_profiles", 1) != 1:
        raise ValueError(f"The YAML sets num_profiles {capture['num_profiles']}; a profile round captures one window")
    envs = benchmark.get("envs", {})
    required = ("framework", "model", "precision")
    if any(not benchmark.get(key) for key in required):
        raise ValueError("AgentX YAML requires framework, model and precision")
    if any(int(envs.get(key, 0)) <= 0 for key in ("TP", "CONC")):
        raise ValueError("AgentX YAML requires explicit positive envs.TP and envs.CONC for resource accounting")
    legacy = [key for key in envs if key.startswith(("AIPERF_", "AGENTX_", "AGENTIC_"))]
    if legacy:
        raise ValueError("Use the agentx configuration block instead of legacy client controls: " + ", ".join(legacy))
    DraftLimits.declared(benchmark)


@dataclass(frozen=True)
class AgentXWorkload:
    """A resolved Hyperloom workload. ``model_path`` is pinned only when it is a local directory, and then stands for
    the model: a ``--model`` bound to the written file must name it. ``duration_sec`` is the trace window written as
    ``envs.DURATION``; ``None`` leaves the measuring harness's default."""

    framework: str
    model: str
    precision: str
    tp: int
    ep: int
    conc: int
    model_path: str = ""
    docker_image: str | None = None
    duration_sec: int | None = None


def write_agentx_benchmark(target: Path, workload: AgentXWorkload) -> None:
    """Write ``workload`` to ``target`` in the public AgentX workload schema, ``664`` below shared storage unless it
    holds a credential."""
    benchmark: dict[str, Any] = {
        "framework": workload.framework,
        "model": workload.model,
        "precision": workload.precision,
        "run_mode": "local",
        "agentx": {"enabled": True, "mode": _CANONICAL, "launch_overrides": {"version": 1}},
        "envs": {"TP": workload.tp, "EP_SIZE": workload.ep, "CONC": workload.conc},
        "profiler": {"torch_profiler": {"enabled": False}},
    }
    if workload.model_path and Path(workload.model_path).is_dir():
        benchmark["envs"]["MODEL_PATH"] = str(Path(workload.model_path).resolve())
    if workload.duration_sec is not None:
        benchmark["envs"]["DURATION"] = workload.duration_sec
    if workload.docker_image:
        benchmark["docker_image"] = workload.docker_image
    validate_agentx_benchmark(benchmark)
    # replaced, never written in place: a later leg of the session may be another account of the group
    atomic_write_text(
        target, yaml.safe_dump({"benchmark": benchmark}, sort_keys=False), options=shared_options(benchmark)
    )


__all__ = ["AgentXWorkload", "validate_agentx_benchmark", "write_agentx_benchmark"]
