# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The native AgentX workload file a session writes for the workload its flags name."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hyperloom.common.session_files import shared_options
from hyperloom_common.io import atomic_write_text

_CANONICAL = "canonical"


def _require_measurable(benchmark: dict[str, Any]) -> None:
    """Raise ``ValueError`` unless ``benchmark`` names what a session is measured on and accounts for."""
    if any(not benchmark.get(key) for key in ("framework", "model", "precision")):
        raise ValueError("AgentX YAML requires framework, model and precision")
    if any(int(benchmark["envs"].get(key, 0)) <= 0 for key in ("TP", "CONC")):
        raise ValueError("AgentX YAML requires explicit positive envs.TP and envs.CONC for resource accounting")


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
    _require_measurable(benchmark)
    # replaced, never written in place: a later leg of the session may be another account of the group
    atomic_write_text(
        target, yaml.safe_dump({"benchmark": benchmark}, sort_keys=False), options=shared_options(benchmark)
    )


__all__ = ["AgentXWorkload", "write_agentx_benchmark"]
