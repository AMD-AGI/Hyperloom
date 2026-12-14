# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Minimal single-GPU local benchmark configs for tests that materialize a launch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

QWEN3_8B = "/path/models/Qwen-Qwen3-8B"


def write_sglang_yaml(path: Path, model: str = QWEN3_8B) -> Path:
    cfg = {
        "benchmark": {
            "framework": "sglang",
            "model": model,
            "precision": "bf16",
            "run_mode": "local",
            "envs": {"TP": 1, "CONC": 8, "ISL": 256, "OSL": 256},
            "timeout_seconds": 600,
            "profiler": {
                "torch_profiler": {"enabled": False},
                "system_profiler": {"enabled": False},
            },
            "gpu_selection": {"auto": False},
        }
    }
    with path.open("w") as f:
        yaml.safe_dump(cfg, f)
    return path


def write_benchmark_yaml(
    path: Path,
    *,
    model: str = QWEN3_8B,
    framework: str = "sglang",
    precision: str = "bf16",
    benchmark_script: str | None = "sglang_mi300x.sh",
) -> None:
    """Write a single-GPU local benchmark config with profiling off; a ``None`` script leaves the key unset."""
    benchmark: dict[str, Any] = {
        "framework": framework,
        "model": model,
        "precision": precision,
        "run_mode": "local",
        "envs": {"TP": 1, "CONC": 8, "ISL": 256, "OSL": 256},
        "timeout_seconds": 600,
        "profiler": {
            "torch_profiler": {"enabled": False},
            "system_profiler": {"enabled": False},
        },
        "gpu_selection": {"auto": False},
    }
    if benchmark_script is not None:
        benchmark["benchmark_script"] = benchmark_script
    with path.open("w") as f:
        yaml.safe_dump({"benchmark": benchmark}, f)
