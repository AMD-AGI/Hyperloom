# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A baseline round's run directory, as the handover writer reads it."""

from __future__ import annotations

import json
from pathlib import Path

from hyperloom.orchestrator.enablement.handover.writer import MeasuredBaseline
from inference_suite.contracts import BaseLaunch
from inference_suite.contracts.config import GoldenUse
from inference_suite.contracts.launch import (
    FrameworkCheck,
    Launch,
    LaunchArg,
    LaunchEnv,
    LayerSource,
    ToolPins,
    VersionCheck,
)
from inference_suite.contracts.layout import RunLayout


def measured_baseline(session: Path, base: BaseLaunch, args: list[LaunchArg], env: list[LaunchEnv]) -> MeasuredBaseline:
    """A baseline round of ``session`` that ran ``args`` and ``env`` under the guard and runner layers."""
    launch = Launch(
        base=base,
        config_sha256="0" * 64,
        golden_use=GoldenUse.APPLY,
        entrypoint=("/usr/bin/python3", "-m", "sglang.launch_server"),
        args=(*args, LaunchArg("--port", ("30000",), LayerSource.GUARD)),
        env_sources=(
            *env,
            LaunchEnv("ROCR_VISIBLE_DEVICES", "0", LayerSource.GUARD),
            LaunchEnv("PYTHONPATH", "/session/overlay", LayerSource.RUNNER),
        ),
        framework=FrameworkCheck("sglang", "0.5.21", "/usr/bin/python3", None, VersionCheck.NOT_APPLICABLE),
        tools=ToolPins("0" * 64),
    )
    layout = RunLayout(session / "runs" / "baseline-1")
    layout.root.mkdir(parents=True)
    layout.launch.write_text(json.dumps(launch.to_document()), encoding="utf-8")
    return MeasuredBaseline(run_dir=str(layout.root), throughput=1500.0, accuracy=0.72)
