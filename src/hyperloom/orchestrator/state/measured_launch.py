# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch the round of a measurement ran, read back from that round's ``launch.json``.

The record names the layer that set each flag and variable. The layers that describe the round itself are named here,
so every reader that reproduces a measured launch on another server leaves out the same ones.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from inference_suite.contracts.launch import Launch, LayerSource

from hyperloom.rounds.round_folder import read_round_launch

#: The layers of a round's launch that describe that round's runtime (model path, address, GPU mask, profiler), not
#: the configuration a consumer reproduces on its own server.
ROUND_LAYERS = frozenset({LayerSource.GUARD, LayerSource.PROFILE})
#: The runner's environment (its overlay path, its reap mark) belongs to the process that ran the round as well.
ROUND_ENV_LAYERS = ROUND_LAYERS | {LayerSource.RUNNER}


def measured_launch(measurement: Mapping[str, Any]) -> Launch | None:
    """The launch the run_dir ``measurement`` was taken in records; ``None`` for a round that left no ``launch.json``.

    Raises ``OSError``, ``ValueError`` (``LaunchError``) for a launch off contract.
    """
    workspace = str(measurement.get("benchmark_workspace") or "").strip()
    return read_round_launch(Path(workspace)) if workspace else None


__all__ = ["ROUND_ENV_LAYERS", "ROUND_LAYERS", "measured_launch"]
