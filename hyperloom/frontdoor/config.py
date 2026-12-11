# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The engine's config, from the campaign and its launch.

One JSON file, ``<session>/engine_config.json``, says the whole campaign to the engine: which pack, the model, the
launch, the operating point, the tree it may change, where its session goes and how long it may run. The campaign
runs where the command was run (``"@host"``): the front door calls no container tool.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hyperloom.frontdoor.flags import Campaign
from hyperloom.frontdoor.launch import Launch
from hyperloom.frontdoor.session import ENGINE_CONFIG, ENGINE_DIR

#: The engine's pack for a served text model on a synthetic workload.
PACK = "serving"
#: Measured prompts for each concurrent request.
PROMPTS_PER_CONCURRENCY = 5
ENV_PORT = "PORT"


def _minutes(hours: float) -> int | float:
    minutes = round(hours * 60, 3)
    return int(minutes) if minutes == int(minutes) else minutes


def build(
    campaign: Campaign,
    launch: Launch,
    *,
    session_dir: Path,
    engine_root: Path,
    workspace: Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The config of ``campaign`` on ``launch``."""
    environ = os.environ if environ is None else environ
    name, framework, tp = campaign.model_name, campaign.framework, launch.tp
    validator = engine_root / "packs" / PACK / "validator"
    config: dict[str, Any] = {
        "pack": PACK,
        "identity": f"hyperloom:{name}:{framework}:tp{tp}:c{campaign.conc}",
        "goal": (
            f"Raise {name}'s output throughput at C{campaign.conc} ({campaign.isl} in, {campaign.osl} out) "
            f"on {framework} at TP{tp}."
        ),
        "docker_container": "@host",
        "framework": framework,
        "model_path": campaign.model,
        "model_name": name,
        "tp": tp,
        "gpu_ids": list(range(tp)),
        "workspace_root": str(workspace),
        "session_root": str(session_dir / ENGINE_DIR),
        "server_flags": launch.flags,
        # The pack's bench reads its operating point from the server's environment.
        "server_env": {**launch.env, "ISL": str(campaign.isl), "OSL": str(campaign.osl), "NUM_GPUS": str(tp)},
        "concurrency": campaign.conc,
        "num_prompts": campaign.conc * PROMPTS_PER_CONCURRENCY,
        "isl": campaign.isl,
        "osl": campaign.osl,
        "bench_script": str(validator / "bench.sh"),
        "correctness_script": str(validator / "correctness.sh"),
        "time_budget_minutes": _minutes(campaign.max_hours),
        "review_gate": False,
    }
    port = environ.get(ENV_PORT, "").strip()
    if port.isdigit():
        config["port"] = int(port)
    if campaign.target_tput is not None:
        # 1.x's figure is the whole server's; the pack's metric is for each GPU.
        config["target"] = campaign.target_tput / tp
    if campaign.claude_model:
        config["agent_model"] = campaign.claude_model
    if campaign.no_kernel:
        config["policy"] = {"kernel_lane": "off"}
    return config


def write(config: Mapping[str, Any], session_dir: Path) -> Path:
    """Write the config into the session, readable by its owner alone: the server's environment may hold a secret."""
    path = session_dir / ENGINE_CONFIG
    scratch = path.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    scratch.chmod(0o600)
    scratch.replace(path)
    return path


__all__ = ["PACK", "build", "write"]
