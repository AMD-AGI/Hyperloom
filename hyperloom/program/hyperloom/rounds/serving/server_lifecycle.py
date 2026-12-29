# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared single-node ``server_lifecycle`` helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from hyperloom.common.benchmark_config import BenchmarkPointError, read_benchmark_point
from hyperloom.common.ports import pick_server_port
from hyperloom.frameworks import framework_registry


log = logging.getLogger(__name__)

# The port ``resolve_lifecycle_params`` reports for a point it does not hold a server for. No round boots on it: a
# point naming no ``PORT`` gets a free one where its round reads it (``suite.rounds._round_point``).
REUSE_PORT_DEFAULT = 8888


def resolve_lifecycle_params(materialized_config_path: Path) -> dict[str, Any]:
    """Inspect the materialized YAML for server_lifecycle eligibility."""
    info: dict[str, Any] = {
        "eligible": False,
        "framework": "",
        "port": REUSE_PORT_DEFAULT,
        "reason": "",
    }
    try:
        point = read_benchmark_point(Path(materialized_config_path))
    except (OSError, yaml.YAMLError, BenchmarkPointError) as exc:
        info["reason"] = f"could not read materialized config: {exc}"
        return info
    info["framework"] = point.framework.lower()
    try:
        info["port"] = int(point.envs.get("PORT", REUSE_PORT_DEFAULT))
    except (TypeError, ValueError):
        info["port"] = REUSE_PORT_DEFAULT

    workload_kind = point.workload_kind.strip().lower()
    if workload_kind == framework_registry.SCRIPTABLE or framework_registry.is_scriptable(info["framework"]):
        info["reason"] = "scriptable framework (server-less; no server_lifecycle)"
        return info

    if point.torch_profiler:
        info["reason"] = "torch_profiler enabled (incompatible with reuse)"
        return info

    if point.rocprofv3_profiler:
        info["reason"] = "rocprofv3 profiler enabled (incompatible with reuse)"
        return info

    # A per-session free port rather than the fixed default: a server a prior attempt left up, or a co-tenant job,
    # may hold the default.
    info["port"] = pick_server_port()

    info["eligible"] = True
    return info


def inject_lifecycle(
    bench: dict[str, Any],
    *,
    cleanup: bool,
    pid_dir: Path | str,
    port: int,
) -> None:
    """Mutate ``bench`` in place to enable the server_lifecycle protocol."""
    bench["server_lifecycle"] = {
        "enabled": True,
        "cleanup": bool(cleanup),
        "force_reuse": False,
        "pid_dir": str(pid_dir),
    }
    # Pin PORT so every round of the lifecycle reaches the same server.
    envs = bench.setdefault("envs", {})
    envs["PORT"] = int(port)


def inject_lifecycle_settings(bench: dict[str, Any], settings: dict[str, Any]) -> None:
    """Enable the server_lifecycle protocol on ``bench`` from a grid's ``server_lifecycle`` settings."""
    inject_lifecycle(
        bench,
        cleanup=bool(settings.get("cleanup", True)),
        pid_dir=settings["pid_dir"],
        port=int(settings["port"]),
    )
