# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Collect Loom's shutdown statistics into a profile bundle, without retaining unrelated server output."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from hyperloom.common.benchmark_config import BenchmarkPoint
from hyperloom.common.outside_facts import ENV_TP
from hyperloom.measure.loom_package import read_loom_document
from hyperloom.measure.user_tree import UserTreeError
from inference_suite.contracts import RunLayout

__all__ = ["HAL_TRACE", "collect_hal_statistics"]

HAL_TRACE = "loom-hal.json"
_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
_DISPATCH = re.compile(r"\bsession=\d+\s+dispatch\s+")
_ROW = re.compile(
    r"(\S+)\s+count=(\d{1,20})\s+total=(\d+(?:\.\d+)?)\s+(ns|us|ms|s)"
    r"\s+avg=\d+(?:\.\d+)?\s+(?:ns|us|ms|s)\b"
)


@dataclass
class _Dispatch:
    count: int = 0
    total_ms: float = 0.0


def _dense_geometry(point: BenchmarkPoint) -> dict[str, int] | None:
    """A single-GPU dense Qwen3.5 target. Never count a drafter or vision archive as target weights."""
    root = Path(point.model)
    if str(point.envs.get(ENV_TP)) != "1" or not (root / "llm_config.json").is_file():
        return None
    try:
        config = read_loom_document(root / "llm_config.json")
        if config.get("arch") != "qwen35" or config.get("num_experts") or config.get("experts"):
            return None
        card = read_loom_document(root / "model.json")
        (preset,) = card["presets"].values()
        service = card["variants"][preset["variant"]]["services"][preset["service"]]
        (archive,) = service["parameters"]["model"]["files"]
        name = config["gguf"]
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".gguf"):
            return None
        if archive["path"] != f"parameter/{name}":
            return None
        geometry = {key: config[key] for key in ("kv_layers", "kv_heads", "head_dim")}
        geometry["archive_bytes"] = (root / archive["path"]).stat().st_size
    except (OSError, UserTreeError, KeyError, TypeError, ValueError, AttributeError):
        # Generator metadata is optional and is not a condition for profiling.
        return None
    return geometry if all(type(value) is int and value > 0 for value in geometry.values()) else None


def collect_hal_statistics(workspace: Path, destination: Path, point: BenchmarkPoint) -> bool:
    """Sum repeated dispatches across HAL sessions. A missing or empty timing report is not a trace."""
    log = RunLayout(workspace).server_log
    if not log.is_file():
        return False
    rows: dict[str, _Dispatch] = defaultdict(_Dispatch)
    with log.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.lstrip().startswith("dropped_records=") and line.strip() != "dropped_records=0":
                # A full HAL buffer can drop a burst of kernels and bias the ranking.
                return False
            if start := _DISPATCH.search(line):
                match = _ROW.match(line, start.end())
                if not match:
                    # A partial table would inflate every remaining dispatch's share.
                    return False
                name, count, duration, unit = match.groups()
                row = rows[name]
                row.count += int(count)
                row.total_ms += float(duration) * _MS[unit]
    total = sum(row.total_ms for row in rows.values())
    if not math.isfinite(total) or total <= 0 or any(row.count <= 0 for row in rows.values()):
        return False
    destination.mkdir(parents=True, exist_ok=True)
    data = {"dispatches": {name: asdict(row) for name, row in rows.items()}, "dense_geometry": _dense_geometry(point)}
    (destination / HAL_TRACE).write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    return True
