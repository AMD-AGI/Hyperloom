# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Evidence read from the trace digest's files beside its ``digest.md``.

The window comes from the digest's timeline (``trace_digest.json``) and the operator split from its op tables
(``ops.csv``). Values are in the units the predictor was trained on.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from hyperloom_common.jsonio import read_json
from hyperloom.orchestrator.trace_analysis.hl_trace.digest import DIGEST_JSON, OPS_CSV

_PERCENT = 100.0
#: The digest's categories the predictor names otherwise; the others it names as the digest does.
_PREDICTOR_CATEGORIES = {"Attention": "SDPA"}


def predictor_category(category: str) -> str:
    """The predictor's name for a category of the digest's op tables."""
    return _PREDICTOR_CATEGORIES.get(category, category)


def _window(timeline: dict[str, Any]) -> dict[str, Any] | None:
    """The four window timings, or ``None`` without a GPU span."""
    span = float(timeline.get("span_ms") or 0.0)
    if span <= 0:
        return None
    idle = _PERCENT * float(timeline["idle_ms"]) / span
    return {
        "total_gpu_time_ms": round(span, 3),
        # Busy is everything but idle: compute plus exposed communication and copies.
        "gpu_busy_pct": round(_PERCENT - idle, 2),
        "gpu_idle_pct": round(idle, 2),
        "exposed_comm_pct": round(_PERCENT * float(timeline["exposed_comm_ms"]) / span, 2),
    }


def _operators(ops: Path) -> dict[str, Any] | None:
    """GPU share per kernel category over every phase."""
    try:
        with ops.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return None
    total = sum(float(row["time_ms"]) for row in rows)
    category_ms: dict[str, float] = {}
    for row in rows:
        category = predictor_category(row["category"])
        category_ms[category] = category_ms.get(category, 0.0) + float(row["time_ms"])
    if not category_ms or total <= 0:
        return None
    category_pct = {category: round(_PERCENT * ms / total, 2) for category, ms in category_ms.items()}
    return {
        "top_bottleneck_category": max(category_pct, key=category_pct.__getitem__),
        "attribution_pct": None,
        "category_pct": category_pct,
        "top3_cumulative_pct": round(sum(sorted(category_pct.values(), reverse=True)[:3]), 2),
    }


def load_sidecars(analysis_md_path: Any) -> dict[str, Any]:
    """``window`` and ``operators``, each present only when its file yields it.

    Empty when the files are missing (a session recorded before the digest has none): a sidecar enriches the request
    and never gates it.
    """
    raw = str(analysis_md_path or "").strip()
    if not raw:
        return {}
    directory = Path(raw).parent
    timeline = read_json(directory / DIGEST_JSON, {}, require_dict=True).get("timeline") or {}
    found = {"window": _window(timeline), "operators": _operators(directory / OPS_CSV)}
    return {key: value for key, value in found.items() if value}
