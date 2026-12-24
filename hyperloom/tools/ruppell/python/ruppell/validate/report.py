# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A run's validation report, in two parts: what it takes of one process, and the run's own.

``part(analysis)`` is one process's side: its report, its clock offset, its side of the schema check, and
the three facts the limitations read. Plain values, so that a worker can hand it back and a database can
keep it. ``assemble(parts, merge, ...)`` is the report `ruppell export` writes to report.json and
`ruppell check` reads: every process's report, the limitations, the cross-rank merge and the schema.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Tuple

from ruppell import formats
from ruppell.limits import for_run
from ruppell.validate import schema


def clock_offset(clock) -> Optional[float]:
    """A process's clock minus realtime, ns: the median over its clock pairs (None without one)."""
    if not clock:
        return None
    diffs = sorted(((x[0] + x[1]) / 2.0) - x[2] for x in clock)
    return diffs[len(diffs) // 2]


def part(a) -> dict:
    """What the run's report takes of one process (an engine.Analysis)."""
    p = a.proc
    return {
        "label": p.label,
        "report": a.report,
        "clock_offset": clock_offset(p.clock),
        "meta": p.meta,
        "cpu_ops": bool(len(p.ops)),
        "copies_recorded": p.copies_recorded,
        "schema": schema.part(a),
    }


class Exported(NamedTuple):
    """What an export says of its own trace, for the run's report: the window of steps it kept, whether it
    drew flows, and the lanes it added where spans overlapped. A report made with no trace has none of them."""

    steps: Optional[Tuple[int, int]] = None
    flows: Optional[bool] = None
    lanes_added: Optional[int] = None


def assemble(
    parts: List[dict], merge: dict, run_dir: Optional[str] = None, exported: Optional[Exported] = None
) -> dict:
    """The run's validation report from its processes' parts, in the order of the run's process
    directories, and the cross-rank merge (engine.merge_report); ``exported``: what an export says of its
    trace."""
    from ruppell.adapters import not_attached

    steps, flows, lanes_added = exported or Exported()
    offsets: Dict[str, float] = {p["label"]: p["clock_offset"] for p in parts if p["clock_offset"] is not None}
    spread = (max(offsets.values()) - min(offsets.values())) if len(offsets) > 1 else 0.0
    return {
        formats.KEY: formats.of("report.json"),
        "processes": [p["report"] for p in parts],
        "limitations": for_run(
            parts[0]["meta"] if parts else None,
            cpu_ops=any(p["cpu_ops"] for p in parts),
            copies=all(p["copies_recorded"] for p in parts),
        ),
        "merge": {**merge, "clock_offset_spread_ns": spread},
        "schema": schema.combine([p["schema"] for p in parts]),
        # the adapters that found their framework changed and did not attach: their processes have no steps
        "adapters_not_active": not_attached(run_dir) if run_dir else [],
        "window": {"steps": list(steps) if steps else None},
        "flows": flows,
        "tracks": {"lanes_added_for_overlap": lanes_added},
    }
