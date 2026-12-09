# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Field projections shared by the SBD V6 event recorders."""

from __future__ import annotations

import functools
from collections.abc import Iterable
from typing import Any

from hyperloom_common.coerce import to_float, to_int, to_list, to_mapping
from hyperloom_common.timeutil import now_iso

__all__ = [
    "MAX_HOT_KERNELS",
    "MAX_WARNING_MESSAGE_CHARS",
    "STATUS_ORDER",
    "analysis_artifacts",
    "analysis_detail",
    "bool_or_none",
    "clip",
    "failure_row",
    "graded_axes",
    "now_iso_micros",
    "now_iso_seconds",
    "summarize_hot_kernels",
    "summarize_warnings",
    "text",
    "worst_status",
]

now_iso_seconds = functools.partial(now_iso, "seconds")

#: For rows whose order carries meaning and that land faster than one a second.
#: Ordering does not rest on this alone -- the wall clock is not monotonic across
#: an NTP step or a resume, so rows that must hold an order carry an explicit
#: ordinal and use the stamp only to read them by.
now_iso_micros = functools.partial(now_iso, "microseconds")

# The full candidate list already lives in the ``kernel_candidates`` artifact,
# so the event carries only the ranking head. 15 matches the
# ``hot_kernels_top15`` slice that the pipeline itself routes on.
MAX_HOT_KERNELS = 15

# Warning payloads carry long remediation prose.
MAX_WARNING_MESSAGE_CHARS = 600


def clip(value: Any, limit: int = MAX_WARNING_MESSAGE_CHARS) -> str:
    """Coerce to str and clip to ``limit`` characters with an elision marker."""
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [+{len(text) - limit} chars]"


def bool_or_none(value: Any) -> bool | None:
    """``bool(value)`` when a value was recorded, else ``None``.

    A tri-state flag needs the coercion to stop at ``None`` rather than fold it
    to ``False``: "the framework never answered" and "the answer was no" are
    different facts, and ``bool(None)`` erases the difference.
    """
    return None if value is None else bool(value)


def text(value: Any) -> str:
    """Coerce to a plain string, treating ``None`` as empty."""
    return str(value or "")


def graded_axes(source: Any) -> dict[str, Any]:
    """The graded axes a measurement carries, as explicit nulls where it carries none.

    A synthetic run measures none of the AgentX-only axes (``output_tput_per_gpu`` is set whenever TP is known) and
    an AgentX round can be missing any one. Absent keys would leave a reader unable to tell an unmeasured axis from
    one the framework failed to report, and zero reads as "measured, and it was zero", so every axis is always
    present.

    Recorded beside a round's output-axis figures rather than instead of them: an AgentX session is ranked on the
    median interactivity percentile with the slow tail, total token throughput and decode speed held as guards, and
    none of that is recoverable from the output axis -- on the canonical corpus the two throughputs differ by roughly
    two orders of magnitude.
    """
    from hyperloom.common.perf_metric import GRADED_AXIS_KEYS, graded_axes_of

    axes = graded_axes_of(source)
    return {key: to_float(axes.get(key)) for key in GRADED_AXIS_KEYS}


def summarize_hot_kernels(rows: Any) -> dict[str, Any]:
    """Project the hot-kernel ranking head into the event."""
    candidates = [row for row in to_list(rows) if isinstance(row, dict)]
    top: list[dict[str, Any]] = []
    for row in candidates[:MAX_HOT_KERNELS]:
        top.append(
            {
                "name": clip(row.get("name"), 200),
                "op_name": clip(row.get("op"), 200),
                "category": str(row.get("kernel_category") or ""),
                "gpu_time_us": to_float(row.get("duration_us")),
                "gpu_pct": to_float(row.get("gpu_pct")),
                "count": to_int(row.get("call_count")),
            }
        )
    return {"count": len(candidates), "top": top}


def summarize_warnings(rows: Any) -> list[dict[str, Any]]:
    """Normalize trace-health warnings into queryable rows.

    ``code`` already names the warning, so one flat list serves every route; the
    remaining keys are parked under ``detail`` instead of widening the row.
    """
    out: list[dict[str, Any]] = []
    for row in to_list(rows):
        if not isinstance(row, dict):
            continue
        detail = {key: value for key, value in row.items() if key not in {"code", "severity", "message"}}
        out.append(
            {
                "code": str(row.get("code") or ""),
                "severity": str(row.get("severity") or "warning"),
                "message": clip(row.get("message")),
                "detail": detail,
            }
        )
    return out


#: Action statuses from worst to best, for the event types whose event holds an
#: array of actions. A failure ranks above everything so a later action that
#: recovered cannot hide it, and a success ranks above ``skipped`` because an
#: action refused before it ran does not unmake a sibling's anchor.
STATUS_ORDER: tuple[str, ...] = ("failed", "degraded", "running", "succeeded", "skipped")


def worst_status(statuses: Iterable[Any]) -> str:
    """Reduce the statuses of an event's actions to the one the event reports.

    The worst of them per :data:`STATUS_ORDER`, an unranked status as given
    when that is all there is, or ``"skipped"`` when there are none -- an event
    holding no action recorded nothing to judge.
    """
    present = [str(status) for status in statuses if str(status or "")]
    for status in STATUS_ORDER:
        if status in present:
            return status
    return present[0] if present else "skipped"


def failure_row(
    *,
    stage: str,
    error_class: str = "",
    message: Any = "",
    exc: BaseException | None = None,
) -> dict[str, Any]:
    """Build the canonical failure row used on runs and on the event.

    ``stage`` names the step it died at, not the phase it died in: every caller
    passes a step -- a profiling substep, a baseline round, a phase entry -- and
    the one consumer that surfaces the field reads it as a stage.

    Pass ``exc`` when the caller has the exception in hand; ``error_class`` and
    ``message`` fill in only what ``exc`` does not already provide. Every
    recorder's ``record_fault`` and crash close goes through this one shape.
    """
    if exc is not None:
        error_class = error_class or type(exc).__name__
        if message in ("", None):
            message = exc
    return {
        "stage": str(stage or ""),
        "error_class": str(error_class or ""),
        "message": clip(message, 2000),
    }


def analysis_artifacts(result: dict[str, Any]) -> dict[str, Any]:
    """Project the artifact paths a trace analysis result surfaces, absent ones as ``""``."""
    return {
        key: str(result.get(key) or "")
        for key in ("trace_report_path", "candidates_path", "kernel_roofline_path", "ops_csv_path", "trace_digest_path")
    }


def analysis_detail(result: Any) -> dict[str, Any]:
    """Project one trace analysis result into the roofline event's detail block.

    ``tool`` is ``trace_digest``; docs/reference/session-breakdown.md lists the blocks older events also carry.
    """
    payload = to_mapping(result)
    meta = to_mapping(payload.get("analysis_meta"))
    return {
        "tool": str(meta.get("tool") or ""),
        "duration_sec": meta.get("duration_sec"),
        "hot_kernels": summarize_hot_kernels(payload.get("hot_kernels_top15") or payload.get("hot_kernels")),
        "warnings": summarize_warnings(payload.get("trace_health_warnings")),
        "artifacts": analysis_artifacts(payload),
    }
