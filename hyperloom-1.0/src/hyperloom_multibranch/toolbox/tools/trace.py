# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``trace`` tool: the digest of the trace a profile test left (:mod:`hyperloom.orchestrator.trace_analysis.hl_trace.digest`).

It reads the rank trace that holds GPU kernels and the graph captures beside it, and writes the digest's files: each
phase's op table with the module, host op and shapes of each kernel and a GEMM's roofline against the session card's
vendor peaks, the timeline, how much of the trace it could label, and the op shares of a graded wave
(:mod:`~hyperloom.orchestrator.trace_analysis.hl_trace.phase_mix`), which the pointer carries (:mod:`~.op_shares`). The digest
needs no card and no model session. The result carries the digest's text (``digest``) as well as its files: a specialist
reads the result through ``analysis_result``, and its sandbox may not show the toolbox's files.

The workload the graded wave is weighted by (``CONC``, ``ISL``, ``OSL`` of the profile test's own point, or the lengths
the session's baseline measured) comes from the request alone (``toolbox/analysis.py``): a toolbox serving many branches
has no workload of its own. A digest that warns names the raw trace, for whoever can read it to look at directly.
"""

from __future__ import annotations

import asyncio
import csv
import json
import math
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from hyperloom.common.outside_facts import ENV_CONC, ENV_ISL, ENV_OSL
from hyperloom.measure.profile_traces import PROFILE_DIR
from hyperloom.measure.second_tracer import CHECK_FILE, MODULE_SHARES_FILE, UNATTRIBUTED
from hyperloom.measure.second_tracer import OUTPUT_DIR as TRACER_DIR
from hyperloom.orchestrator.trace_analysis.hl_trace.digest import TraceInputError, analyse, write_digest
from hyperloom.orchestrator.trace_analysis.hl_trace.kernel_shares import KERNEL_SHARES_FILE
from hyperloom.orchestrator.trace_analysis.hl_trace.phase_mix import MEASURED_LENGTH_KEYS, Workload, mix_fields
from hyperloom.orchestrator.trace_analysis.tracelens.analysis_route import AnalysisRoute
from hyperloom.orchestrator.trace_analysis.tracelens.report import ReportRequest, report_enabled, start_report
from hyperloom_common.gpu_card import session_card
from hyperloom_multibranch.toolbox.tools.base import ToolOutput, ToolRequest
from hyperloom_multibranch.toolbox.tools.executor_tool import ScratchHandlerTool
from hyperloom_multibranch.toolbox.tools.op_shares import MODULE_SHARES_KEY, with_op_shares

TRACE_TOOL = "trace"
#: The workload the request carries: the request key and the benchmark environment variable of the profile test's own
#: point it is read from (``toolbox/analysis.py``).
WORKLOAD_HINTS = (("split_conc", ENV_CONC), ("split_isl", ENV_ISL), ("split_osl", ENV_OSL))
_CAPTURE_KEYS = ("capture_folder", "graph_capture_path")
#: How far above the trace input its ``profile`` directory may be (a trace file sits a level or two below it).
_PROFILE_DEPTH = 3
_ENCODING = "utf-8"
_TIME_DIGITS = 3


def _text(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    return "" if value in (None, "") else str(value).strip()


def split_hint(variable: str, raw: object) -> str | None:
    """``raw`` as the text the workload ``variable`` takes, or ``None`` when it is not such a value: a whole number of
    concurrent requests, a positive length."""
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0 or (variable == ENV_CONC and not value.is_integer()):
        return None
    return str(int(value)) if value.is_integer() else repr(value)


def _workload(payload: Mapping[str, Any]) -> tuple[dict[str, str], Workload | None]:
    """The workload hints and measured lengths the request carries, and the workload they make (``None`` when one is
    missing)."""
    hints: dict[str, str] = {}
    for key, variable in WORKLOAD_HINTS:
        raw = _text(payload, key)
        if raw:
            hint = split_hint(variable, raw)
            if hint is None:
                raise TraceInputError("invalid_workload_hint", f"{key}={raw!r} is not a {variable} value")
            hints[key] = hint
    measured = {key: text for key in MEASURED_LENGTH_KEYS if (text := _text(payload, key))}
    return {**hints, **measured}, Workload.from_hints({**hints, **measured})


def tracer_fields(trace_input: Path) -> dict[str, Any]:
    """What a second tracer kept of the profile whose traces are at ``trace_input`` (``<output>/profile`` or a file
    below it): its module table, whether its own check passed, and the share of decode GPU time it attributed to a
    module (:mod:`hyperloom.measure.second_tracer`).

    Empty when no tracer traced the profile. ``tracer_status`` is ``ok``, ``check_failed`` or ``unchecked`` (no
    readable check), and the decode share is ``None`` when the table has no decode step.
    """
    profile = next(
        (path for path in (trace_input, *trace_input.parents[:_PROFILE_DEPTH]) if path.name == PROFILE_DIR), None
    )
    kept = profile.parent / TRACER_DIR if profile is not None else None
    if kept is None or not (kept / MODULE_SHARES_FILE).is_file():
        return {}
    try:
        verdict = json.loads((kept / CHECK_FILE).read_text(encoding=_ENCODING)).get("ok")
    except (OSError, ValueError, AttributeError):
        verdict = None
    status = "unchecked" if verdict is None else "ok" if verdict is True else "check_failed"
    try:
        with (kept / MODULE_SHARES_FILE).open(encoding=_ENCODING, newline="") as handle:
            decode = [row for row in csv.DictReader(handle) if row.get("kind") == "decode"]
        total = sum(float(row.get("gpu_ms") or 0.0) for row in decode)
        unattributed = sum(float(row.get("gpu_ms") or 0.0) for row in decode if row.get("module") == UNATTRIBUTED)
    except (OSError, ValueError, csv.Error):
        return {MODULE_SHARES_KEY: "", "tracer_status": "unreadable", "tracer_check_ok": verdict is True}
    return {
        MODULE_SHARES_KEY: str(kept / MODULE_SHARES_FILE),
        "tracer_status": status,
        "tracer_check_ok": verdict is True,
        "tracer_decode_attributed_share": round(1.0 - unattributed / total, 6) if total > 0 else None,
    }


def _digest(payload: Mapping[str, Any], session_dir: Path) -> dict[str, Any]:
    started = time.monotonic()
    trace_input = Path(str(payload["trace_input"])).expanduser().resolve()
    hints, workload = _workload(payload)
    capture = next((Path(text).expanduser().resolve() for key in _CAPTURE_KEYS if (text := _text(payload, key))), None)
    digest = analyse(trace_input, workload=workload, card=session_card(), capture=capture)
    out_dir = session_dir / "trace"
    files = write_digest(digest, out_dir)
    return {
        "status": "ok",
        "tool": TRACE_TOOL,
        "trace_input": str(trace_input),
        "analysed_trace": str(digest.trace),
        "capture_folder": str(digest.capture or ""),
        "digest": files.markdown.read_text(encoding="utf-8"),
        "digest_md_path": str(files.markdown),
        "ops_csv_path": str(files.ops),
        "trace_digest_path": str(files.summary),
        "workload_hints": hints,
        "coverage": {name: round(value, 4) for name, value in vars(digest.coverage).items()},
        "trace_health_warnings": [{"code": w.code, "message": w.message} for w in digest.warnings],
        **mix_fields(list(digest.wave), digest.mix, files.kernel_shares or out_dir / KERNEL_SHARES_FILE),
        **tracer_fields(trace_input),
        "duration_sec": round(time.monotonic() - started, _TIME_DIGITS),
    }


async def trace_handler(payload: dict, *, session_dir: Path) -> dict[str, Any]:
    """Digest ``payload['trace_input']`` on a thread, so the reactor stays free."""
    try:
        return await asyncio.to_thread(_digest, payload, session_dir)
    except TraceInputError as exc:
        return {"status": "failed", "tool": TRACE_TOOL, "error_class": exc.error_class, "error": str(exc)}


class _TraceTool(ScratchHandlerTool):
    """The tool's pointer carries the analysed profile's op shares, when the request names its commit, the raw trace to
    read when the digest warns, and where the optional TraceLens report is."""

    async def run(self, request: ToolRequest, workdir: Path) -> ToolOutput:
        """The digest, then the optional TraceLens report started beside its copy in ``workdir``: the handler's own
        directory is scratch, removed once the handler returns."""
        output = await super().run(request, workdir)
        if not (output.ok and report_enabled()):
            return output
        result = output.result
        capture = str(result.get("capture_folder") or "")
        trace, digest_dir = Path(result["analysed_trace"]), Path(result["digest_md_path"]).parent
        # TraceLens's report alone, as the multi-branch tool ran it before: no model session per profile.
        read = ReportRequest(trace, Path(capture) if capture else None, _workload(request.params)[1])
        report = start_report(read, digest_dir, AnalysisRoute.NON_LLM.value)
        note = f"TraceLens's report of the same trace, reference only, is in {report}"
        return replace(
            output, result={**result, "tracelens_report_dir": str(report)}, summary=f"{output.summary} | {note}"
        )

    def output(self, result: Mapping[str, Any], request: ToolRequest) -> ToolOutput:
        output = with_op_shares(super().output(result, request), request)
        warnings = [str(w.get("message")) for w in result.get("trace_health_warnings") or [] if isinstance(w, dict)]
        if not (output.ok and warnings):
            return output
        note = (
            f"the digest warns ({'; '.join(warnings)}): what it lacks, the raw trace {result.get('analysed_trace')} "
            "holds, where your sandbox shows it"
        )
        return replace(output, summary=f"{output.summary} | {note}")


def trace_tool() -> ScratchHandlerTool:
    """Digest a torch trace that already exists. Params: ``trace_input`` (a trace directory or file); ``commit_id`` (the
    commit the trace was profiled on) and, when the trace came from a PROFILE test, ``profile_request_id``, which the
    pointer carries with the op shares."""
    return _TraceTool(TRACE_TOOL, trace_handler, ok_text="trace digested", required=("trace_input",))


__all__ = [
    "TRACE_TOOL",
    "WORKLOAD_HINTS",
    "split_hint",
    "trace_handler",
    "trace_tool",
    "tracer_fields",
]
