# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``trace`` tool: the digest of the trace a profile test left (:mod:`hyperloom.trace_analysis.hl_trace.digest`).

It reads the rank trace that holds GPU kernels and the graph captures beside it, and writes the digest's files: each
phase's op table with the module, host op and shapes of each kernel and a GEMM's roofline against the session card's
vendor peaks, the timeline, how much of the trace it could label, and the op shares of a graded wave
(:mod:`~hyperloom.trace_analysis.hl_trace.phase_mix`), which the pointer carries (:mod:`~.op_shares`). The digest
needs no card and no model session. The result carries the digest's text (``digest``) as well as its files: a specialist
reads the result through ``analysis_result``, and its sandbox may not show the toolbox's files.

The workload the graded wave is weighted by (``CONC``, ``ISL``, ``OSL`` of the profile test's own point, or the lengths
the session's baseline measured) comes from the request alone (``toolbox/analysis.py``): a toolbox serving many branches
has no workload of its own. A digest that warns names the raw trace, for whoever can read it to look at directly.

A server under no torch profiler leaves no rank trace but a table of dispatch times: ``profile/loom-hal.json``, the HAL
statistics a Loom server printed, or ``profile/kernel-dispatches.json``, summed from llama.cpp's rocprofv3 kernel
trace. For it the tool writes ``digest.md`` and ``dispatches.csv`` (:mod:`~.dispatch_digest`): dispatches ranked by
summed device time, with no phases, op shares or rooflines. The result names them as ``digest_md_path`` and
``ops_csv_path`` and has no ``trace_digest_path``.

A trace the digest cannot read does not raise: the result is ``status`` ``failed`` with the ``error_class`` that names
why and the ``error`` that says it, and the job ends failed with that error as its summary.
"""

from __future__ import annotations

import asyncio
import csv
import json
import math
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from hyperloom.common.outside_facts import ENV_CONC, ENV_ISL, ENV_OSL
from hyperloom.measure.profile_traces import PROFILE_DIR
from hyperloom.measure.second_tracer import CHECK_FILE, MODULE_SHARES_FILE, UNATTRIBUTED
from hyperloom.measure.second_tracer import OUTPUT_DIR as TRACER_DIR
from hyperloom.trace_analysis.hl_trace.digest import TraceInputError, analyse, write_digest
from hyperloom.trace_analysis.hl_trace.kernel_shares import KERNEL_SHARES_FILE
from hyperloom.trace_analysis.hl_trace.phase_mix import MEASURED_LENGTH_KEYS, Workload, mix_fields
from hyperloom_common.gpu_card import session_card
from hyperloom_common.shared_storage import copy_shared_file, make_shared_dirs
from hyperloom.toolbox.tools.base import InvalidRequest, ToolOutput, ToolRequest
from hyperloom.toolbox.tools.dispatch_digest import dispatch_digest
from hyperloom.toolbox.tools.op_shares import MODULE_SHARES_KEY, with_op_shares

TRACE_TOOL = "trace"
#: The workload the request carries: the request key and the benchmark environment variable of the profile test's own
#: point it is read from (``toolbox/analysis.py``).
WORKLOAD_HINTS = (("split_conc", ENV_CONC), ("split_isl", ENV_ISL), ("split_osl", ENV_OSL))
#: How far above the trace input its ``profile`` directory may be (a trace file sits a level or two below it).
_PROFILE_DEPTH = 3
_ENCODING = "utf-8"
_TIME_DIGITS = 3
_STATUS_FAILED = "failed"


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


def _workload_hints(payload: Mapping[str, Any]) -> dict[str, str]:
    """The workload hints and the measured lengths the request carries, each hint as :func:`split_hint` spells it.

    Raises:
        TraceInputError: A hint is no value of its variable (``invalid_workload_hint``).
    """
    hints: dict[str, str] = {}
    for key, variable in WORKLOAD_HINTS:
        raw = _text(payload, key)
        if raw:
            hint = split_hint(variable, raw)
            if hint is None:
                raise TraceInputError("invalid_workload_hint", f"{key}={raw!r} is not a {variable} value")
            hints[key] = hint
    return hints | {key: text for key in MEASURED_LENGTH_KEYS if (text := _text(payload, key))}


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
    hints = _workload_hints(payload)
    workload, card, out_dir = Workload.from_hints(hints), session_card(), session_dir / "trace"
    result = dispatch_digest(trace_input, out_dir, workload, card)
    if result is None:
        digest = analyse(trace_input, workload=workload, card=card)
        files = write_digest(digest, out_dir)
        result = {
            "analysed_trace": str(digest.trace),
            "capture_folder": str(digest.capture or ""),
            "digest": files.markdown.read_text(encoding=_ENCODING),
            "digest_md_path": str(files.markdown),
            "ops_csv_path": str(files.ops),
            "trace_digest_path": str(files.summary),
            "coverage": {name: round(value, 4) for name, value in vars(digest.coverage).items()},
            "trace_health_warnings": [{"code": w.code, "message": w.message} for w in digest.warnings],
            **mix_fields(list(digest.wave), digest.mix, files.kernel_shares or out_dir / KERNEL_SHARES_FILE),
            **tracer_fields(trace_input),
        }
    return {
        "status": "ok",
        "tool": TRACE_TOOL,
        "trace_input": str(trace_input),
        "workload_hints": hints,
        **result,
        "duration_sec": round(time.monotonic() - started, _TIME_DIGITS),
    }


async def trace_handler(payload: dict, *, session_dir: Path) -> dict[str, Any]:
    """Digest ``payload['trace_input']`` into ``session_dir`` on a thread, so the reactor stays free; a trace the
    digest cannot read is a ``failed`` result, not an error."""
    try:
        return await asyncio.to_thread(_digest, payload, session_dir)
    except TraceInputError as exc:
        return {"status": _STATUS_FAILED, "tool": TRACE_TOOL, "error_class": exc.error_class, "error": str(exc)}


class TraceTool:
    """:func:`trace_handler` run as one tool in a local scratch directory, the files its result names copied back into
    the job's working directory. Its pointer carries the analysed profile's op shares, when the request names its
    commit, and the raw trace to read when the digest warns."""

    name = TRACE_TOOL

    def validate(self, request: ToolRequest) -> None:
        if not request.params.get("trace_input"):
            raise InvalidRequest(f"{TRACE_TOOL} needs trace_input")

    async def run(self, request: ToolRequest, workdir: Path) -> ToolOutput:
        scratch = Path(tempfile.mkdtemp(prefix="hl-tool-"))
        try:
            result = await trace_handler(dict(request.params), session_dir=scratch)
            return self.output(_copy_back(result, scratch, workdir), request)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def output(self, result: Mapping[str, Any], request: ToolRequest) -> ToolOutput:
        """The handler's ``result`` as the tool's output: its own failure when it failed, with the op shares and the
        raw trace to read when the digest warns."""
        if result.get("status") == _STATUS_FAILED:
            reason = result.get("error") or result.get("error_class") or _STATUS_FAILED
            return ToolOutput(result=result, summary=str(reason), ok=False)
        output = with_op_shares(ToolOutput(result=result, summary="trace digested"), request)
        warnings = [str(warning["message"]) for warning in result.get("trace_health_warnings") or []]
        if not warnings:
            return output
        note = (
            f"the digest warns ({'; '.join(warnings)}): what it lacks, the raw trace {result.get('analysed_trace')} "
            "holds, where your sandbox shows it"
        )
        return replace(output, summary=f"{output.summary} | {note}")


def trace_tool() -> TraceTool:
    """Digest an existing torch trace or HAL profile. Params: ``trace_input`` (a trace directory or file); ``commit_id`` (the
    commit the trace was profiled on) and, when the trace came from a PROFILE test, ``profile_request_id``, which the
    pointer carries with the op shares."""
    return TraceTool()


def _copy_back(result: Mapping[str, Any], scratch: Path, workdir: Path) -> dict[str, Any]:
    """Copy the files ``result`` names from ``scratch`` into ``workdir``, with the modes shared storage takes.

    A file whose name holds a ``:``, which shared storage rejects, is never copied. Paths in the result are rewritten to
    the copies.
    """
    moved: dict[str, str] = {}

    def land(text: Any) -> Any:
        if not isinstance(text, str) or not text.startswith(str(scratch) + "/"):
            return text
        source = Path(text).resolve()
        if not source.is_relative_to(scratch.resolve()):
            return text
        if text not in moved:
            moved[text] = text
            if source.is_file() and ":" not in source.name:
                target = workdir / source.relative_to(scratch.resolve())
                make_shared_dirs(target.parent)  # the job's directory: a later leg, maybe another account, reads it
                copy_shared_file(source, target)
                moved[text] = str(target)
        return moved[text]

    def walk(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(v) for v in value]
        return land(value)

    return walk(result)


__all__ = [
    "TRACE_TOOL",
    "TraceTool",
    "WORKLOAD_HINTS",
    "split_hint",
    "trace_handler",
    "trace_tool",
    "tracer_fields",
]
