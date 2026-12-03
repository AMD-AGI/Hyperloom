# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The per-op shares of a trace digest, for the ``trace`` tool.

The shares come from the table the digest names (``kernel_shares_path``: the kernels of a graded wave, the decode and
prefill steps weighted by the time each takes, :mod:`hyperloom.orchestrator.trace_analysis.hl_trace.phase_mix`), read from the
trace's own GPU events. A digest that wrote no table, or whose request does not name the commit the profile ran on,
reports no shares: they are never guessed, and none come from a table the digest itself found hollow
(``window_degraded_reason``).
"""

from __future__ import annotations

import csv
import logging
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from hyperloom.orchestrator.trace_analysis.hl_trace.phase_mix import (
    EXCLUDED_CLAIMED_KEY,
    EXCLUDED_EVENTS_KEY,
    KERNEL_SHARES_KEY,
    NAME_COLUMN,
    OWN_DEGRADED_KEY,
    PHASE_NOTE_KEY,
    SHARE_COLUMN,
)
from hyperloom_multibranch.contracts.blackboard.records import MAX_OP_SHARES
from hyperloom_multibranch.toolbox.tools.base import ToolOutput, ToolRequest

log = logging.getLogger(__name__)

COMMIT_PARAM = "commit_id"
PROFILE_REQUEST_PARAM = "profile_request_id"
#: A second tracer's table of the profile's GPU time by module and step kind, beside the profile; absent when none
#: traced it (``hyperloom.measure.second_tracer``). The op shares never come from it.
MODULE_SHARES_KEY = "module_shares_path"
DEGRADED_NOTICE = "the trace digest gives no op shares"


def degraded_reason(result: Mapping[str, Any]) -> str:
    """Why the shares of the analysis ``result`` cannot be taken: the report's own finding about its kernel table; empty
    if they can."""
    return str(result.get(OWN_DEGRADED_KEY) or "").strip()


def _table_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, ValueError, csv.Error):
        log.warning("op shares not read: %s is unreadable", path.name, exc_info=True)
        return []


def _share_table(result: Mapping[str, Any]) -> Path | None:
    """The table the shares are read from: the one the report names; ``None`` when it names none."""
    text = str(result.get(KERNEL_SHARES_KEY) or "").strip()
    return Path(text) if text else None


def read_op_shares(result: Mapping[str, Any], limit: int = MAX_OP_SHARES) -> dict[str, float]:
    """``Percentage (%)`` per name of the table the analysis ``result`` points at, the ``limit`` largest only.

    A name the table lists in several rows has the rows' shares summed. Empty when the analysis wrote no table, or a
    degraded one.
    """
    table = _share_table(result)
    if table is None or degraded_reason(result):
        return {}
    shares: dict[str, float] = {}
    for row in _table_rows(table):
        name = str(row.get(NAME_COLUMN) or "").strip()
        try:
            share = float(row.get(SHARE_COLUMN) or "")
        except ValueError:
            continue
        if name and math.isfinite(share):
            shares[name] = shares.get(name, 0.0) + share
    largest = sorted(shares.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return dict(largest)


def with_op_shares(output: ToolOutput, request: ToolRequest) -> ToolOutput:
    """``output`` carrying the shares of its analysis, on the commit the request names; unchanged when unknown."""
    commit = str(request.params.get(COMMIT_PARAM) or "").strip()
    shares = read_op_shares(output.result) if commit and output.ok else {}
    if not shares:
        reason = degraded_reason(output.result) if commit and output.ok else ""
        return replace(output, summary=f"{output.summary} | {DEGRADED_NOTICE} ({reason})") if reason else output
    profile = str(request.params.get(PROFILE_REQUEST_PARAM) or "").strip()
    return replace(output, summary=_with_notes(output), commit_id=commit, profile_request_id=profile, op_shares=shares)


def _with_notes(output: ToolOutput) -> str:
    """The summary, saying which window stands for the wave alone and how many GPU events the shares leave out as
    misreported, when the analysis says so."""
    summary = output.summary
    note = str(output.result.get(PHASE_NOTE_KEY) or "").strip()
    if note:
        summary = f"{summary} | {note}"
    excluded = output.result.get(EXCLUDED_EVENTS_KEY)
    if excluded:
        claimed = output.result.get(EXCLUDED_CLAIMED_KEY)
        summary = f"{summary} | {excluded} GPU events the profiler misreported (claiming {claimed} ms) are left out of the shares"
    return summary
