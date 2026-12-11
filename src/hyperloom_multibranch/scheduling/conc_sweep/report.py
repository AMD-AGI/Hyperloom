# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The conc-sweep report: the JSON summary and raw CSV it is written as, carried in the session breakdown, an earlier
run's summary kept or set aside, and the curve drawn from it."""

from __future__ import annotations

import csv
import json
import logging
import os
import socket
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hyperloom_common import io as _common_io
from hyperloom_multibranch.blackboard.knowledge.breakdown import FILENAME as BREAKDOWN_FILENAME, carry_conc_sweep

from .plot import ConcCurveOptions, render_conc_sweep_curve
from .points import SCHEMA_VERSION, point_launches

if TYPE_CHECKING:
    from inference_suite.contracts import BaseLaunch

log = logging.getLogger(__name__)

SUMMARY_FILE = "conc_sweep_summary.json"
RAW_FILE = "conc_sweep_raw.csv"
CURVE_FILE = "conc_sweep_curve.png"
_ENCODING = "utf-8"
#: The statuses of a sweep that ran its course, whatever it measured.
SETTLED = frozenset({"succeeded", "partial", "skipped"})


def run_facts(base: BaseLaunch | None) -> dict[str, Any]:
    """The report header's provenance: the cards, image and recipe of the session's frozen ``base`` (``None`` where it
    froze none or its base fails its checks), where its points' launches come from, and the host and process writing
    the report, with when -- a report still ``in_progress`` whose process is gone was cut short."""
    source = None if base is None else base.source
    recipe = None
    if source is not None:
        recipe = {
            "kind": source.kind.value,
            "repo": source.repo,
            "commit": source.commit,
            "entry": source.entry,
            "locator": source.locator,
        }
    return {
        **({} if base is None else {"gpu_count": base.cards}),
        "base_image": None if base is None else base.image.run or base.image.recipe,
        "point_launches": point_launches(base),
        "recipe": recipe,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _write_csv(csv_path: Path, points: list[dict[str, Any]]) -> None:
    """One row per (arm, conc) — flat columns for spreadsheet pivots."""
    columns = [
        "arm",
        "conc",
        "status",
        "output_throughput",
        "request_throughput",
        "total_token_throughput",
        "input_throughput",
        "e2e_norm_intvty_p90",
        "tpot_p90_ms",
        "ttft_mean_ms",
        "e2el_mean_ms",
        "duration_seconds",
        "completed_requests",
        "error_class",
        "error",
        "e2e_norm_intvty_p50",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding=_ENCODING) as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        for p in points:
            writer.writerow({k: p.get(k) for k in columns})


def take_earlier_summary(reports: Path) -> dict[str, Any] | None:
    """The summary an earlier run of the sweep left in ``reports`` when this schema wrote it; one of another schema is
    set aside (:func:`_set_aside`), since the run about to start writes over it."""
    earlier = read_summary(reports)
    if earlier is None or earlier.get("schema_version") == SCHEMA_VERSION:
        return earlier
    _set_aside(reports, earlier)
    return None


def keep_measured_summary(reports: Path) -> None:
    """Set aside the summary an earlier run left in ``reports`` when it holds measured points, before a skip's report
    is written where it was: a sweep that measures nothing never takes the place of one that measured."""
    earlier = read_summary(reports)
    if earlier is not None and any(earlier.get(arm, {}).get("points") for arm in ("baseline", "optimized")):
        _set_aside(reports, earlier)


def _set_aside(reports: Path, earlier: Mapping[str, Any]) -> None:
    (reports / SUMMARY_FILE).rename(reports / f"conc_sweep_summary.{earlier.get('schema_version')}.json")


def read_summary(reports: Path) -> dict[str, Any] | None:
    """The summary an earlier run of the sweep left in ``reports``, or ``None``."""
    path = reports / SUMMARY_FILE
    return json.loads(path.read_text(encoding=_ENCODING)) if path.is_file() else None


def write_report(payload: dict[str, Any], reports: Path) -> None:
    """Atomically write the summary JSON and the raw CSV into ``reports``, and carry the summary in the session
    breakdown there: CLOSE wrote it before the sweep began, and it is the document a session's results are ingested
    from."""
    reports.mkdir(parents=True, exist_ok=True)
    _common_io.atomic_write_text(reports / SUMMARY_FILE, json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    _write_csv(reports / RAW_FILE, [*payload["baseline"]["points"], *payload["optimized"]["points"]])
    _carry_in_breakdown(payload, reports)


def _carry_in_breakdown(payload: dict[str, Any], reports: Path) -> None:
    """Copy the report into the breakdown in ``reports``, best effort: a breakdown that is missing or cannot be read or
    replaced costs the copy, not the sweep."""
    breakdown = reports / BREAKDOWN_FILENAME
    if not breakdown.is_file():
        log.warning("conc_sweep: no breakdown at %s; the report stays in %s only", breakdown, SUMMARY_FILE)
        return
    try:
        carry_conc_sweep(reports, payload)
    except (OSError, ValueError):
        log.warning(
            "conc_sweep: could not carry the report in %s; it stays in %s only", breakdown, SUMMARY_FILE, exc_info=True
        )


def write_curve(payload: dict[str, Any], reports: Path, options: ConcCurveOptions) -> Path | None:
    """Draw the sweep's curve into ``reports``; ``None`` when there is nothing to draw or no matplotlib."""
    return render_conc_sweep_curve(payload, reports / CURVE_FILE, options)
