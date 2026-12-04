# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom-multibranch rebuild-reports``: a session's breakdown and report rebuilt from what its directory holds, with no GPU.

A session killed before CLOSE ended leaves no ``session_breakdown.json``, and one killed before its stop ended no
``MB-report.json`` either. :func:`rebuild` reads the blackboard as an observer, the manifest, the decision log and the
report, and builds both documents with the builders CLOSE uses (:func:`~.scheduling.exports.session_breakdown`,
:func:`~.scheduling.close.report_document`). It starts no toolbox, asks no LLM, writes to no knowledge base and runs
no FINAL, so what it writes says so:

* the breakdown records the Recipe KB write-back and every knowledge step as skipped for :data:`NOT_MADE`, and names
  no framework image or node, which only the process that ran the session knew;
* the report keeps ``exports_status: pending``, so the session still counts as one whose CLOSE did not end and
  ``final-only`` or a resume takes it as before, and carries a ``rebuilt`` object (:data:`REBUILT`).

A session that left no report is reported as killed, as ``final-only`` takes it, whatever its decision log says of a
stop that began: that reason is kept under ``rebuilt``, and so is a choice FINAL made whose checks no report holds,
which is not a final choice a sweep could read. That report is the rebuild's and not the session's: a later rebuild
reads the ending from the decision log again. The report of a session whose CLOSE ended is left as it is.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hyperloom_common.io import atomic_write_json
from hyperloom_common.jsonio import read_json_strict, read_jsonl
from hyperloom_common.timeutil import epoch_iso
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.orchestrator.conc_sweep.report import carry_in_breakdown, read_summary
from hyperloom.orchestrator.knowledge.remote_recipe.models import RemoteWriteResult
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.codec import decode, encode
from hyperloom_multibranch.blackboard.knowledge.breakdown import FILENAME, CloseOutcome
from hyperloom_multibranch.blackboard.knowledge.recipe_writeback import SKIPPED, FinalRecipe
from hyperloom_multibranch.blackboard.rsi.session import CloseStep
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import BlackboardSnapshot
from hyperloom_multibranch.contracts.build import code_version
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.scheduling.close import (
    CloseReport,
    EndingSource,
    SessionEnding,
    logged_ending,
    report_document,
    report_markdown,
    session_ending,
    write_report_files,
)
from hyperloom_multibranch.scheduling.decisions import DecisionKind
from hyperloom_multibranch.scheduling.exports import knowledge_document, session_breakdown, skipped_knowledge
from hyperloom_multibranch.scheduling.final import FinalChoice
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.manifest import SessionManifest, read_manifest
from hyperloom_multibranch.scheduling.processes import live_processes
from hyperloom_multibranch.scheduling.stops import SessionStopReason, StopReport

#: The writer name a rebuild reads a session's blackboard as; it writes nothing.
REBUILD_READER = "offline-rebuild"
#: Why a rebuilt breakdown records the Recipe KB write-back and every knowledge step as skipped.
NOT_MADE = "rebuilt offline from the session directory: the outcome of CLOSE's exports was not recorded"
#: The key of ``MB-report.json`` only a rebuilt report carries: when and by which build it was rebuilt, the build that
#: wrote the session, the breakdown, the record its ending was read from (:data:`ENDING_SOURCE`), and what the
#: decision log says that the report does not.
REBUILT = "rebuilt"
#: The key of the :data:`REBUILT` object that names the :class:`EndingSource` the report was rebuilt from.
ENDING_SOURCE = "ending_source"


@dataclass(frozen=True)
class RebuiltReports:
    """What :func:`rebuild` built of the session in ``layout``, which ended as ``ending`` says: its ``breakdown``, and
    ``report`` and ``markdown``, the ``MB-report.json`` and ``MB-report.md`` of a session whose CLOSE did not end,
    ``None`` and empty for one whose CLOSE ended and wrote its own."""

    layout: SessionLayout
    ending: SessionEnding
    breakdown: dict[str, object]
    report: dict[str, object] | None
    markdown: str

    def write_into_session(self) -> Path:
        """Write the breakdown, and the report where one was rebuilt, into the session's ``MB-reports/`` and return
        the breakdown's path; raises ValueError when a process the session recorded still runs here, or when its CLOSE
        ended and wrote a breakdown, which holds the outcome of exports a rebuild does not make. Blocks."""

        layout = self.layout
        alive = live_processes(layout.pids)
        if alive:
            raise ValueError(
                f"the session in {layout.root} is still running as {[record.pid for record in alive]}; "
                "stop it first, or write the breakdown elsewhere with --output"
            )
        path = layout.reports / FILENAME
        if self.report is None and path.is_file():
            raise ValueError(
                f"the session in {layout.root} closed and wrote {path}, which records exports a rebuild does not make;"
                " write the rebuilt breakdown elsewhere with --output"
            )
        self.write_breakdown(path)
        if self.report is not None:
            write_report_files(layout, self.report, self.markdown)
        return path

    def write_breakdown(self, path: Path) -> None:
        """Write the breakdown at ``path`` alone, with the summary of the session's concurrency sweep when it ran
        one, as the sweep carries it."""

        atomic_write_json(path, self.breakdown)
        summary = read_summary(self.layout.reports)
        if summary is not None:
            carry_in_breakdown(summary, path)

    def summary(self) -> str:
        """One line for the operator: the session, how it ended and what its breakdown holds."""

        tests = self.breakdown["tests"]
        return (
            f"session_id={self.layout.session_id}  stop_reason={self.ending.stop_reason.value}"
            f"  stop_reason_source={self.ending.source.value}  chosen={self.ending.chosen or '(none)'}"
            f"  tests={len(tests) if isinstance(tests, list) else 0}"
            f"  report={'rebuilt' if self.report is not None else 'left as CLOSE wrote it'}"
        )


def rebuild(root: Path, now: float) -> RebuiltReports:
    """The breakdown and the report of the session in ``root``, rebuilt at ``now`` from what the directory holds;
    raises ValueError when ``root`` holds no multi-branch session that ran, or when its report or decision log does
    not say how it ended. Writes nothing, the blackboard included. Blocks, and runs an event loop of its own."""

    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")
    layout = SessionLayout(root)
    try:
        manifest = read_manifest(layout.manifest)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{root} is no multi-branch session that ran: {exc}") from exc
    ending = _ending(layout)
    snapshot = asyncio.run(_snapshot(layout))
    chosen = None if ending.chosen is None else asyncio.run(_recipe(layout, ending.chosen, manifest.metric))
    skipped = CloseStep(SKIPPED, NOT_MADE)
    made = CloseOutcome(
        final=chosen,
        selection=ending.final,
        kb_write_back=RemoteWriteResult(SKIPPED, NOT_MADE),
        knowledge=knowledge_document(skipped_knowledge(NOT_MADE), skipped, skipped),
    )
    breakdown = session_breakdown(layout, snapshot, made, environ={})
    if ending.source is EndingSource.REPORT and not ending.exports_pending:
        return RebuiltReports(layout, ending, breakdown, None, "")
    report, closed_at = _unclosed_report(layout, ending, manifest)
    rebuilt = _rebuilt(layout, ending, manifest, now)
    document = {**report_document(report, layout.session_id, closed_at, manifest.agent_isolation), REBUILT: rebuilt}
    markdown = report_markdown(report, layout.session_id, manifest.agent_isolation) + _rebuilt_markdown(rebuilt, now)
    return RebuiltReports(layout, ending, breakdown, document, markdown)


def _ending(layout: SessionLayout) -> SessionEnding:
    """How the session in ``layout`` ended. A report an earlier rebuild wrote for a session that left none is not a
    record of the session's, so the decision log says it again."""

    ending = session_ending(layout)
    if ending.source is EndingSource.REPORT:
        rebuilt = read_json_strict(layout.report, require_dict=True).get(REBUILT)
        if isinstance(rebuilt, Mapping) and rebuilt.get(ENDING_SOURCE) != EndingSource.REPORT.value:
            return logged_ending(layout)
    return ending


async def _snapshot(layout: SessionLayout) -> BlackboardSnapshot:
    return await LocalBlackboard(layout.blackboard, Writer(Role.OBSERVER, REBUILD_READER)).snapshot()


async def _recipe(layout: SessionLayout, commit: str, metric: str) -> FinalRecipe:
    """The recipe of ``commit``, which FINAL chose, as the breakdown names it; its files are not read."""

    try:
        recipe = await GitExperimentRepo(layout.repo, LocalBlobStore(layout.blobs)).read_recipe(commit)
    except KeyError as exc:
        raise ValueError(f"{layout.repo} holds no commit {commit}, which {layout.report} says FINAL chose") from exc
    return FinalRecipe(commit, recipe, layout.final, metric)


def _unclosed_report(
    layout: SessionLayout, ending: SessionEnding, manifest: SessionManifest
) -> tuple[CloseReport, float]:
    """The report of a session whose CLOSE did not end, and when it was closed: the one CLOSE wrote before its exports
    as it stands, or, for a session that left none, that of a session killed at its last decision."""

    if ending.source is not EndingSource.REPORT:
        decisions = read_jsonl(layout.decisions)
        last = float(decisions[-1]["at"]) if decisions else manifest.started_at
        return CloseReport(SessionStopReason.KILLED, None, None, StopReport((), None), "", exports_pending=True), last
    document = read_json_strict(layout.report, require_dict=True)
    try:
        final = None if document["final"] is None else decode(FinalChoice, document["final"])
        stop = decode(StopReport, document["stop"])
        report = CloseReport(ending.stop_reason, final, None, stop, ending.error, exports_pending=True)
        return report, float(document["closed_at"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{layout.report} cannot be read back as the report CLOSE wrote: {exc}") from exc


def _rebuilt(layout: SessionLayout, ending: SessionEnding, manifest: SessionManifest, now: float) -> dict[str, object]:
    """The :data:`REBUILT` object: ``recorded`` is the stop the decision log holds for a session that left no
    report, and ``unreported_final_choice`` the candidate its FINAL chose, whose checks nothing recorded."""

    reported = ending.source is EndingSource.REPORT
    recorded = None
    if ending.source in (EndingSource.CLOSE_PHASE, EndingSource.SESSION_STOP):
        recorded = {"stop_reason": ending.stop_reason.value, "error": ending.error}
    return {
        "at": now,
        "by": encode(code_version()),
        "session_written_by": encode(manifest.code_version),
        "breakdown": str(layout.reports / FILENAME),
        ENDING_SOURCE: ending.source.value,
        "recorded": recorded,
        "unreported_final_choice": None if reported else _logged_choice(read_jsonl(layout.decisions)),
    }


def _logged_choice(decisions: list[dict[str, object]]) -> object:
    """The candidate the last FINAL decision of ``decisions`` chose, ``None`` when FINAL did not run or chose none."""

    for row in reversed(decisions):
        detail = row.get("detail")
        if row.get("kind") == DecisionKind.FINAL.value and isinstance(detail, Mapping):
            return detail.get("chosen")
    return None


def _rebuilt_markdown(rebuilt: Mapping[str, object], now: float) -> str:
    lines = [
        "",
        "## Rebuilt offline",
        "",
        f"Rebuilt from the session directory at {epoch_iso(now)}; the rebuild ran no FINAL and made none of CLOSE's exports.",
        f"Rebuilt by: {json.dumps(rebuilt['by'], sort_keys=True)}",
        f"Session written by: {json.dumps(rebuilt['session_written_by'], sort_keys=True)}",
        f"Breakdown: {rebuilt['breakdown']}",
    ]
    if rebuilt["recorded"] is not None:
        recorded = json.dumps(rebuilt["recorded"], sort_keys=True)
        lines.append(f"Stop the decision log records ({rebuilt[ENDING_SOURCE]}): {recorded}")
    if rebuilt["unreported_final_choice"] is not None:
        choice = json.dumps(rebuilt["unreported_final_choice"], sort_keys=True)
        lines.append(f"FINAL chose, with no report of its checks: {choice}")
    return "\n".join(lines) + "\n"


__all__ = ["ENDING_SOURCE", "NOT_MADE", "REBUILD_READER", "REBUILT", "RebuiltReports", "rebuild"]
