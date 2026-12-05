# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLOSE: stop everything, export the session, and report.

The stop comes first: from then on no fork is admitted, no test runs and no process the scheduler started is left,
and the exports (:mod:`~hyperloom_multibranch.scheduling.exports`) read a blackboard that no longer changes. Stopping
and exporting are each bounded by the hard stop. ``MB-report.json`` and ``MB-report.md`` record the outcome whatever
became of the exports, including what outlived the stop, and how the session's agents were isolated; a CLOSE cut short
by a second stop signal is reported by the session through :meth:`Closer.write_report`.
The report is written as soon as the stop ended, with its exports pending
(:mod:`~hyperloom_multibranch.contracts.close_report`), and again when they ended: a session killed while it exported
leaves the first one, and only one killed before its stop ended leaves none.
:func:`reported_ending` reads ``MB-report.json`` back to say how a session ended, and :func:`session_ending` falls back
on the decision log for a session that left no report. :func:`ended_before_final` says on the report whether FINAL may
still be run over the directory; the concurrency sweep and a hosted restart read it too, for the final choice and the
stop reason.
Whether FINAL may run is not the report's to answer alone: what the session recorded as its processes says whether
it is over.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from hyperloom_common.io import SHARED, atomic_write_json, atomic_write_text
from hyperloom_common.jsonio import read_json_strict, read_jsonl
from hyperloom.contracts.recipe import RecipeError
from hyperloom_multibranch.contracts.blackboard.interfaces import BlackboardError
from hyperloom_multibranch.contracts.close_report import EXPORTS_STATUS, ExportsStatus, exports_pending
from hyperloom_multibranch.blackboard.codec import encode
from hyperloom_multibranch.scheduling.clock import Clock
from hyperloom_multibranch.scheduling.decisions import DecisionKind
from hyperloom_multibranch.scheduling.exports import CloseExports, SessionExports, step_lines
from hyperloom_multibranch.scheduling.final import FinalChoice
from hyperloom_multibranch.scheduling.launch_isolation import LaunchIsolation
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.processes import live_processes
from hyperloom_multibranch.scheduling.stops import SessionStopper, SessionStopReason, StopReport

logger = logging.getLogger(__name__)

#: What an export raises when it cannot finish: a timeout at the hard stop, the disk, a recipe the repository holds,
#: or the blackboard. Anything else is a bug and propagates once the report is written.
EXPORT_FAILURES: tuple[type[BaseException], ...] = (asyncio.TimeoutError, OSError, RecipeError, BlackboardError)
#: The phase decision CLOSE opens with, whose detail carries the stop reason and the error the session ended for.
CLOSE_PHASE = "close"


@dataclass(frozen=True)
class CloseReport:
    """``error`` is what ended the session abnormally, as the caller gave it; ``stop.clean`` says nothing was left.

    ``exports`` is ``None`` when an export failed with one of :data:`EXPORT_FAILURES` or overran the hard stop, and
    in the report written before the exports, which alone sets ``exports_pending``.
    """

    stop_reason: SessionStopReason
    final: FinalChoice | None
    exports: CloseExports | None
    stop: StopReport
    error: str
    exports_pending: bool = False

    @property
    def exports_status(self) -> ExportsStatus:
        if self.exports_pending:
            return ExportsStatus.PENDING
        return ExportsStatus.FAILED if self.exports is None else ExportsStatus.FINISHED


def report_document(
    report: CloseReport, session_id: str, closed_at: float, agent_isolation: LaunchIsolation | None
) -> dict[str, object]:
    """``MB-report.json``: the session's ending, its final choice, the exports, what outlived the stop and how its
    agents were isolated (``None`` when its manifest did not record it)."""

    exports = report.exports
    return {
        "session_id": session_id,
        "closed_at": closed_at,
        "stop_reason": report.stop_reason.value,
        "error": report.error,
        "agent_isolation": None if agent_isolation is None else agent_isolation.to_dict(),
        "final": encode(report.final),
        EXPORTS_STATUS: report.exports_status.value,
        "exports": None
        if exports is None
        else {
            "kb_write_back": encode(exports.kb_write_back),
            "knowledge": exports.knowledge_document(),
            "breakdown": str(exports.breakdown),
            "launch_script": exports.launch_script.to_document(),
            "agentx_checkpoint": None if exports.checkpoint is None else exports.checkpoint.to_document(),
        },
        "stop": {
            "clean": report.stop.clean,
            "leftovers": encode(report.stop.leftovers),
            "queue": encode(report.stop.queue),
            "failures": list(report.stop.failures),
        },
    }


class SessionBusy(ValueError):
    """A process the session recorded still runs here, so nothing else may run over its directory until it ends."""


def session_closed(layout: SessionLayout) -> bool:
    """Whether the CLOSE of the session in ``layout`` ended: it left a report, and not the one it writes before its
    exports. Blocks."""

    return layout.report.is_file() and not exports_pending(read_json_strict(layout.report, require_dict=True))


class EndingSource(str, Enum):
    """The record of a session directory that says how the session ended, in the order they are trusted."""

    REPORT = "report"
    CLOSE_PHASE = "close_phase"
    SESSION_STOP = "session_stop"
    #: Nothing says it: the session was killed before CLOSE began.
    NONE = "none"


@dataclass(frozen=True)
class SessionEnding:
    """How a session ended, as ``source`` records it.

    ``final`` is the ``final`` of its report and ``chosen`` the commit that names, each ``None`` where FINAL did not
    run, chose nothing or no report says; ``exports_pending`` is set by the report CLOSE wrote before its exports.
    """

    stop_reason: SessionStopReason
    error: str
    source: EndingSource
    final: Mapping[str, object] | None = None
    chosen: str | None = None
    exports_pending: bool = False


def reported_ending(layout: SessionLayout) -> SessionEnding | None:
    """How ``MB-report.json`` says the session in ``layout`` ended, ``None`` when the session left none; raises
    ValueError when the report does not say. Blocks."""

    report_file = layout.report
    if not report_file.is_file():
        return None
    try:
        document = read_json_strict(report_file, require_dict=True)
        final, ended = document["final"], SessionStopReason(document["stop_reason"])
        chosen = None if final is None else final["chosen"]
        commit = None if chosen is None else chosen["commit"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{report_file} does not say how the session ended: {exc}") from exc
    error = document.get("error") or ""
    return SessionEnding(ended, error, EndingSource.REPORT, final, commit, exports_pending(document))


def session_ending(layout: SessionLayout) -> SessionEnding:
    """How the session in ``layout`` ended, from the first record that says: its report, then its decision log
    (:func:`logged_ending`). A decision carries no final choice. Raises ValueError when the record found does not
    say. Blocks."""

    return reported_ending(layout) or logged_ending(layout)


def logged_ending(layout: SessionLayout) -> SessionEnding:
    """How the decision log says the session in ``layout`` ended, whatever its report says: the decision its last
    CLOSE opened with, its last session stop, and :data:`SessionStopReason.KILLED` when it holds neither. Raises
    ValueError when the decision found does not say. Blocks."""

    decisions = read_jsonl(layout.decisions)
    try:
        for row in reversed(decisions):
            if row["kind"] == DecisionKind.PHASE.value and row["reason"] == CLOSE_PHASE:
                detail = row["detail"]
                reason = SessionStopReason(detail["stop_reason"])
                return SessionEnding(reason, detail.get("error") or "", EndingSource.CLOSE_PHASE)
        for row in reversed(decisions):
            if row["kind"] == DecisionKind.SESSION_STOP.value:
                return SessionEnding(SessionStopReason(row["reason"]), "", EndingSource.SESSION_STOP)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{layout.decisions} does not say how the session ended: {exc}") from exc
    return SessionEnding(SessionStopReason.KILLED, "", EndingSource.NONE)


def ended_before_final(layout: SessionLayout) -> SessionStopReason:
    """How the session in ``layout`` ended, for FINAL and CLOSE to carry forward; raises ValueError naming what keeps
    FINAL from running over it, :class:`SessionBusy` when that is a process of it that still runs.

    Nothing the session recorded may still run, whatever its report says: a process of it that is alive would race
    the FINAL run, and a report says how CLOSE went, not that the kill it ordered reached everything.
    A session with no report was killed before its stop ended, and ended for :data:`SessionStopReason.KILLED`. One
    whose report was written before its exports was killed while it exported: it ended for the reason that report
    records, and a choice its FINAL made keeps nothing from running FINAL again, as the exports that would have
    published that choice were never made.
    A FINAL that ran and chose nothing keeps nothing from running it again: the session still has no winner, which is
    what running FINAL over it a second time is for.
    """

    alive = live_processes(layout.pids)
    if alive:
        raise SessionBusy(
            f"the session in {layout.root} is still running as {[record.pid for record in alive]}; "
            "stop it before finishing it"
        )
    ending = reported_ending(layout)
    if ending is None:
        return SessionStopReason.KILLED
    if ending.chosen is not None and not ending.exports_pending:
        raise ValueError(f"the session {layout.report} reports already chose {ending.chosen} in FINAL")
    if ending.stop_reason is SessionStopReason.PRELUDE_FAILED:
        raise ValueError(f"PRELUDE failed in the session {layout.report} reports, so there is no root to validate")
    return ending.stop_reason


def _final_lines(final: FinalChoice | None) -> list[str]:
    if final is None:
        return ["No final selection ran."]
    chosen = final.chosen
    head = f"Chosen: {chosen.label} `{chosen.commit}` on {chosen.branch}" if chosen else "Chosen: none"
    header = (
        f"| candidate | commit | eligible | {final.metric} at conc {final.primary_conc} | gain over baseline % "
        "| reproduced | vs its record % | refused by | waived for the root | regression cases | degraded concs | error |"
    )
    lines = [head, f"Reason: {final.reason}", "", header, "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for check in final.checks:
        candidate = check.candidate
        degraded = ", ".join(str(conc) for conc in check.degraded_concs)
        value = check.curve.get(final.primary_conc)
        lines.append(
            f"| {candidate.label} | `{candidate.commit}` | {check.eligible} | {_value(value)} | {_pct(check.gain_pct)} "
            f"| {check.reproduced} | {_pct(check.reproduction_pct)} | {', '.join(check.refused_by)} "
            f"| {', '.join(check.waived)} | {check.regression_cases} | {degraded} | {check.error} |"
        )
    return lines


def _pct(value: float | None) -> str:
    return "" if value is None else f"{value:+.1f}"


def _value(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def report_markdown(report: CloseReport, session_id: str, agent_isolation: LaunchIsolation | None) -> str:
    """``MB-report.md``: the same outcome for people."""

    lines = [
        f"# Multi-branch session {session_id}",
        "",
        f"Stop reason: {report.stop_reason.value}",
        f"Error: {report.error or 'none'}",
        _isolation_line(agent_isolation),
        "",
        "## Final selection",
        "",
        *_final_lines(report.final),
        "",
        "## Close",
        "",
        *_export_lines(report),
        *_stop_lines(report.stop),
        *_checkpoint_lines(report.exports),
    ]
    return "\n".join(lines) + "\n"


def _isolation_line(agent_isolation: LaunchIsolation | None) -> str:
    if agent_isolation is None:
        return "Agent isolation: not recorded"
    line = agent_isolation.line()
    return line[:1].upper() + line[1:]


def _export_lines(report: CloseReport) -> list[str]:
    exports = report.exports
    if exports is None:
        return ["Exports: pending" if report.exports_pending else "Exports: not finished"]
    kb = exports.kb_write_back
    return [
        f"Recipe KB write-back: {kb.status} {kb.reason}".rstrip(),
        *step_lines(exports.knowledge_steps()),
        f"Breakdown: {exports.breakdown}",
        exports.launch_script.line(),
    ]


def _checkpoint_lines(exports: CloseExports | None) -> list[str]:
    if exports is None or exports.checkpoint is None:
        return []
    return ["", "## AgentX checkpoint", "", *exports.checkpoint.lines()]


def _stop_lines(stop: StopReport) -> list[str]:
    queue = stop.queue
    return [
        f"Stopped clean: {stop.clean}; processes left: {[record.pid for record in stop.leftovers]}",
        "Queue after the stop: unknown"
        if queue is None
        else f"Queue after the stop: queued {dict(queue.queued_by_branch)}, running {dict(queue.running_by_branch)}",
        *(f"Stop failure: {failure}" for failure in stop.failures),
    ]


class Closer:
    """Runs CLOSE once."""

    def __init__(
        self,
        layout: SessionLayout,
        stopper: SessionStopper,
        exports: SessionExports,
        clock: Clock,
        agent_isolation: LaunchIsolation | None,
    ) -> None:
        self._layout = layout
        self._stopper = stopper
        self._exports = exports
        self._clock = clock
        self._agent_isolation = agent_isolation

    async def close(
        self, stop_reason: SessionStopReason, final: FinalChoice | None, error: str, hard_stop_at: float
    ) -> CloseReport:
        """Stop everything, then export by ``hard_stop_at``; the report is written once the stop ended, for a
        session killed while it exports, and again whatever became of the exports."""

        stop = await self._stopper.stop_everything(stop_reason, hard_stop_at)
        self.write_report(CloseReport(stop_reason, final, None, stop, error, exports_pending=True))
        exports = None
        try:
            exports = await self._clock.wait_for(self._exports.export(final), hard_stop_at - self._clock.now())
        except EXPORT_FAILURES:
            logger.exception("the CLOSE exports did not finish")
        finally:
            report = CloseReport(stop_reason, final, exports, stop, error)
            self.write_report(report)
        return report

    def write_report(self, report: CloseReport) -> None:
        """Write ``MB-report.json`` and ``MB-report.md``; the session writes a CLOSE it cut short through here."""

        session_id, isolation = self._layout.session_id, self._agent_isolation
        document = report_document(report, session_id, self._clock.now(), isolation)
        write_report_files(self._layout, document, report_markdown(report, session_id, isolation))


def write_report_files(layout: SessionLayout, document: Mapping[str, object], markdown: str) -> None:
    """Write ``document`` as the ``MB-report.json`` of the session in ``layout`` and ``markdown`` as its
    ``MB-report.md``, each replaced whole and readable by the group."""

    atomic_write_json(layout.report, dict(document), options=SHARED)
    atomic_write_text(layout.report_markdown, markdown, options=SHARED)


__all__ = [
    "CLOSE_PHASE",
    "EXPORT_FAILURES",
    "CloseReport",
    "Closer",
    "EndingSource",
    "SessionBusy",
    "SessionEnding",
    "ended_before_final",
    "logged_ending",
    "report_document",
    "report_markdown",
    "reported_ending",
    "session_closed",
    "session_ending",
    "write_report_files",
]
