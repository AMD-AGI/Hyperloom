# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLOSE: stop everything, export the session, and report.

The stop comes first: from then on no fork is admitted, no test runs and no process the scheduler started is left,
and the exports (:mod:`~hyperloom.scheduling.exports`) read a blackboard that no longer changes. Stopping
and exporting are each bounded by the hard stop. ``MB-report.json`` and ``MB-report.md`` record the outcome whatever
became of the exports, including what outlived the stop, and how the session's agents were isolated; a CLOSE cut short
by a second stop signal is reported by the session through :meth:`Closer.write_report`.
``MB-report.json`` is read back by one caller, :func:`ended_before_final`, which says how a session ended and
whether FINAL may still be run over its directory; it lives here so the format has one reader beside its writer.
Whether FINAL may run is not the report's to answer alone: what the session recorded as its processes says whether
it is over, and a session that was killed never reached CLOSE and left no report at all.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from hyperloom_common.io import SHARED, atomic_write_json, atomic_write_text
from hyperloom_common.jsonio import read_json_strict
from hyperloom.contracts.recipe import RecipeError
from hyperloom.contracts.blackboard.interfaces import BlackboardError
from hyperloom.blackboard.codec import encode
from hyperloom.session.clock import Clock
from hyperloom.scheduling import session_flow
from hyperloom.scheduling.exports import CloseExports, SessionExports, step_lines
from hyperloom.scheduling.final import CandidateCheck, FinalChoice
from hyperloom.scheduling.final_root import RootBeside
from hyperloom.session.launch_isolation import LaunchIsolation
from hyperloom.session.layout import SessionLayout
from hyperloom.session.processes import live_processes
from hyperloom.scheduling.stops import SessionStatus, SessionStopper, SessionStopReason, StopReport, session_status

logger = logging.getLogger(__name__)

#: What an export raises when it cannot finish: a timeout at the hard stop, the disk, a recipe the repository holds,
#: or the blackboard. Anything else is a bug and propagates once the report is written.
EXPORT_FAILURES: tuple[type[BaseException], ...] = (asyncio.TimeoutError, OSError, RecipeError, BlackboardError)


@dataclass(frozen=True)
class CloseReport:
    """``error`` is what ended the session abnormally, as the caller gave it; ``stop.clean`` says nothing was left.

    ``exports`` is ``None`` when an export failed with one of :data:`EXPORT_FAILURES` or overran the hard stop.
    """

    stop_reason: SessionStopReason
    final: FinalChoice | None
    exports: CloseExports | None
    stop: StopReport
    error: str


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
        "agent_isolation": None if agent_isolation is None else agent_isolation.to_document(),
        "final": encode(report.final),
        "exports": None
        if exports is None
        else {
            "kb_write_back": encode(exports.kb_write_back),
            "knowledge": exports.knowledge_document(),
            "breakdown": str(exports.breakdown),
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
    """A process the session recorded still runs here, or another run over its directory holds its lock file, so
    nothing else may run over it until that ends."""


def ended_before_final(layout: SessionLayout) -> SessionStopReason:
    """How the session in ``layout`` ended, for FINAL and CLOSE to carry forward; raises ValueError naming what keeps
    FINAL from running over it, :class:`SessionBusy` when that is a process of it that still runs.

    Nothing the session recorded may still run, whatever its report says: a process of it that is alive would race
    the FINAL run, and a report says how CLOSE went, not that the kill it ordered reached everything.
    A session with no report never closed at all: it was killed before CLOSE could write one, and ended for
    :data:`SessionStopReason.KILLED`.
    A FINAL that ran and chose nothing keeps nothing from running it again: the session still has no winner, which is
    what running FINAL over it a second time is for.
    """

    alive = live_processes(layout.pids)
    if alive:
        raise SessionBusy(
            f"the session in {layout.root} is still running as {[record.pid for record in alive]}; "
            "stop it before finishing it"
        )
    report_file = layout.report
    if not report_file.is_file():
        return SessionStopReason.KILLED
    try:
        document = read_json_strict(report_file, require_dict=True)
        final, ended = document["final"], SessionStopReason(document["stop_reason"])
        chosen = None if final is None else final["chosen"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{report_file} does not say how the session ended: {exc}") from exc
    if chosen is not None:
        raise ValueError(f"the session {report_file} reports already chose {chosen['commit']} in FINAL")
    if ended is SessionStopReason.PRELUDE_FAILED:
        raise ValueError(f"PRELUDE failed in the session {report_file} reports, so there is no root to validate")
    return ended


def reported_end(layout: SessionLayout) -> SessionStopReason:
    """The stop reason the report of the closed session in ``layout`` gives, whatever FINAL did in it; raises
    ValueError where no report says it. Blocks."""

    try:
        return SessionStopReason(read_json_strict(layout.report, require_dict=True)["stop_reason"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{layout.report} gives no stop reason of the session: {exc}") from exc


def reported_status(layout: SessionLayout) -> SessionStatus:
    """How the closed session in ``layout`` ended, by its report: reckoned from the stop reason, FINAL's choice, the
    error and the stop CLOSE wrote there as the session's own run reckoned it for its exit code
    (:func:`~hyperloom.scheduling.stops.session_status`). For a run that has only the directory, as a run of the conc
    sweep alone has. Raises ValueError where the report does not say it. Blocks."""

    try:
        document = read_json_strict(layout.report, require_dict=True)
        final, ended = document["final"], SessionStopReason(document["stop_reason"])
        chose = final is not None and final["chosen"] is not None
        return session_status(ended, chose, str(document["error"] or ""), bool(document["stop"]["clean"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{layout.report} does not say how the session ended: {exc}") from exc


def _final_lines(final: FinalChoice | None) -> list[str]:
    if final is None:
        return ["No final selection ran."]
    chosen = final.chosen
    head = f"Chosen: {chosen.label} `{chosen.commit}` on {chosen.branch}" if chosen else "Chosen: none"
    header = (
        f"| candidate | commit | eligible | {final.metric} at conc {final.primary_conc} | gain % "
        "| reproduced | vs its record % | refused by | waived (the root, or a record of another node) | regression cases | degraded concs | error |"
    )
    lines = [head, f"Reason: {final.reason}", *_root_lines(final.root), "", header, "|---" * 12 + "|"]
    for check in final.checks:
        candidate = check.candidate
        degraded = ", ".join(str(conc) for conc in check.degraded_concs)
        value = check.curve.get(final.primary_conc)
        lines.append(
            f"| {candidate.label} | `{candidate.commit}` | {check.eligible} | {_value(value)} | {_pct(check.gain_pct)} "
            f"| {check.reproduced} | {_pct(check.reproduction_pct)} | {', '.join(check.refused_by)} "
            f"| {', '.join(check.waived)} | {check.regression_cases} | {degraded} | {check.error} |"
        )
    if final.root_accuracy is None:
        return lines
    accuracy = [_accuracy_line(check) for check in final.checks if not check.error]
    return [*lines, "", f"- root: GSM8K accuracy {final.root_accuracy:.3f} in PRELUDE", *accuracy]


def _accuracy_line(check: CandidateCheck) -> str:
    """What an AgentX candidate's accuracy test found and, apart from it, its request error rate gate."""

    accuracy = check.accuracy_reason or f"GSM8K accuracy {check.accuracy_score:.3f} passed"
    errors = "passed" if check.error_rate_passed else "failed"
    return f"- {check.candidate.label}: {accuracy}; request error rate gate {errors}"


def _root_lines(root: RootBeside | None) -> list[str]:
    """What the gains are over: the higher of the root as FINAL measured it and the session's baseline."""

    if root is None:
        return []
    if root.value is None or root.reference is None:
        return [
            f"Warning: the root was not measured beside the candidates ({root.error or 'no reason given'}), so no "
            f"gain is reported; the session's baseline is {root.baseline:.2f}."
        ]
    return [
        f"Gains are over {root.reference:.2f}, the higher of the root measured beside the candidates "
        f"({root.value:.2f}) and the session's baseline ({root.baseline:.2f})."
    ]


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
        *_export_lines(report.exports),
        *_stop_lines(report.stop),
        *_checkpoint_lines(report.exports),
    ]
    return "\n".join(lines) + "\n"


def _isolation_line(agent_isolation: LaunchIsolation | None) -> str:
    if agent_isolation is None:
        return "Agent isolation: not recorded"
    line = agent_isolation.line()
    return line[:1].upper() + line[1:]


def _export_lines(exports: CloseExports | None) -> list[str]:
    if exports is None:
        return ["Exports: not finished"]
    kb = exports.kb_write_back
    return [
        f"Recipe KB write-back: {kb.status} {kb.reason}".rstrip(),
        *step_lines(exports.knowledge_steps()),
        f"Breakdown: {exports.breakdown}",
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
        """Stop everything, then export by ``hard_stop_at`` how the session ended once the stop settled it; the report
        is written whatever became of the exports."""

        stop = await self._stopper.stop_everything(stop_reason, hard_stop_at)
        chose = final is not None and final.chosen is not None
        status = session_status(stop_reason, chose, error, stop.clean)
        exports = None
        try:
            export = self._exports.export(final, stop_reason, status)
            exports = await self._clock.wait_for(export, hard_stop_at - self._clock.now())
        except EXPORT_FAILURES:
            logger.exception("the CLOSE exports did not finish")
        finally:
            report = CloseReport(stop_reason, final, exports, stop, error)
            self.write_report(report)
        return report

    def write_report(self, report: CloseReport) -> None:
        """Write ``MB-report.json`` and ``MB-report.md``, then book the close in the session's flow; the session writes
        a CLOSE it cut short through here.

        The booking says that this report is the close of where the flow stands now
        (:func:`~hyperloom.scheduling.session_flow.leave_closed`). It comes after the report: a process that dies
        between the two leaves a session that reads as not closed, which a later run takes up again, and never one
        that reads as closed with no report of its close."""

        session_id, isolation = self._layout.session_id, self._agent_isolation
        document = report_document(report, session_id, self._clock.now(), isolation)
        atomic_write_json(self._layout.report, document, options=SHARED)
        atomic_write_text(self._layout.report_markdown, report_markdown(report, session_id, isolation), options=SHARED)
        chose = report.final is not None and report.final.chosen is not None
        try:
            session_flow.leave_closed(self._layout.flow, report.stop_reason.value, chose)
        except (OSError, ValueError, KeyError) as exc:  # raised, it would replace the cancel of a CLOSE cut short
            logger.warning("the close is not booked in the session's flow: a later run takes it up (%s)", exc)


__all__ = [
    "EXPORT_FAILURES",
    "CloseReport",
    "Closer",
    "SessionBusy",
    "ended_before_final",
    "report_document",
    "report_markdown",
    "reported_end",
    "reported_status",
]
