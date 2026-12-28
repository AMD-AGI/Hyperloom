# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Why a session stops, how it ended, the operator's stop signals, and the two session-wide stops.

Ending exploration stops every specialist branch, withdraws the tests the branches stopped earlier were left to finish,
and keeps the integration branch for FINAL; a branch stop or a withdrawal that fails there is logged, not raised.
Stopping everything stops every branch including integration, which withdraws every test, then releases what the
session holds: it stops the MCP service the specialists reach their tools on, closes the toolbox, which releases the
sandboxes it holds, and kills every process the scheduler started, then reports what is still alive. The toolbox close
gets :data:`TOOLBOX_CLOSE_SECONDS`, or half the time left before the hard stop when that is less, the branch stops
the rest, and the release runs whether or not they finished. Both close the roster first, so no fork is admitted and
no branch opened afterwards, and void the forks and repairs still queued for a slot.
"""

from __future__ import annotations

import asyncio
import logging
import signal
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

from hyperloom.contracts.toolbox import QueueState
from hyperloom.scheduling.branches import BranchControl
from hyperloom.scheduling.context import SchedulerContext
from hyperloom.scheduling.decisions import Decision, DecisionKind
from hyperloom.session.processes import ProcessRecord
from hyperloom.scheduling.roster import BranchStop
from hyperloom.contracts.blackboard.vocab import StopCause
from hyperloom.session.settings import BranchKind
from hyperloom.scheduling.settle import failure_text, settled

if TYPE_CHECKING:
    from hyperloom.mcp.server import McpServer
    from hyperloom.toolbox.toolbox import RealToolbox

logger = logging.getLogger(__name__)

STOP_SIGNALS: tuple[signal.Signals, ...] = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
STOP_OVERRAN = "the stop overran the hard stop"
TOOLBOX_CLOSE_OVERRAN = "the toolbox did not close in time"
#: Clock seconds the toolbox gets to close; its close cancels its own work and releases its backend and sandboxes, so
#: it is quick even while a specialist hangs. Ending a local sandbox reaps its processes, which takes up to 27 s when one
#: of them outlives SIGKILL (``hyperloom.sandbox.reaper.ONE_REAP_SEC``); a local toolbox reaps its sandboxes all at once,
#: so the close fits one reap and a margin.
TOOLBOX_CLOSE_SECONDS = 30.0


class SessionStopReason(str, Enum):
    TIME_EXHAUSTED = "time_exhausted"
    #: Tests' GPU time plus card time any lease holds used the GPU hours ``--max-gpu-hours`` leaves EXPLORE; FINAL
    #: still runs.
    GPU_HOURS_EXHAUSTED = "gpu_hours_exhausted"
    #: The specialists' recorded LLM spend reached ``--max-llm-usd``; FINAL still runs.
    LLM_BUDGET_EXHAUSTED = "llm_budget_exhausted"
    #: The judge answered ``stop_session``: nothing measures convergence, so this is its judgement and not a
    #: measurement. FINAL still runs, and the session counts as one that ran its course.
    JUDGE_STOPPED = "judge_stopped"
    SIGNAL = "signal"
    PRELUDE_FAILED = "prelude_baseline_failed"
    #: The toolbox has fewer usable cards than one test needs; FINAL is skipped and the session failed.
    NO_MEASUREMENT_CARDS = "no_measurement_cards"
    #: The run asked to stop once its component agents' directions were mapped (``--stop-after-map``): PRELUDE and the
    #: map ran, EXPLORE and FINAL did not, and the map and dossier were left for a person to review.
    MAPPED = "mapped"
    #: A person rejected the session's agent map at its review (:mod:`.review`): PRELUDE and the map ran, no agent
    #: branch opened, and EXPLORE and FINAL did not run.
    REVIEW_REJECTED = "review_rejected"
    #: The session raised an error it does not handle; CLOSE still runs before it propagates.
    ABORTED = "aborted"
    #: The session was killed with the machine it ran on, so it never closed and wrote no report; only the emergency
    #: ``final-only`` recovery reports it, and finishing a dead session does not make it one that ran its course.
    KILLED = "killed"
    #: A restart of a hosted run ran FINAL over a session an earlier start left before FINAL and FINAL chose a commit:
    #: the run finished, after a restart, and counts as one that ran its course. No command ends a session for it any
    #: longer; it stays so the reports and breakdowns that recorded it still read.
    FINISHED_AFTER_RESTART = "finished_after_restart"
    #: The time of the leg the session ran in was used up before the session ended: EXPLORE ended for it, or another
    #: phase was cut. The session is handed over to its next leg (``run --resume``) and has not run its course.
    LEG_TIME_EXHAUSTED = "leg_time_exhausted"
    #: The session reached the review of its agent map in a leg that is told its time, and no person had decided:
    #: a leg does not wait for a person. The session is handed over, holding nothing, and its next leg
    #: (``run --resume``) reads the decision. It has not run its course.
    REVIEW_AWAITED = "review_awaited"


#: Stop reasons of a session that has not ended: its leg handed it over, and its next leg takes it up.
HANDED_OVER_REASONS = frozenset({SessionStopReason.LEG_TIME_EXHAUSTED, SessionStopReason.REVIEW_AWAITED})
#: Stop reasons a session ends with when it ran its course, a budget spent as set included.
COMPLETED_REASONS = frozenset(
    {
        SessionStopReason.TIME_EXHAUSTED,
        SessionStopReason.GPU_HOURS_EXHAUSTED,
        SessionStopReason.LLM_BUDGET_EXHAUSTED,
        SessionStopReason.JUDGE_STOPPED,
        SessionStopReason.FINISHED_AFTER_RESTART,
    }
)
#: Stop reasons from outside the optimization: an operator's signal, the machine dying under the session, or a toolbox
#: short of the cards one test needs; the breakdown reports such an ending as aborted.
ABORTED_REASONS = frozenset(
    {SessionStopReason.SIGNAL, SessionStopReason.KILLED, SessionStopReason.NO_MEASUREMENT_CARDS}
)


class SessionStatus(str, Enum):
    """How a session ended, as its breakdown's ``outcome.status`` names it (:func:`session_status`)."""

    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"
    #: The session has not ended: the leg it ran in handed it over, and the next leg takes it up (``run --resume``).
    HANDED_OVER = "handed_over"


#: The exit code of a session's process whose leg handed the session over: the session goes on in its next leg.
EXIT_HANDED_OVER = 75


def session_status(reason: SessionStopReason, chose: bool, error: str, clean: bool) -> SessionStatus:
    """How a session that stopped for ``reason`` ended.

    It completed, and exits 0, only when it ran its course without an ``error``, FINAL chose a commit (``chose``), and
    the stop left no process and no test behind (``clean``); or when, asked to stop after its map, it kept one without
    an error and the stop left nothing behind; or when a person rejected its agent map at its review and the stop left
    nothing behind. Any other ending was aborted when it stopped for one of :data:`ABORTED_REASONS`, and failed when it
    stopped for any other reason, :attr:`SessionStopReason.ABORTED` included.

    A session its leg handed over (:data:`HANDED_OVER_REASONS`), which chose nothing, stopped without an error and
    left nothing behind, has not ended: its process exits :data:`EXIT_HANDED_OVER`. With an error, or with something
    left behind, it failed; and so did one that a ``final-only`` finished after the hand-over, which chose a commit
    for a session that did not run its course.
    """

    if reason in HANDED_OVER_REASONS and not (chose or error) and clean:
        return SessionStatus.HANDED_OVER
    unoptimized = reason in (SessionStopReason.MAPPED, SessionStopReason.REVIEW_REJECTED)
    if not error and clean and (unoptimized or (chose and reason in COMPLETED_REASONS)):
        return SessionStatus.COMPLETED
    return SessionStatus.ABORTED if reason in ABORTED_REASONS else SessionStatus.FAILED


class StopSignals:
    """SIGINT, SIGTERM and SIGHUP routed to the event loop; the first one received is the one reported.

    Children lead sessions of their own, so a terminal's Ctrl-C reaches only the scheduler, which stops them itself;
    a second signal tells it to cut the orderly stop short, and it is remembered whenever it arrives.
    """

    def __init__(self) -> None:
        self._first: asyncio.Future[int] | None = None
        self._second: asyncio.Future[int] | None = None
        self._taken_from: dict[signal.Signals, Any] = {}

    def install(self) -> None:
        """Register the handlers on the running loop, remembering the ones they take the signals from."""

        loop = asyncio.get_running_loop()
        self._first = loop.create_future()
        self._second = loop.create_future()
        for sig in STOP_SIGNALS:
            self._taken_from[sig] = signal.getsignal(sig)
            loop.add_signal_handler(sig, self._on_signal, sig)

    def uninstall(self) -> None:
        """Hand each signal back to the handler it was taken from. The loop alone leaves SIGTERM and SIGHUP at the
        default, which kills: a process that armed a handler before the session, as the one that restores the cards
        a run set does, would lose it for whatever it still does once the session closed."""

        loop = asyncio.get_running_loop()
        for sig in STOP_SIGNALS:
            loop.remove_signal_handler(sig)
            taken_from = self._taken_from.pop(sig, None)
            if taken_from is not None:  # None is a handler Python did not install, which it cannot put back
                signal.signal(sig, taken_from)

    @property
    def received(self) -> int | None:
        return self._first.result() if self._first is not None and self._first.done() else None

    async def wait(self) -> int:
        """Return the first signal received, waiting for one if none has come yet; needs :meth:`install` first."""

        return await asyncio.shield(self._installed(self._first))

    async def wait_second(self) -> int:
        """Return the second signal received, waiting for it if it has not come yet."""

        return await asyncio.shield(self._installed(self._second))

    def _on_signal(self, sig: int) -> None:
        pending = next((future for future in (self._first, self._second) if future and not future.done()), None)
        if pending is not None:
            pending.set_result(sig)

    @staticmethod
    def _installed(future: asyncio.Future[int] | None) -> asyncio.Future[int]:
        if future is None:
            raise RuntimeError("StopSignals waited on before install()")
        return future


@dataclass(frozen=True)
class StopReport:
    """What outlived a session stop: registered processes still running and tests the toolbox still holds.

    ``queue`` is what the toolbox held once every branch was stopped, ``None`` when it did not report it in time;
    ``failures`` are the branch stops that failed, branch stops that overran their time, specialists that never
    confirmed their stop, branches placed on another node whose end there was never confirmed, and a toolbox close
    that raised or overran its own.
    """

    leftovers: tuple[ProcessRecord, ...]
    queue: QueueState | None
    failures: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        idle = self.queue is not None and self.queue.queued == 0 and self.queue.running == 0
        return not self.leftovers and not self.failures and idle


class SessionStopper:
    def __init__(
        self, context: SchedulerContext, branches: BranchControl, toolbox: RealToolbox, mcp: McpServer
    ) -> None:
        self._roster = context.roster
        self._branches = branches
        self._toolbox = toolbox
        self._mcp = mcp
        self._processes = context.processes
        self._decisions = context.decisions
        self._clock = context.clock

    async def end_exploration(self, reason: SessionStopReason) -> None:
        """Close the roster, void the queued forks and repairs, stop every specialist branch and withdraw the tests the
        branches stopped earlier were left to finish; the integration branch keeps its quota for FINAL.

        A branch stop that fails is logged and does not hold FINAL up: the branch's own ``STOP`` decision names the
        failure, and CLOSE kills whatever it left behind and reports what outlived that.
        """

        self._roster.close()
        for failure in await self._branches.void_queued(reason.value):
            logger.error("a queued fork or repair was not voided cleanly", exc_info=failure)
        for failure in await self._stop_open(reason, frozenset({BranchKind.SPECIALIST})):
            logger.error("a specialist branch did not stop cleanly at the end of EXPLORE", exc_info=failure)
        withdrawn = await settled(self._branches.withdraw_finishing_tests(reason.value))
        if isinstance(withdrawn, BaseException):
            logger.error("the tests the stopped branches were left to finish were not withdrawn", exc_info=withdrawn)

    async def stop_everything(self, reason: SessionStopReason, hard_stop_at: float) -> StopReport:
        """Close the roster, stop every branch, read the queue, :meth:`release` what the session holds, and report.

        Branches stop concurrently, each withdrawing its tests, and a failed branch stop is reported, not raised, so
        every other branch is still stopped. That gets the time before ``hard_stop_at`` (clock seconds) the toolbox
        close does not; the release runs afterwards whatever became of it. A stop cut there names what is not
        confirmed by then as one that ran to its end does.
        """

        self._roster.close()
        left = max(hard_stop_at - self._clock.now(), 0.0)
        closing = min(TOOLBOX_CLOSE_SECONDS, left / 2)
        try:
            halted = await self._clock.wait_for(self._halt(reason), left - closing)
        except asyncio.TimeoutError:
            halted = StopReport((), None, (STOP_OVERRAN, *self._unconfirmed()))
        released = await self.release(closing)
        report = replace(halted, leftovers=await self._processes.leftovers(), failures=(*halted.failures, *released))
        self._decisions.record(
            Decision(
                DecisionKind.SESSION_STOP,
                reason.value,
                detail={
                    "leftover_pids": [record.pid for record in report.leftovers],
                    "failures": list(report.failures),
                    "clean": report.clean,
                },
            )
        )
        return report

    async def release(self, closing: float) -> tuple[str, ...]:
        """Stop the MCP service, close the toolbox, giving it ``closing`` clock seconds, then kill every registered
        process; returns the close's failure, if it had one.

        A CLOSE cut short releases through here too, so the sandboxes and the processes go whatever else did not
        finish.
        """

        await asyncio.to_thread(self._mcp.stop)
        closed = await settled(self._clock.wait_for(self._toolbox.close(), closing))
        await self._processes.kill_all()
        if isinstance(closed, asyncio.TimeoutError):
            logger.error(TOOLBOX_CLOSE_OVERRAN)
            return (TOOLBOX_CLOSE_OVERRAN,)
        if isinstance(closed, BaseException):
            logger.error("the toolbox did not close", exc_info=closed)
            return (failure_text(closed),)
        return ()

    async def _halt(self, reason: SessionStopReason) -> StopReport:
        """What the branch stops leave; the queue is read before the toolbox closes and forgets it.

        Every test is withdrawn before any specialist is asked to stop: a specialist that hangs in its stop would
        otherwise hold its branch's withdrawal past the hard stop. Every specialist whose stop the runtime has not
        confirmed, at the end of EXPLORE or here, is asked once more, and one that still does not confirm it is a
        failure of the session stop. So is what a branch has on another node, when that node did not confirm its
        end: it is asked for once more, and named when it is still not confirmed.
        """

        failures = await self._branches.void_queued(reason.value)
        withdrawn = await settled(self._toolbox.withdraw_all(reason.value))
        if isinstance(withdrawn, BaseException):
            failures.append(withdrawn)
        failures += await self._stop_open(reason, frozenset(BranchKind))
        await self._branches.stop_unconfirmed_specialists()
        await self._branches.end_unconfirmed_on_nodes()
        status = await settled(self._toolbox.queue_state())
        if isinstance(status, BaseException):
            logger.error("the toolbox did not report its queue after the stop", exc_info=status)
        for failure in failures:
            logger.error("a step of the session stop failed", exc_info=failure)
        queue = None if isinstance(status, BaseException) else status
        return StopReport((), queue, (*map(failure_text, failures), *self._unconfirmed()))

    def _unconfirmed(self) -> tuple[str, ...]:
        """The specialists whose stop, and the branches whose end on another node, is not confirmed now."""

        unstopped = self._branches.unconfirmed_specialists()
        left = self._roster.left_on_nodes()
        return (
            *(f"the specialist of {branch} did not confirm its stop" for branch in unstopped),
            *(f"what {branch} has on {node} was not confirmed ended" for branch, node in left),
        )

    async def _stop_open(self, reason: SessionStopReason, kinds: frozenset[BranchKind]) -> list[BaseException]:
        stop = BranchStop(StopCause.SESSION_END, reason.value, self._clock.now())
        open_branches = [entry.branch for entry in self._roster.entries() if entry.stop is None and entry.kind in kinds]
        outcomes = await asyncio.gather(*(self._branches.stop_branch(branch, stop) for branch in open_branches))
        return [failure for failures in outcomes for failure in failures]


__all__ = [
    "ABORTED_REASONS",
    "COMPLETED_REASONS",
    "EXIT_HANDED_OVER",
    "HANDED_OVER_REASONS",
    "STOP_OVERRAN",
    "STOP_SIGNALS",
    "TOOLBOX_CLOSE_OVERRAN",
    "TOOLBOX_CLOSE_SECONDS",
    "SessionStatus",
    "SessionStopReason",
    "SessionStopper",
    "StopReport",
    "StopSignals",
    "session_status",
]
