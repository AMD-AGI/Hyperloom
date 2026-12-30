# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's status and exit code: completed, and 0, only for a session that ran its course, chose a commit and
left nothing behind; handed over, and 75, for one its leg handed over and that stopped clean; any other ending exits
1, aborted when the session was stopped from outside and failed otherwise.

A ``final-only`` carries the stop reason of the session it finishes, so a session that was stopped, or killed with
the machine it ran on, stays a session that did not complete even when FINAL then chose for it.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.toolbox import QueueState
from hyperloom.scheduling.close import CloseReport
from hyperloom.scheduling.final import FinalChoice
from hyperloom.scheduling.final_candidates import FinalCandidate
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.session.processes import ProcessRecord
from hyperloom.scheduling.stops import EXIT_HANDED_OVER, SessionStatus, SessionStopReason, StopReport

CHOSEN = FinalChoice(
    FinalCandidate("integration", INTEGRATION_BRANCH, "i1", 1041.0), (), "the higher value", "output_throughput", 64
)
CLEAN = StopReport((), QueueState())
LEFTOVER = ProcessRecord(4242, 4242, 0.0, "b01", ("sleep", "600"), "scope")
UNCLEAN = StopReport((LEFTOVER,), QueueState())


def _outcome(reason: SessionStopReason, final: FinalChoice | None, stop: StopReport, error: str = "") -> SessionOutcome:
    close = CloseReport(reason, final, None, stop, error)
    return SessionOutcome(reason, final, close, error)


@pytest.mark.parametrize(
    "outcome",
    [
        _outcome(SessionStopReason.TIME_EXHAUSTED, CHOSEN, CLEAN),
        _outcome(SessionStopReason.JUDGE_STOPPED, CHOSEN, CLEAN),
        _outcome(SessionStopReason.MAPPED, None, CLEAN),
        _outcome(SessionStopReason.REVIEW_REJECTED, None, CLEAN),
    ],
    ids=["time-exhausted", "judge-stopped", "mapped", "review-rejected"],
)
def test_a_session_that_ran_its_course_and_stopped_clean_completes_and_exits_zero(outcome: SessionOutcome) -> None:
    assert (outcome.status, outcome.exit_code) == (SessionStatus.COMPLETED, 0)


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        (_outcome(SessionStopReason.TIME_EXHAUSTED, CHOSEN, UNCLEAN), SessionStatus.FAILED),
        (
            _outcome(
                SessionStopReason.TIME_EXHAUSTED, CHOSEN, StopReport((), QueueState(running_by_branch={"b01": 1}))
            ),
            SessionStatus.FAILED,
        ),
        (_outcome(SessionStopReason.TIME_EXHAUSTED, CHOSEN, StopReport((), None)), SessionStatus.FAILED),
        (
            _outcome(SessionStopReason.TIME_EXHAUSTED, None, CLEAN, "the session deadline passed before FINAL"),
            SessionStatus.FAILED,
        ),
        (_outcome(SessionStopReason.TIME_EXHAUSTED, None, CLEAN), SessionStatus.FAILED),
        (_outcome(SessionStopReason.TIME_EXHAUSTED, replace(CHOSEN, chosen=None), CLEAN), SessionStatus.FAILED),
        (_outcome(SessionStopReason.SIGNAL, None, CLEAN), SessionStatus.ABORTED),
        (_outcome(SessionStopReason.SIGNAL, CHOSEN, CLEAN), SessionStatus.ABORTED),
        (_outcome(SessionStopReason.SIGNAL, CHOSEN, UNCLEAN), SessionStatus.ABORTED),
        (_outcome(SessionStopReason.PRELUDE_FAILED, None, CLEAN, "no baseline"), SessionStatus.FAILED),
        (_outcome(SessionStopReason.KILLED, CHOSEN, CLEAN), SessionStatus.ABORTED),
        (_outcome(SessionStopReason.NO_MEASUREMENT_CARDS, None, CLEAN), SessionStatus.ABORTED),
        (_outcome(SessionStopReason.ABORTED, None, CLEAN, "RuntimeError: boom"), SessionStatus.FAILED),
        (_outcome(SessionStopReason.MAPPED, None, UNCLEAN), SessionStatus.FAILED),
        (SessionOutcome(SessionStopReason.TIME_EXHAUSTED, CHOSEN, None, ""), SessionStatus.FAILED),
    ],
    ids=[
        "process-left",
        "test-running",
        "queue-unknown",
        "deadline-before-final",
        "final-never-ran",
        "nothing-chosen",
        "signal",
        "chosen-after-a-signal",
        "signal-left-a-process",
        "prelude-failed",
        "killed-then-finished",
        "no-measurement-cards",
        "raised",
        "mapped-left-a-process",
        "close-never-ran",
    ],
)
def test_every_other_ending_exits_one_aborted_when_stopped_from_outside_and_failed_otherwise(
    outcome: SessionOutcome, status: SessionStatus
) -> None:
    assert (outcome.status, outcome.exit_code) == (status, 1)


def test_a_session_whose_leg_s_time_was_used_up_and_that_stopped_clean_was_handed_over_and_exits_75() -> None:
    outcome = _outcome(SessionStopReason.LEG_TIME_EXHAUSTED, None, CLEAN)

    assert (outcome.status, outcome.exit_code) == (SessionStatus.HANDED_OVER, EXIT_HANDED_OVER)
    assert EXIT_HANDED_OVER == 75 and not outcome.completed, "it has not ended, and its next leg takes it up"


@pytest.mark.parametrize(
    "outcome",
    [
        _outcome(SessionStopReason.LEG_TIME_EXHAUSTED, None, UNCLEAN),
        _outcome(SessionStopReason.LEG_TIME_EXHAUSTED, None, CLEAN, "RuntimeError: boom"),
        SessionOutcome(SessionStopReason.LEG_TIME_EXHAUSTED, None, None, ""),
        _outcome(SessionStopReason.LEG_TIME_EXHAUSTED, CHOSEN, CLEAN),
    ],
    ids=["process-left", "an-error", "close-never-ran", "finished-by-a-final-only"],
)
def test_a_hand_over_that_left_something_behind_ended_with_an_error_or_was_finished_failed(
    outcome: SessionOutcome,
) -> None:
    assert (outcome.status, outcome.exit_code) == (SessionStatus.FAILED, 1)
