# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How work the run itself stopped is told apart from work that failed.

One row per cause holds every name it is recorded under: the ``error_class`` the ledgers carry, the sentinel
``returncode`` a reaped subprocess comes back with, and the inference_suite step a stopped round's report names.
"""

from __future__ import annotations

from typing import NamedTuple

from inference_suite.contracts import FailedStep


__all__ = [
    "AGENTX_EARLY_STOP_ERROR_CLASS",
    "AGENTX_EARLY_STOP_RETURNCODE",
    "PHASE_TIME_EXHAUSTED_CLASS",
    "RUN_CANCELLED_CLASS",
    "RUN_CANCELLED_RETURNCODE",
    "SESSION_TIME_EXHAUSTED_CLASS",
    "SESSION_TIME_EXHAUSTED_RETURNCODE",
    "STOPPED_BY_FAILED_STEP",
    "STOPPED_BY_RETURNCODE",
    "STOPPED_BY_THE_RUN",
    "StoppedByTheRun",
    "stop_returncode",
]

# Labels work that never ran, or did not finish, because the session wall-clock budget was spent.
SESSION_TIME_EXHAUSTED_CLASS = "session_time_exhausted"
SESSION_TIME_EXHAUSTED_RETURNCODE: int = -915

# Labels work that never started because the current phase's wall-clock budget could not fit it.
PHASE_TIME_EXHAUSTED_CLASS = "phase_time_exhausted"

# Labels work the session stopped from outside -- a shutdown, or a budget the dispatcher found spent. The value is
# persisted in round records that tools outside this repo read, so it keeps its historical spelling.
RUN_CANCELLED_CLASS = "orchestrator_cancelled"
RUN_CANCELLED_RETURNCODE: int = -917

# Sentinel ``returncode`` and ``error_class`` of an AgentX round its checkpoint stopped for trailing the reference: a
# ruling on the candidate, not a stop of the run.
AGENTX_EARLY_STOP_RETURNCODE: int = -919
AGENTX_EARLY_STOP_ERROR_CLASS: str = "agentx_early_stop"


class StoppedByTheRun(NamedTuple):
    """How work that the run stopped from outside is recorded.

    ``returncode`` and ``failed_step`` are ``None`` for a cause no subprocess or report names.
    """

    error_class: str
    interrupted: str
    never_started: str
    ends_the_batch: bool
    returncode: int | None = None
    failed_step: FailedStep | None = None


# The causes, keyed by the class the ledgers carry.
STOPPED_BY_THE_RUN: dict[str, StoppedByTheRun] = {
    stop.error_class: stop
    for stop in (
        StoppedByTheRun(
            error_class=SESSION_TIME_EXHAUSTED_CLASS,
            interrupted="session wall-clock budget exhausted while this round was running",
            never_started="session wall-clock budget exhausted before this round ran",
            ends_the_batch=False,
            returncode=SESSION_TIME_EXHAUSTED_RETURNCODE,
            failed_step=FailedStep.DEADLINE_EXHAUSTED,
        ),
        StoppedByTheRun(
            error_class=PHASE_TIME_EXHAUSTED_CLASS,
            interrupted="phase wall-clock budget exhausted while this round was running",
            never_started="phase wall-clock budget exhausted before this round ran",
            ends_the_batch=False,
        ),
        StoppedByTheRun(
            error_class=RUN_CANCELLED_CLASS,
            interrupted="the session cancelled this action while this round was running",
            never_started="the session cancelled this action before this round ran",
            ends_the_batch=True,
            returncode=RUN_CANCELLED_RETURNCODE,
            failed_step=FailedStep.CANCELLED,
        ),
    )
}
# The same causes, keyed by the sentinel a subprocess comes back with.
STOPPED_BY_RETURNCODE: dict[int, StoppedByTheRun] = {
    stop.returncode: stop for stop in STOPPED_BY_THE_RUN.values() if stop.returncode is not None
}
# The same causes, keyed by the step a stopped round's report names.
STOPPED_BY_FAILED_STEP: dict[FailedStep, StoppedByTheRun] = {
    stop.failed_step: stop for stop in STOPPED_BY_THE_RUN.values() if stop.failed_step is not None
}


def stop_returncode(error_class: str | None) -> int | None:
    """The sentinel returncode of work recorded under ``error_class``, or ``None`` when no stop returns one."""
    stop = STOPPED_BY_THE_RUN.get(error_class or "")
    return None if stop is None else stop.returncode
