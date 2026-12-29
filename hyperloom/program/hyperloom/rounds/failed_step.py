# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``error_class`` a round that inference_suite stopped at a :class:`FailedStep` is recorded under."""

from __future__ import annotations

from inference_suite.contracts import FailedStep

from hyperloom.common.failure_signature import is_engine_capacity_error

from hyperloom.rounds.failure_evidence import ENGINE_CAPACITY, FAILED_STEP_ERROR_CLASSES, server_death_class
from .round_stops import STOPPED_BY_FAILED_STEP


def failed_step_error_class(step: FailedStep, detail: str = "") -> str:
    """Return the ``error_class`` a round that failed at ``step`` is recorded under.

    ``detail`` is the report's ``failure_detail``: for a server that died after it was ready it is the death
    excerpt, which tells one way of dying while serving from the others. A server that exited before it was ready
    on a capacity error in ``detail`` is a config limit, not an engine fault.
    """
    if step is FailedStep.SERVER_EXITED_BEFORE_READY and is_engine_capacity_error(detail):
        return ENGINE_CAPACITY
    if step is FailedStep.SERVER_DIED:
        return server_death_class(detail)
    # A round inference_suite stopped on its deadline or on cancel was stopped by this run, so it is recorded as the
    # run's own stop rather than as a failure.
    stopped = STOPPED_BY_FAILED_STEP.get(step)
    return FAILED_STEP_ERROR_CLASSES[step] if stopped is None else stopped.error_class


__all__ = ["failed_step_error_class"]
