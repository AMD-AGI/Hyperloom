# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session wall-clock budget defences that live in the orchestrator loop."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from hyperloom.common.deadline import (
    CancelScope,
    current_cancel_scope,
)
from hyperloom.rounds.subprocess_kill import (
    RoundWatch,
    run_with_session_kill,
)


# The costliest action the catalogue prices, so a short budget cannot fit it.
_EXPENSIVE_ACTION = "integrate"
_EXPENSIVE_COST_MIN = 25.0
# Cheap enough to fit anything but a nearly-spent budget.
_CHEAP_ACTION = "profile"
# What the orchestrator may propose in FRAMEWORK_AGENT, priced above a five-minute budget.
_PROPOSABLE_ACTION = "explore"
_PROPOSABLE_PHASE = "FRAMEWORK_AGENT"
# An explore is admitted on something to measure too, at the gate after the budget one; this file is
# about the wall clock, so the tests that reach past it hand the explore a grid.
_PROPOSABLE_PARAMS: dict[str, Any] = {"grid": [{"name": "v1"}]}
# An action the catalogue prices at five minutes, and what one of the two sessions that motivated the wall-clock work
# actually measured for it.
_BASELINE_ACTION = "baseline"
_MEASURED_BASELINE_SEC = 51 * 60.0


# A slow AgentX baseline round: longer than any single GPU action's catalogue lease.
_SLOW_BASELINE_SEC = 9000.0


def _admission_params(action: str) -> dict[str, Any] | None:
    """What ``action`` has to carry for the gates after the budget to pass it on."""
    return dict(_PROPOSABLE_PARAMS) if action == _PROPOSABLE_ACTION else None


# One of the closing actions, exempt from the budget because the closing reserve is held back so it can run.
_CLOSING_ACTION = "report"
# The lane ``_CHEAP_ACTION`` holds while it runs, so a leak is observable.
_CHEAP_ACTION_LANE = "profile_lane"


def _never_finishes(started: asyncio.Event):
    """Build an executor that only ever ends by being cancelled."""

    async def _run(_ctx) -> dict:
        started.set()
        await asyncio.sleep(3600.0)
        return {}

    return _run


async def _settle(atask: asyncio.Task) -> None:
    """Wait for an action to finish unwinding, however it ended."""
    await asyncio.wait_for(asyncio.gather(atask, return_exceptions=True), timeout=5.0)


async def _done(payload: dict) -> dict:
    return payload


# Long enough that a round which ran to completion is unmistakable in the elapsed time, short enough that an abandoned
# thread cannot outlive the suite.
_BLOCKING_SEC = 30


def _blocks_in_a_thread(started: asyncio.Event, *, outcome: dict[str, Any]):
    """Build an executor shaped like every benchmark one: a subprocess in a thread."""

    async def _run(_ctx) -> dict:
        started.set()
        proc = await asyncio.to_thread(
            run_with_session_kill,
            ["sleep", str(_BLOCKING_SEC)],
            watch=RoundWatch(timeout=_BLOCKING_SEC * 4),
        )
        outcome["returncode"] = proc.returncode
        return {"returncode": proc.returncode}

    return _run


def _sleeps_in_a_thread(started: asyncio.Event, *, seconds: float = 2.0):
    """Build an executor whose thread has no way to hear a cancel."""

    async def _run(_ctx) -> dict:
        started.set()
        await asyncio.to_thread(time.sleep, seconds)
        return {}

    return _run


class TestTheCancelChannel:
    """The channel itself: what it carries, and how far it reaches."""

    @pytest.mark.asyncio
    async def test_code_outside_an_action_finds_no_scope(self):
        """A worker thread and a bare call are the same case: nothing to check."""
        assert await asyncio.to_thread(current_cancel_scope) is None

    def test_the_first_reason_is_the_one_kept(self):
        """A blanket cancel arriving second must not overwrite the specific cause."""
        scope = CancelScope()
        scope.cancel(reason="session_time_exhausted")
        scope.cancel(reason="dispatcher_pump_exit")
        assert scope.cancelled
        assert scope.reason == "session_time_exhausted"

    def test_a_scope_reports_whether_anything_is_watching_it(self):
        scope = CancelScope()
        assert not scope.has_listeners
        with scope.listening():
            assert scope.has_listeners
        assert not scope.has_listeners


async def _idle(*_args, **_kwargs) -> None:
    return None


async def _hang_forever(*_args, **_kwargs) -> None:
    await asyncio.sleep(3600)
