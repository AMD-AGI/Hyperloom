# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Drive the dispatcher until the work it started has finished and been booked."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

if TYPE_CHECKING:
    from hyperloom.orchestrator.loop.dispatcher import DispatcherCollaborator


def stub_gpu_pool() -> SimpleNamespace:
    """A pool whose `release` is recorded."""
    return SimpleNamespace(release=AsyncMock())


async def wait_for_running_action(dispatcher: "DispatcherCollaborator", *, timeout: float) -> None:
    """Wait until an action the dispatcher runs finishes or ``timeout`` elapses; returns at once when none runs."""
    running = [entry.atask for entry in dispatcher._inflight_actions.values() if not entry.atask.done()]
    if running:
        await asyncio.wait(running, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)


async def pump_until_settled(dispatcher: "DispatcherCollaborator", *, timeout: float = 10.0) -> None:
    """Pump until nothing the dispatcher started is running or awaiting bookkeeping."""

    async def _drive() -> None:
        await dispatcher.pump_dispatcher_once()
        while dispatcher._inflight_actions or dispatcher.has_unbooked_completions():
            await wait_for_running_action(dispatcher, timeout=0.05)
            await dispatcher.pump_dispatcher_once()

    await asyncio.wait_for(_drive(), timeout)
