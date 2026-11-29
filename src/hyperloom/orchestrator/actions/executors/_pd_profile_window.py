# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-role step profiling windows on the PD engines of a node-list session."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from typing import Any

from .serving import _pd_round_server as pd_round
from .serving._multi_node_restart_settings import profile_stop_timeout

log = logging.getLogger(__name__)

PD_POLL_S = 5.0


async def _await_pd_role_traces(root: str, roles: list[str], since_unix: float) -> None:
    """Wait until each of ``roles`` has a trace written under ``root`` since ``since_unix``.

    Polls every ``PD_POLL_S`` seconds for at most the profile stop timeout.
    """
    timeout_s = profile_stop_timeout()
    deadline = time.monotonic() + timeout_s
    while True:
        found = await asyncio.to_thread(pd_round.select_pd_node_traces, root, since_unix)
        missing = [role for role in roles if role not in found]
        if not missing:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            log.warning("profile_executor: no PD trace from %s under %s after %.0fs", missing, root, timeout_s)
            return
        await asyncio.sleep(min(PD_POLL_S, remaining))


async def _open_pd_windows_when_busy(prof_body: dict[str, Any], opened: list[str]) -> None:
    """Start each PD role's step window once all its engines run requests, appending the started roles to ``opened``.

    Waits ``HYPERLOOM_MN_PROFILE_WARMUP_S`` (default 60) first. A role whose load cannot be read, or that is still idle
    after ``HYPERLOOM_MN_PROFILE_WARMUP_MAX_S`` (default 1800), is started anyway with a warning.
    """
    await asyncio.sleep(float(os.environ.get("HYPERLOOM_MN_PROFILE_WARMUP_S", "60") or 60))
    deadline = time.monotonic() + float(os.environ.get("HYPERLOOM_MN_PROFILE_WARMUP_MAX_S", "1800") or 1800)
    pending = list(pd_round.PD_PROFILE_ROLES)
    while pending:
        busy = await pd_round.pd_role_busy(pending)
        expired = time.monotonic() >= deadline
        ready = [role for role in pending if busy.get(role) is not False or expired]
        for role in ready:
            if busy.get(role) is not True:
                log.warning(
                    "profile_executor: PD %s engines %s; opening its profile window anyway",
                    role,
                    "still idle at the warmup limit" if busy.get(role) is False else "report no load",
                )
        if ready:
            opened.extend(await pd_round.trigger_pd_engine_profile("start", prof_body, roles=ready))
            pending = [role for role in pending if role not in ready]
        if pending:
            await asyncio.sleep(PD_POLL_S)


@contextlib.asynccontextmanager
async def pd_step_profile_window(prof_body: dict[str, Any], since_unix: float):
    """Run the body while each PD role records its own step window, opened once that role is busy.

    Each engine closes its window after its steps; once the body has run, the roles that opened one are waited on for
    their traces and then sent one safety stop.

    Raises:
        Exception: what opening a window raised, once the body has run.
    """
    opened: list[str] = []
    open_task = asyncio.create_task(_open_pd_windows_when_busy(prof_body, opened))
    body_done = False
    failure: BaseException | None = None
    try:
        yield
        body_done = True
    finally:
        if not open_task.done():
            open_task.cancel()
            try:
                await open_task
            except (asyncio.CancelledError, OSError, RuntimeError, ValueError) as exc:
                log.debug("profile_executor: PD window task ended during cleanup: %r", exc)
        elif not open_task.cancelled():
            failure = open_task.exception()
        if opened:
            try:
                if body_done and prof_body.get("output_dir"):
                    await _await_pd_role_traces(str(prof_body["output_dir"]), opened, since_unix)
            finally:
                await pd_round.trigger_pd_engine_profile("stop", roles=opened)
    if failure is not None:
        raise failure
