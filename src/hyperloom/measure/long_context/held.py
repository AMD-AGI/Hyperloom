# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The accuracy check a test runs on its own server, after its measured rounds and before the server's teardown.

The check judges the recipe's answers, not one server process, so the server the test measured on is as good as a fresh
one and costs no boot (InferenceX already evaluates on the measured server: ``local._held_rounds``). The local backend
holds the server up past its last measured round and runs :func:`run_held_checks` before the teardown: the long-context
check, which boots no server of its own.

Before the check the server's prefix cache, and with it HiCache's host tier, is flushed where the framework exposes a
flush (sglang's ``/flush_cache``). A server that exposes none, or refuses the flush, keeps its cache: the check's prompts
are then disjoint from what the benchmark sent, being the staged synthetic set, which shares at most a chat template's
first tokens with a trace. Which of the two held is a note on the test.

A test whose server is not held up for it (a framework the lifecycle cannot hold, a fallback that restarted the server
per level, an AgentX test: ``BenchmarkPoint.holds_accuracy_checks``) runs the check on no server: :class:`NoServer`
makes it record the reason, never a pass and never a second boot.

An AgentX test that plans the long-context check is the exception: the local backend runs that check on its held server
when the session base has no golden layer, and otherwise on a server it boots after the measured rounds from the measured
launch less the golden layer's acceptance simulation (``HeldChecks.server`` says which, and the outputs file records it).
"""

from __future__ import annotations

import asyncio
import http.client
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from hyperloom.contracts.long_context import LONG_CONTEXT_HELD
from hyperloom.measure.eval_context import eval_context, served_context
from hyperloom.measure.long_context import staging as long_context_staging
from hyperloom.measure.long_context.outputs import clean_reason
from hyperloom.measure.long_context.plan import LongContextPlan
from hyperloom.measure.long_context.rounds import CheckServer, PassFailed, PassHost, Serving, run_long_context
from hyperloom.measure.phases import LONG_CONTEXT, OTHER, PhaseRecorder

__all__ = [
    "FLUSH_PATHS",
    "HeldChecks",
    "HeldServer",
    "NoServer",
    "flush_prefix_cache",
    "long_context_unheld",
    "run_held_checks",
    "served_by",
]

#: The endpoint that drops a framework's prefix cache, by the framework's name; a framework not named exposes none.
FLUSH_PATHS = {"sglang": "/flush_cache"}
FLUSHED = "prefix cache flushed before the accuracy checks"
_NOT_FLUSHED = "prefix cache not flushed before the accuracy checks ({why}); their prompts are disjoint from the trace"
_FLUSH_TIMEOUT_SEC = 60.0
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def flush_prefix_cache(base_url: str, framework: str) -> str:
    """Ask the server at ``base_url`` to drop its prefix cache; the note that says whether it did, and why not."""
    path = FLUSH_PATHS.get(framework)
    if path is None:
        return _NOT_FLUSHED.format(why=f"{framework or 'the framework'} exposes no flush")
    request = urllib.request.Request(base_url + path, data=b"", method="POST")
    try:
        with _OPENER.open(request, timeout=_FLUSH_TIMEOUT_SEC) as reply:
            reply.read()
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        return _NOT_FLUSHED.format(why=clean_reason(f"{path} answered {type(exc).__name__}: {exc}"))
    return FLUSHED


@dataclass(frozen=True)
class HeldServer:
    """The test's own server, still up: where it listens, the framework serving it, and whether the run is being stopped.
    A check's host (``rounds.PassHost``) whose start starts nothing and whose stop stops nothing."""

    serving: Serving
    framework: str
    stopping: Callable[[], bool]

    async def start(self, index: int, deadline: float) -> Serving:
        return self.serving

    async def stop(self) -> None:
        return None

    def should_stop(self) -> bool:
        return self.stopping()


@dataclass(frozen=True)
class NoServer:
    """The host of a check whose test held no server up: every start fails with ``reason``."""

    reason: str

    async def start(self, index: int, deadline: float) -> Serving:
        raise PassFailed(self.reason)

    async def stop(self) -> None:
        return None

    def should_stop(self) -> bool:
        return False


def served_by(envs: dict[str, Any], carried: str | None) -> int | None:
    """The tokens of context a launch serves, from its point's ``envs`` and the server arguments ``carried`` there (as
    ``points.launch_carriers`` gives them): its context flag, else its ``MAX_MODEL_LEN`` (as ``eval_context`` reads them);
    ``None`` when it states neither, which leaves the server's own default, and the requests then find out."""
    flag = served_context(carried or "")
    return flag.tokens if flag is not None else eval_context(envs)


@dataclass(frozen=True)
class HeldChecks:
    """The check a test plans (``None`` when it plans none), the test's output directory, where its outputs go, the
    context its launch serves (``None`` when it states none) and which server the long-context check asks
    (``LONG_CONTEXT_SERVERS``)."""

    long_context: LongContextPlan | None
    output_dir: Path
    served_context: int | None
    server: str = LONG_CONTEXT_HELD


async def run_held_checks(checks: HeldChecks, server: HeldServer, phases: PhaseRecorder) -> str:
    """Flush the server's prefix cache, then ask it the ``checks``, which write their outputs below the test's output
    directory; the flush's note. The phase is the check's."""
    phases.begin(LONG_CONTEXT)
    flush = await asyncio.to_thread(flush_prefix_cache, server.serving.base_url, server.framework)
    if checks.long_context is not None:
        await _long_context(checks.long_context, checks, server)
    phases.begin(OTHER)
    return flush


async def long_context_unheld(checks: HeldChecks, reason: str) -> None:
    """The long-context check of a test whose server was not held up for it: its outputs say ``reason``, no server starts."""
    if checks.long_context is not None:
        await _long_context(checks.long_context, replace(checks, served_context=None), NoServer(reason))


async def _long_context(plan: LongContextPlan, checks: HeldChecks, host: PassHost) -> None:
    prompts = long_context_staging.load_prompt_set(plan, os.environ)
    await run_long_context(
        plan, prompts, host, checks.output_dir, server=CheckServer(checks.served_context, checks.server)
    )
