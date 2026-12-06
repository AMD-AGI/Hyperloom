# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The toolbox of a training session: the common queue, log and blackboard ports over the training executor.

One test runs at a time: it holds the whole node. Tests and profiles are run (a sweep, FINAL's, measures its one point
as a test): a training session runs no reproduction case, so that kind is refused at acceptance.

The session holds its node for hours whether a test runs or not, so the toolbox keeps it busy (:func:`keeper_action`):
when nothing has been queued or running for :attr:`NodeKeeping.idle_seconds` once the session's work has begun, it runs
a filler test, a health measurement of the integration head at the lowest priority, which records how the node's
throughput drifts over the session and keeps its caches warm; real work arriving while a filler runs takes the node back
at once, the filler withdrawn.

The slot tools' jobs (:mod:`.kernel_check`, :mod:`.gpu_run`, :mod:`.gemm_tune`) use the node's idle slots instead
(:mod:`.slots`), and a job that has waited its turn holds the tests back until it has run. A test submitted while jobs
hold cards stops those that may be stopped and starts once their cards are back; a filler waits while jobs run or
wait, and gives the node to a job that arrives.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.contracts.blackboard.vocab import INTEGRATION_BRANCH
from hyperloom_multibranch.contracts.toolbox import QueueState, RequestRejected
from hyperloom_multibranch.toolbox.leased_toolbox import capped_policy, session_stores
from hyperloom_multibranch.toolbox.queue import WAITING_STATES, State
from hyperloom_multibranch.toolbox.tools.base import ToolJobs
from hyperloom_multibranch.toolbox.toolbox import AcceptanceSetup, RealToolbox, ToolboxStores, ToolboxTuning
from hyperloom_multibranch.training.executor import TrainingExecutor
from hyperloom_multibranch.training.slots import NodeSlots

logger = logging.getLogger(__name__)

SUPPORTED_KINDS = frozenset({TestKind.TEST.value, TestKind.PROFILE.value})


class KeeperAction(str, Enum):
    WAIT = "wait"
    FILL = "fill"
    YIELD = "yield"


@dataclass(frozen=True)
class NodeKeeping:
    """How the toolbox keeps its node busy: how long it may stand idle before a filler test takes it, how often that is
    looked at, and the clock and sleep it is looked at by."""

    idle_seconds: float = 120.0
    tick_seconds: float = 15.0
    clock: Callable[[], float] = field(default=time.time)
    sleep: Callable[[float], Awaitable[None]] = field(default=asyncio.sleep)


def keeper_action(
    state: QueueState, filler_in_flight: bool, idle_for: float, began: bool, idle_seconds: float, checks: bool = False
) -> str:
    """What the keeper does now: ``yield`` a running filler when other work is queued behind it or kernel ``checks``
    wait or run, ``fill`` a node that has stood idle for ``idle_seconds`` once the session's work ``began`` (before it,
    no integration head exists to measure) and no check wants it, else ``wait``. ``idle_for`` is how long nothing has
    been queued or running."""

    if filler_in_flight:
        return KeeperAction.YIELD if state.queued or checks else KeeperAction.WAIT
    if began and not checks and not state.queued and not state.running and idle_for >= idle_seconds:
        return KeeperAction.FILL
    return KeeperAction.WAIT


class TrainingToolbox(RealToolbox):
    """A :class:`RealToolbox` whose executor holds a node: ``start`` readies (and warms) it before the first test and
    keeps it busy, ``close`` gives it back."""

    def __init__(
        self,
        stores: ToolboxStores,
        executor: TrainingExecutor,
        acceptance: AcceptanceSetup,
        tuning: ToolboxTuning,
        keeping: NodeKeeping | None = NodeKeeping(),
        *,
        tools: ToolJobs | None = None,
        slots: NodeSlots | None = None,
    ) -> None:
        self._slots = slots
        super().__init__(stores, executor, acceptance, tools=tools, tuning=tuning)
        self._training = executor
        self._keeping = keeping
        if slots is not None:
            slots.attach(self._testing, self._tests_wait, self._pump)
        self._keeper: asyncio.Task[None] | None = None
        self._filler: str | None = None
        self._began = False

    async def start(self) -> None:
        await self._training.start()
        await super().start()
        if self._keeping is not None:
            self._keeper = asyncio.create_task(self._keep_busy(self._keeping))

    async def close(self) -> None:
        if self._keeper is not None:
            self._keeper.cancel()
            await asyncio.gather(self._keeper, return_exceptions=True)
        try:
            await super().close()
        finally:
            await self._training.close()

    async def submit_test(self, request: TestRequest) -> str:
        request_id = await super().submit_test(request)
        if request.purpose is not Purpose.HEALTH:
            self._began = True
            if self._slots is not None and (stopped := self._slots.stop_all()):
                logger.info("test %s takes the node back from %d slot job(s)", request_id, stopped)
        return request_id

    def _testing(self) -> bool:
        return any(item.state is State.RUNNING for item in self._queue.items())

    def _tests_wait(self) -> bool:
        return any(item.state in WAITING_STATES for item in self._queue.items())

    def _parallel_limit(self) -> int | None:
        return 0 if self._slots is not None and self._slots.blocks_tests else None

    def _pump(self) -> None:
        super()._pump()
        if self._slots is not None:
            self._slots.poke()

    def _checks_want_node(self) -> bool:
        return self._slots is not None and (self._slots.busy or self._slots.waiting > 0)

    def _filler_in_flight(self) -> bool:
        return self._filler is not None and self._filler in self._tasks

    async def _keep_busy(self, keeping: NodeKeeping) -> None:
        idle_since = keeping.clock()
        while True:
            await keeping.sleep(keeping.tick_seconds)
            state = await self.queue_state()
            now = keeping.clock()
            if state.queued or state.running:
                idle_since = now
            action = keeper_action(
                state,
                self._filler_in_flight(),
                now - idle_since,
                self._began,
                keeping.idle_seconds,
                self._checks_want_node(),
            )
            if action is KeeperAction.YIELD:
                logger.info("a filler test gives the node back to queued tests or kernel checks")
                await self.cancel(self._filler)
                self._filler = None
            elif action is KeeperAction.FILL:
                await self._fill()
                idle_since = now

    async def _fill(self) -> None:
        head = await self._repo.head(INTEGRATION_BRANCH)
        request = TestRequest(
            kind=TestKind.TEST, purpose=Purpose.HEALTH, branch_id=INTEGRATION_BRANCH, parent_commit=head
        )
        try:
            self._filler = await super().submit_test(request)
        except RequestRejected as rejected:
            logger.warning("the idle node's filler test was refused: %s", rejected)
            return
        logger.info("the node stood idle: filler test %s measures the integration head %s", self._filler, head)


def build_training_toolbox(
    executor: TrainingExecutor,
    blackboard: LocalBlackboard,
    acceptance: AcceptanceSetup,
    directory: Path,
    run_id: str,
    *,
    tools: ToolJobs | None = None,
    slots: NodeSlots | None = None,
) -> TrainingToolbox:
    """The toolbox of a training session whose log and attempts live in ``directory``, serving ``tools`` (the kernel
    check) on the idle ``slots`` of its node; call ``await toolbox.start()`` before use."""

    return TrainingToolbox(
        session_stores(blackboard, directory, run_id),
        executor,
        replace(acceptance, supported_kinds=SUPPORTED_KINDS),
        ToolboxTuning(policy=capped_policy(None, 1)),
        tools=tools,
        slots=slots,
    )


__all__ = [
    "SUPPORTED_KINDS",
    "KeeperAction",
    "NodeKeeping",
    "TrainingToolbox",
    "build_training_toolbox",
    "keeper_action",
]
