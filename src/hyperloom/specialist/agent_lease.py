# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An autonomous branch's sandbox leases. Only the initial grant may wait inside the toolbox."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.contracts.toolbox import BranchLease, LeaseCharge, RequestRejected
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.specialist.dev_sandbox import MINUTE, TOO_MANY
from hyperloom.specialist.runtime import PreflightFailed, SessionStart
from hyperloom_common.shared_storage import write_shared_text

if TYPE_CHECKING:
    from hyperloom.toolbox.toolbox import RealToolbox

log = logging.getLogger(__name__)

LEASE_FILE = "agent-lease.json"
QUEUED = "a measurement is queued"


@dataclass(frozen=True)
class AgentLeases:
    """Persist the current lease for release and crash recovery, never a reservation between shared grants."""

    start: SessionStart
    toolbox: RealToolbox
    path: Path
    clock: Callable[[], float]
    sleep: Callable[[float], Awaitable[None]]

    def hold(self, lease: BranchLease) -> None:
        document = {
            "lease_id": lease.lease_id,
            "branch_id": lease.branch_id,
            "gpu_ids": list(lease.gpu_ids),
            "root": str(lease.root),
            "env": dict(lease.env),
            "remaining_cards": lease.remaining_cards,
        }
        write_shared_text(self.path, json.dumps(document))

    def held(self) -> BranchLease:
        document = json.loads(self.path.read_text(encoding="utf-8"))
        return BranchLease(**{**document, "gpu_ids": tuple(document["gpu_ids"]), "root": Path(document["root"])})

    async def acquire(
        self,
        cards: int,
        least_run_seconds: float,
        poll_seconds: float,
        may_wait: Callable[[], Awaitable[bool]],
        note: Callable[[str], Awaitable[None]],
    ) -> BranchLease:
        """Retry capacity refusals only while the agent would still have its minimum run time."""
        began, noted = self.clock(), False
        while True:
            try:
                return await self._grant(cards, max(self.start.task.deadline - self.clock(), 1.0))
            except RequestRejected as error:
                if error.code not in TOO_MANY:
                    raise PreflightFailed([f"the toolbox leased no cards for the agent's sandbox: {error}"]) from error
                busy: Exception = error
            except SandboxUnavailable as error:
                busy = error
            if not await may_wait():
                waited = (self.clock() - began) / MINUTE
                need = least_run_seconds / MINUTE
                raise PreflightFailed(
                    [
                        f"the toolbox leased no cards for the agent's sandbox: it waited {waited:.1f} min for cards,"
                        f" and the agent would now run under the {need:g} min it needs before EXPLORE ends: {busy}"
                    ]
                ) from busy
            if not noted:
                noted = True
                log.info("the agent of %s waits for cards: %s", self.start.branch, busy)
                await note(f"the agent's sandbox waits for cards, asked again until they are free: {busy}")
            await self.sleep(poll_seconds)

    async def _grant(self, cards: int, lifetime: float, wait: float | None = None) -> BranchLease:
        branch = self.start.branch
        charge = LeaseCharge(LeaseKind.AUTONOMOUS, branch, interruptible=self.toolbox.lease_shares())
        return await self.toolbox.lease_branch_sandbox(
            branch, cards, wait_sec=wait, charge=charge, lifetime_sec=lifetime
        )

    async def reclaim_reason(self, until: float) -> str:
        if not self.path.exists():
            return "the measurement card was already returned"
        if self.clock() >= until:
            return "the run on shared cards reached its end"
        if (await self.toolbox.queue_state()).queued:
            return QUEUED
        return ""

    async def _idle(self) -> bool:
        state = await self.toolbox.queue_state()
        return not (state.running or state.queued or state.pending_build_by_branch)

    async def regrant(self, until: float, ready: Callable[[], bool], poll_seconds: float) -> BranchLease | None:
        """Wait off-card, including between transient refusals, only within the original budget."""
        while self.clock() < until and self.toolbox.lease_shares():
            idle = await self._idle()
            if not ready() or (left := until - self.clock()) <= 0:
                return None
            if idle and (lease := await self._try_idle(left)):
                return lease
            if (left := until - self.clock()) > 0:
                await self.sleep(min(poll_seconds, left))
        return None

    async def _try_idle(self, left: float) -> BranchLease | None:
        """The toolbox arbitrates the grant; a test may queue while the grant is recorded."""
        try:
            lease = await self._grant(1, left, wait=0)
        except RequestRejected as error:
            if error.code not in TOO_MANY:
                raise
            return None
        except SandboxUnavailable:
            return None
        granted = False
        try:
            if not await self._idle():
                return None
            self.hold(lease)
            granted = True
            return lease
        finally:
            if not granted:
                await asyncio.shield(self.toolbox.release_branch_sandbox(lease.lease_id))
