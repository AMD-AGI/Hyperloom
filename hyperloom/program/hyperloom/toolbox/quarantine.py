# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The cards of this machine recorded as lost, kept in the blackboard's ``NodeHealth``, and the failures counted
against its node.

Every test runs on this machine's one node, so the node itself is never quarantined: a failure held against it is
counted for the log (:meth:`Quarantine.count_failure`, for the toolbox's lifetime; the count is not persisted) and the
node stays in service. A card an ended sandbox kept takes no test while anything of that sandbox may still run. Once the
provider no longer counts on it (``LocalSandboxProvider.lost_cards``) it is recorded as lost, an event of the node with
its ``gpu_ids`` (:meth:`Quarantine.add_cards`), and it is recorded back in service if it returns
(:meth:`Quarantine.return_cards`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import replace

from hyperloom.contracts.blackboard.records import QuarantineEvent
from hyperloom.contracts.blackboard.vocab import QuarantineAction
from hyperloom.contracts.blackboard.interfaces import NodeHealth


class Quarantine:
    def __init__(self, health: NodeHealth) -> None:
        self._health = health
        self._failures: Counter[str] = Counter()

    async def cards(self) -> tuple[QuarantineEvent, ...]:
        """The card-level events the blackboard holds (cards recorded as lost), not the node-level ones an earlier
        release wrote."""

        return tuple(event for event in await self._health.quarantined() if event.gpu_ids)

    def count_failure(self, node: str) -> int:
        """Count one failure reported against ``node`` and return how many it has now."""

        self._failures[node] += 1
        return self._failures[node]

    async def add_cards(self, node: str, gpu_ids: Iterable[int], reason: str) -> None:
        """Record cards of ``node`` as lost, as one event; the node itself stays in service."""

        await self._health.record_quarantine(
            QuarantineEvent(
                node=node, action=QuarantineAction.QUARANTINE, reason=reason, gpu_ids=tuple(sorted(gpu_ids))
            )
        )

    async def return_cards(self, node: str, gpu_ids: Iterable[int], reason: str) -> None:
        """Record cards of ``node`` that :meth:`add_cards` recorded lost as back in service.

        A lift names one recorded card set exactly, so every set holding any of them is lifted whole and the rest of
        it is recorded lost again.
        """

        back = frozenset(gpu_ids)
        for event in await self.cards():
            if event.node != node or back.isdisjoint(event.gpu_ids):
                continue
            await self._health.record_quarantine(
                QuarantineEvent(node=node, action=QuarantineAction.LIFT, reason=reason, gpu_ids=event.gpu_ids)
            )
            kept = tuple(gpu for gpu in event.gpu_ids if gpu not in back)
            if kept:
                await self._health.record_quarantine(replace(event, gpu_ids=kept))
