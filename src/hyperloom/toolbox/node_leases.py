# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The leases of cards on the session's other nodes.

A branch placed on another node holds cards of that node for as long as its agent lives, as a branch at home holds
cards of the toolbox's pool. Such a lease takes nothing from the home pool, so the cards tests run on are not fewer for
it. It is the session's own record of what it gave out: the cards come from the account of the node's cards
(:class:`~hyperloom.toolbox.node_cards.NodeCards`), and the blackboard is told of the grant and of its end as it is of
a lease at home, so the card time it holds counts where a session's GPU hours are counted. There the lease is named by
its node (``sandbox_id``), with how many cards it holds: the numbers of another node's cards mean nothing among this
host's.

Nothing here reads the node. A lease's cards go back to the account when it is released, whether or not what ran on
them has let go of them: the branch's sandbox ends its own processes before the lease is released.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from hyperloom.common.path_segment import fs_safe_id
from hyperloom.contracts.blackboard.records import LeaseStart
from hyperloom.contracts.toolbox import BranchLease, LeaseCharge, RejectionCode, RequestRejected
from hyperloom.sandbox.launch_line import TEMPLATE
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.toolbox.lease_ledger import LeaseLedger
from hyperloom.toolbox.node_cards import HOME, NodeCards, NodeLeftOut

__all__ = ["NodeBranchLease", "NodeLeases", "lease_of", "lease_record"]


@dataclass(frozen=True)
class NodeBranchLease(BranchLease):
    """A :class:`BranchLease` whose cards are another node's.

    ``node`` is the node's name. ``gpu_ids`` are the cards as that node numbers them, ``root`` is the lease's directory
    below the session's, which the node sees at the same path, and ``env`` is empty: the node's container has the
    image's own environment. ``remaining_cards`` is what tests can run on, which such a lease leaves as it was.
    """

    node: str


def lease_record(lease: BranchLease) -> dict[str, Any]:
    """What a branch keeps of its lease in a file, for its release and for a run after a crash: the lease's fields,
    and the node of one whose cards are another node's."""

    record: dict[str, Any] = {
        "lease_id": lease.lease_id,
        "branch_id": lease.branch_id,
        "gpu_ids": list(lease.gpu_ids),
        "root": str(lease.root),
        "env": dict(lease.env),
        "remaining_cards": lease.remaining_cards,
    }
    if isinstance(lease, NodeBranchLease):
        record["node"] = lease.node
    return record


def lease_of(record: Mapping[str, Any]) -> BranchLease:
    """The lease :func:`lease_record` wrote: a :class:`NodeBranchLease` when the record names a node, which is how a
    run after a crash finds the node its agent's sandbox is on."""

    fields = {**record, "gpu_ids": tuple(record["gpu_ids"]), "root": Path(record["root"])}
    return NodeBranchLease(**fields) if "node" in record else BranchLease(**fields)


class NodeLeases:
    """The leases on the cards of the session's other nodes, at most one per holder. ``account`` is where the cards
    are taken from and given back to, ``area`` the directory the leases' working directories are made in, each
    holder's in a directory of its own, and ``measurement_cards`` says how many cards tests can run on, for the lease
    to report. ``ledger`` records each grant and each end in the blackboard; the toolbox gives it its own. All state
    is guarded by one lock: a lease and its release may come from any task or thread."""

    def __init__(self, account: NodeCards, area: Path, measurement_cards: Callable[[], int]) -> None:
        self._account = account
        self._area = area
        self._measurement_cards = measurement_cards
        self._guard = threading.Lock()
        self._granted: dict[str, NodeBranchLease] = {}
        self._closed = False
        self.ledger = LeaseLedger()

    async def lease(self, holder: str, node: str, cards: int, *, charge: LeaseCharge) -> NodeBranchLease:
        """Hold ``cards`` cards of ``node`` and a working directory for ``holder``, the branch whose agent they are
        for. Nothing is waited for: the branch was placed there because the cards were free.

        Raises:
            RequestRejected: ``lease_exists`` when the holder holds a lease here, ``invalid_request`` for the home
                node, whose cards are the toolbox's, a node the session was not given, or one that was left out:
                a caller that waits for cards to come free must not wait for these.
            SandboxUnavailable: When the node has not the cards free, or the toolbox is closing.
            RequestRejected, SandboxUnavailable: When the blackboard did not record the grant; the cards go back.
        """

        if node == HOME:
            raise RequestRejected(
                "the home node's cards are leased from the toolbox's own pool", RejectionCode.INVALID_REQUEST
            )
        with self._guard:
            if self._closed:
                raise SandboxUnavailable("the toolbox is closing")
            if any(lease.branch_id == holder for lease in self._granted.values()):
                raise RequestRejected(f"{holder!r} already holds a lease", RejectionCode.LEASE_EXISTS)
            try:
                gpu_ids = self._account.take(node, cards)
            except (ValueError, NodeLeftOut) as error:
                raise RequestRejected(str(error), RejectionCode.INVALID_REQUEST) from None
            lease_id = f"lease-{uuid.uuid4().hex[:12]}"
            directory = self._area / fs_safe_id(holder) / lease_id
            lease = NodeBranchLease(
                lease_id, holder, gpu_ids, directory, MappingProxyType({}), self._measurement_cards(), node=node
            )
            self._granted[lease_id] = lease
        start = LeaseStart(
            lease_id=lease_id,
            holder=holder,
            branch_id=charge.branch,
            kind=charge.kind,
            cards=cards,
            started_at=self.ledger.clock(),
            tool=charge.tool,
            sandbox_id=f"{TEMPLATE}:{node}",
        )
        try:
            directory.mkdir(parents=True)
            await self.ledger.started(start)
        except BaseException:
            self._forget(lease_id)
            raise
        return lease

    def release(self, lease_id: str) -> bool:
        """Give a lease's cards back to its node's account and record its end; whether ``lease_id`` was a lease of
        another node's cards. One that is unknown here, or released already, changes nothing."""

        if not self._forget(lease_id):
            return False
        self.ledger.returned(lease_id)
        return True

    def granted(self) -> tuple[NodeBranchLease, ...]:
        """The leases that are out."""

        with self._guard:
            return tuple(self._granted.values())

    def close(self) -> None:
        """Release every lease and grant no more."""

        with self._guard:
            self._closed = True
            granted = tuple(self._granted)
        for lease_id in granted:
            self.release(lease_id)

    def _forget(self, lease_id: str) -> bool:
        with self._guard:
            lease = self._granted.pop(lease_id, None)
            if lease is None:
                return False
            self._account.give_back(lease.node, lease.gpu_ids)
        return True
