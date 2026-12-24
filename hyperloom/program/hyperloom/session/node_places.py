# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the scheduler asks of the other nodes of a leg (:class:`~hyperloom.scheduling.placement.Places`): where the next
agent's branch can start, and the end of what a branch has on a node."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hyperloom.sandbox.launch_line import NodeUnreached
from hyperloom.sandbox.socket import Sandbox, SandboxGone
from hyperloom.specialist.remote_sandbox import end_marked
from hyperloom.toolbox.node_cards import NodeCards

__all__ = ["END_GRACE_SECONDS", "NodePlaces", "leave_out_of"]

logger = logging.getLogger(__name__)

#: How long what a branch has on a node is given to end before it is killed, when the scheduler ends it there: short
#: enough that a node which answers no call is found out, and left out, within what the scheduler waits for a stop
#: (:data:`~hyperloom.scheduling.branches.SPECIALIST_CALL_SECONDS`).
END_GRACE_SECONDS = 5.0


@dataclass(frozen=True)
class NodePlaces:
    """What the scheduler asks of a leg that has other nodes: where the next agent's branch can start, which the
    account ``cards`` answers, and to end what a branch has on a node. ``handle`` gives the one handle on a node's
    container and ``root_of`` the root of a branch's sandbox, so the branch's id is all that is needed: what a branch
    of another process left is ended the same way. It is also told of a node where an agent could not be started."""

    cards: NodeCards
    handle: Callable[[str], Sandbox]
    root_of: Callable[[str], Path]

    async def node_for_agent(self) -> str | None:
        """The node an agent's branch can start on now (:meth:`~hyperloom.toolbox.node_cards.NodeCards.node_for_agent`)."""

        return await self.cards.node_for_agent()

    async def end_on_node(self, branch: str, node: str) -> None:
        """End every process ``branch``'s sandbox left on ``node`` and return once none is left; safe to call again.

        Raises:
            NodeUnreached: When the node was not reached, something of the sandbox is still alive, or this leg was not
                given the node. The node is then left out of the account: nothing more is placed where what ran is
                not known to have ended.
        """

        try:
            await end_marked(self.handle(node), self.root_of(branch), grace=END_GRACE_SECONDS)
        except (NodeUnreached, SandboxGone) as error:
            why = f"what {branch} ran there is not known to have ended: {error}"
            leave_out_of(self.cards, node, why)
            if isinstance(error, NodeUnreached):
                raise
            raise NodeUnreached(why) from error

    def could_not_start(self, node: str, why: str) -> None:
        """An agent placed on ``node`` could not be started there, for ``why``, though its runtime ran the start in
        the node's sandbox: no further branch is placed on the node in this leg, as on one whose launch line kept
        failing. What runs there keeps its cards, and the node is proved again when the next leg starts."""

        leave_out_of(self.cards, node, why)


def leave_out_of(cards: NodeCards, node: str, why: str) -> None:
    """Leave ``node`` out of the account ``cards`` for ``why``; a node it does not hold is only said in the log."""

    try:
        cards.leave_out(node, why)
    except ValueError:
        logger.warning("%s takes no branch in this leg: %s", node, why)
