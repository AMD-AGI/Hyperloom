# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a branch runs: the node its agent, its server and its cards are on.

A session runs on one node, the home node, and every test that judges a commit is measured there. A branch whose
agent serves on cards of its own (an autonomous branch) may run that agent on another node the session was given; its
supervision stays in the session's process. A specialist's branch holds no card of its own and is never placed.

The scheduler asks for a place before it issues a branch, so that a branch with nowhere to run takes its slot and
waits, admitted, without its start clock running, and starts once a node has room. The answer holds nothing: the cards
are taken when the branch's sandbox is leased, and a branch that loses them between the answer and the lease fails its
start as any branch whose start fails.

A branch on another node is ended there too. The stop of its specialist kills its agent through the agent's own
sandbox; the scheduler then asks the session's places itself to end whatever of the branch is left on that node
(:meth:`Places.end_on_node`), as it has this host's process registry kill what the branch left at home. That ask
needs no session of the branch, so it is made whether the specialist's stop succeeded, failed, or was never this
process's to make; an end that is not confirmed is a failed step of the stop, and is asked again as the session
stops.

A node where an agent could not be started is said to the places as well (:meth:`Places.could_not_start`), when the
runtime ran the start in the branch's sandbox there and it failed: what failed there for one agent fails for the
next, so the node takes no further branch. A start that failed before anything ran on the node says nothing of it.

:class:`Places` is what the scheduler asks, and the session's account of its nodes' cards is what answers.
:class:`HomeOnly` is the answer of a session on one node: always the home node, where a lease waits for its cards as it
always did, so such a session opens its branches exactly as before.
"""

from __future__ import annotations

from typing import Protocol

from hyperloom.contracts.lifecycle import HOME


class Places(Protocol):
    """Where an autonomous branch can start now, and the end of what a branch has on another node."""

    async def node_for_agent(self) -> str | None:
        """The node an agent's branch can start on now: :data:`HOME`, the name another node of the session was given
        under, or ``None`` when no node has free the cards an agent's lease takes. Asking holds nothing."""

    async def end_on_node(self, branch: str, node: str) -> None:
        """End every process ``branch`` has on ``node``, another node than the session's, by the marks of the
        branch's sandbox there. Returns once none is left, and raises when the node was not reached or something
        of the branch is still alive. It needs no session of the branch, so it also ends what a branch that
        another run of the session started left there, and may be asked again."""

    def could_not_start(self, node: str, why: str) -> None:
        """An agent placed on ``node``, another node than the session's, could not be started there, for ``why``,
        though its runtime ran the start in the node's sandbox: the node takes no further branch from now on. It
        raises nothing, and is never told of the session's own node."""


class HomeOnly:
    """The places of a leg that was given no other node."""

    async def node_for_agent(self) -> str:
        return HOME

    async def end_on_node(self, branch: str, node: str) -> None:
        """Raises: a branch on another node is one an earlier leg placed there, and this leg has no way to reach it."""

        raise RuntimeError(f"what {branch} ran on {node} is not known to have ended: this leg was not given that node")

    def could_not_start(self, node: str, why: str) -> None:
        """Nothing: a leg on one node places no agent on another."""


__all__ = ["HomeOnly", "Places"]
