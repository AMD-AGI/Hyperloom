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

:class:`Places` is what the scheduler asks, and the session's account of its nodes' cards is what answers.
:class:`HomeOnly` is the answer of a session on one node: always the home node, where a lease waits for its cards as it
always did, so such a session opens its branches exactly as before.
"""

from __future__ import annotations

from typing import Protocol

#: The node the session itself runs on, as a roster entry's and a branch task's ``node`` name it.
HOME = ""


class Places(Protocol):
    """Where an autonomous branch can start now."""

    async def node_for_agent(self) -> str | None:
        """The node an agent's branch can start on now: :data:`HOME`, the name another node of the session was given
        under, or ``None`` when no node has free the cards an agent's lease takes. Asking holds nothing."""


class HomeOnly:
    """The places of a session on one node."""

    async def node_for_agent(self) -> str:
        return HOME


__all__ = ["HOME", "HomeOnly", "Places"]
