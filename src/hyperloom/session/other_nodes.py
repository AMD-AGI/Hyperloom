# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The other nodes of a leg of a session: read, proved, and joined to the session's toolbox.

A leg that is given other nodes (:mod:`hyperloom.session.nodes`) may run an agent's branch on one of them, with every
test still on this machine's cards. Before its first branch is issued the leg proves each node once
(:mod:`hyperloom.toolbox.node_check`): a branch whose place refuses it is withdrawn for good, so a node that cannot
serve is found here, said in the log and in the record this module writes, and left out. The nodes that pass join the
toolbox's account of cards (:meth:`~hyperloom.toolbox.local_hosted.LocalHostedToolbox.attach_nodes`), which then
answers where the next agent's branch can start.

A node executes scripts the session writes below its directory, so a session with other nodes must be in a directory
no other account can reach; one that is not is refused before any node is asked.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from hyperloom.common.path_segment import fs_safe_id
from hyperloom.sandbox.launch_line import LaunchLineSandbox, NodeUnreached
from hyperloom.sandbox.node import node_name
from hyperloom.sandbox.socket import Sandbox, SandboxError, SandboxGone
from hyperloom.session.nodes import NODES_ENV, GivenNode, given_nodes
from hyperloom.session.peers import PeersUnavailable
from hyperloom.session.settings import Workload
from hyperloom.specialist.remote_sandbox import end_marked, end_under
from hyperloom.toolbox.local_hosted import LocalHostedToolbox
from hyperloom.toolbox.node_cards import NodeCards
from hyperloom.toolbox.node_check import NodeRequest, private_to, prove_node
from hyperloom.toolbox.toolbox import RealToolbox

__all__ = [
    "END_GRACE_SECONDS",
    "NODES_DIR",
    "NODES_RECORD",
    "LegSession",
    "NodePlaces",
    "OtherNodes",
    "join_other_nodes",
]

logger = logging.getLogger(__name__)

#: Where, below the toolbox's session directory, a leg's proof of its other nodes is kept.
NODES_DIR = "nodes"
#: The record of that proof: the home node, and each other node with its cards and what kept it out, if anything.
NODES_RECORD = "nodes.json"

#: How long what a branch has on a node is given to end before it is killed, when the scheduler ends it there.
END_GRACE_SECONDS = 10.0

#: Asks one node for its facts and holds them to the session's: :func:`sweep_then_prove`.
Prove = Callable[[Sandbox, NodeRequest, str], list[str]]


@dataclass(frozen=True)
class OtherNodes:
    """The nodes of this leg an agent's branch may be placed on: ``places`` answers where the next one can start, and
    ``lines`` holds the line that enters each node's container."""

    places: NodeCards
    lines: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class NodePlaces:
    """What the scheduler asks of a leg that has other nodes: where the next agent's branch can start, which the
    account ``cards`` answers, and to end what a branch has on a node. ``handle`` gives the one handle on a node's
    container and ``root_of`` the root of a branch's sandbox, so the branch's id is all that is needed: what a branch
    of another process left is ended the same way."""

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
            try:
                self.cards.leave_out(node, why)
            except ValueError:
                logger.warning("%s is no node of this leg's account: %s", node, why)
            if isinstance(error, NodeUnreached):
                raise
            raise NodeUnreached(why) from error


@dataclass(frozen=True)
class LegSession:
    """What a leg's other nodes are held to: the session's ``directory``, its toolbox's directory ``toolbox_dir``, the
    ``workload`` the session declares and the image ``image_digest`` it runs on."""

    directory: Path
    toolbox_dir: Path
    workload: Workload
    image_digest: str


def join_other_nodes(
    session: LegSession,
    toolbox: RealToolbox,
    *,
    environ: Mapping[str, str] | None = None,
    prove: Prove | None = None,
) -> OtherNodes | None:
    """The other nodes ``environ`` (this process's, unless given) gives this leg of ``session``, each proved against
    the session's image and what its workload declares, and the ones that passed joined to ``toolbox``; ``None`` for a
    leg that is given none, or none that passed, whose branches all run at home as before. Blocks while the nodes
    answer, all at once.

    Raises:
        PeersUnavailable: The file of the nodes cannot be read as one, ``toolbox`` measures elsewhere than on this
            machine's cards, or another account can reach the session's directory.
    """

    home = node_name()
    try:
        nodes = given_nodes(os.environ if environ is None else environ, home)
    except ValueError as error:
        raise PeersUnavailable(f"the session's other nodes cannot be read: {error}") from error
    if not nodes:
        return None
    if not isinstance(toolbox, LocalHostedToolbox):
        raise PeersUnavailable(
            f"{NODES_ENV} names other nodes, which are only for a session whose tests run on this machine's cards;"
            " this session's tests run elsewhere"
        )
    if not private_to(session.directory, os.getuid()):
        raise PeersUnavailable(
            f"a session with other nodes must be in a directory no other account can reach, since the nodes execute"
            f" what it writes there: make {session.directory}, or a directory above it, this account's alone (mode 700)"
        )
    found = _proofs(session, home, nodes, prove or sweep_then_prove)
    joined = [node for node in nodes if not found[node.name]]
    if not joined:
        logger.warning("none of the session's other nodes can take a branch: every branch runs on %s", home)
        return None
    places = toolbox.attach_nodes({node.name: node.cards for node in joined}, session.workload.tp)
    logger.info(
        "an agent's branch may be placed on %s; every test stays on %s",
        ", ".join(f"{node.name} (cards {','.join(map(str, node.cards))})" for node in joined),
        home,
    )
    return OtherNodes(places, {node.name: node.launch for node in joined})


def sweep_then_prove(sandbox: Sandbox, request: NodeRequest, image_digest: str) -> list[str]:
    """What keeps the node behind ``sandbox`` from taking a branch (:func:`~hyperloom.toolbox.node_check.prove_node`),
    asked once what an earlier leg of the session left there is ended: no process of this leg started it and none of
    its stops reaches it, and a card it still held would keep the node out for that alone."""

    try:
        left = end_under(sandbox, Path(request.directory))
    except SandboxError as error:
        return [f"it was not reached: {error}"]
    if left:
        logger.warning("%d process(es) an earlier leg of the session left on %s were ended", left, request.node)
    return prove_node(sandbox, request, image_digest)


def _proofs(session: LegSession, home: str, nodes: Sequence[GivenNode], prove: Prove) -> dict[str, list[str]]:
    """What keeps each of ``nodes`` from taking a branch of ``session``, by name, empty for one that may: every node
    is asked at once, and the answers are kept in :data:`NODES_RECORD` and said in the log."""

    proofs = session.toolbox_dir / NODES_DIR
    proofs.mkdir(parents=True, exist_ok=True)
    workload = session.workload

    def proved(node: GivenNode) -> list[str]:
        probe = proofs / f"{fs_safe_id(node.name)}.probe"
        request = NodeRequest(
            node.name, node.cards, workload.framework, str(session.directory), str(probe), workload.declared
        )
        return prove(LaunchLineSandbox(node.name, node.launch), request, session.image_digest)

    with ThreadPoolExecutor(max_workers=len(nodes), thread_name_prefix="hl-prove-node") as pool:
        found = dict(zip((node.name for node in nodes), pool.map(proved, nodes)))
    record = {
        "home": home,
        "nodes": [{"name": node.name, "cards": list(node.cards), "problems": found[node.name]} for node in nodes],
    }
    (proofs / NODES_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for name, problems in found.items():
        if problems:
            logger.warning("no branch is placed on %s: %s", name, "; ".join(problems))
    return found
