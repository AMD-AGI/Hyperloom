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

A branch also reads there what the session reads at home outside that directory: the model, and what the gate's
client reads, which the branch's agent runs as its bench (:func:`bench_reads`). And its commands are given the
session's credentials by name alone. So each node is asked for both (:func:`branch_needs`), and the record says what
was asked, and what was not because it is not there at home either: a node refused later is then told from one that
was never asked.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

from hyperloom.common.path_segment import fs_safe_id
from hyperloom.rounds.suite.rounds import SuiteRoundRefused
from hyperloom.sandbox.launch_line import LaunchLineSandbox, NodeUnreached, held_on_node
from hyperloom.sandbox.node import node_name
from hyperloom.sandbox.socket import Sandbox, SandboxError, SandboxGone
from hyperloom.session.nodes import NODES_ENV, GivenNode, given_nodes
from hyperloom.session.peers import PeersUnavailable
from hyperloom.session.settings import Workload
from hyperloom.specialist.agent_sessions import SANDBOX_DIR, AgentSandboxes, NodeAgentSandboxes
from hyperloom.specialist.gate_client import read_gate_client
from hyperloom.specialist.model_sessions import SESSION_DIR
from hyperloom.specialist.remote_sandbox import end_marked, end_under, forwarded_env
from hyperloom_common.credential_names import LENT_CREDENTIAL_ENV_NAMES
from hyperloom_common.gpu_card import session_card
from hyperloom.toolbox.local_hosted import LocalHostedToolbox
from hyperloom.toolbox.node_cards import NodeCards
from hyperloom.toolbox.node_check import OTHER_NAME, NodeRequest, private_to, prove_node
from hyperloom.toolbox.toolbox import RealToolbox

__all__ = [
    "NODES_DIR",
    "NODES_RECORD",
    "BranchNeeds",
    "LegSession",
    "NodePlaces",
    "OtherNodes",
    "Reads",
    "agents_on_nodes",
    "bench_reads",
    "branch_needs",
    "join_other_nodes",
    "sweep_then_prove",
]

logger = logging.getLogger(__name__)

#: Where, below the toolbox's session directory, a leg's proof of its other nodes is kept.
NODES_DIR = "nodes"
#: The record of that proof: the home node, and each other node with its cards and what kept it out, if anything.
NODES_RECORD = "nodes.json"

#: How long what a branch has on a node is given to end before it is killed, when the scheduler ends it there: short
#: enough that a node which answers no call is found out, and left out, within what the scheduler waits for a stop
#: (:data:`~hyperloom.scheduling.branches.SPECIALIST_CALL_SECONDS`).
END_GRACE_SECONDS = 5.0
#: Paths a branch reads on its node as the session reads them at home, each after what it is.
Reads = tuple[tuple[str, str], ...]
#: The programs an agent's commands run by name, each after what it is: the interpreter an agent is installed and
#: run with, and the agent's CLI.
NODE_PROGRAMS = (("the session's python3", "python3"), ("the agent's CLI", "claude"))


@dataclass(frozen=True)
class OtherNodes:
    """The other nodes this leg was given. ``places`` holds those an agent's branch may be placed on and answers where
    the next one can start. ``lines`` holds the line that enters each one's container, a node no branch is placed on
    too, since an earlier leg may have left a branch there, and ``client_env`` the names of the variables that line's
    own client keeps, for the nodes whose file names some. A node that answers to another name has no line: what its
    line enters is not the node a branch was placed on."""

    places: NodeCards
    lines: Mapping[str, tuple[str, ...]]
    client_env: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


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
            _leave_out(self.cards, node, why)
            if isinstance(error, NodeUnreached):
                raise
            raise NodeUnreached(why) from error

    def could_not_start(self, node: str, why: str) -> None:
        """An agent placed on ``node`` could not be started there, for ``why``, though its runtime ran the start in
        the node's sandbox: no further branch is placed on the node in this leg, as on one whose launch line kept
        failing. What runs there keeps its cards, and the node is proved again when the next leg starts."""

        _leave_out(self.cards, node, why)


def _leave_out(cards: NodeCards, node: str, why: str) -> None:
    """Leave ``node`` out of the account ``cards`` for ``why``; a node it does not hold is only said in the log."""

    try:
        cards.leave_out(node, why)
    except ValueError:
        logger.warning("%s takes no branch in this leg: %s", node, why)


@dataclass(frozen=True)
class LegSession:
    """What a leg's other nodes are held to: the session's ``directory``, its toolbox's directory ``toolbox_dir``, the
    ``workload`` the session declares and the image ``image_digest`` it runs on. ``reads`` gives what an agent's bench
    reads besides (:func:`bench_reads`); it is asked only for a leg that has other nodes."""

    directory: Path
    toolbox_dir: Path
    workload: Workload
    image_digest: str
    reads: Callable[[], Reads] = tuple


def join_other_nodes(session: LegSession, toolbox: RealToolbox) -> OtherNodes | None:
    """The other nodes this process's environment gives this leg of ``session``, each proved against the session's
    image and what its workload declares (:func:`sweep_then_prove`), and the ones that passed joined to ``toolbox``;
    ``None`` for a leg that is given none. Where none passed, every branch runs at home as in such a leg. Blocks while
    the nodes answer, all at once.

    Raises:
        PeersUnavailable: The file of the nodes cannot be read as one, ``toolbox`` measures elsewhere than on this
            machine's cards, or another account can reach the session's directory.
    """

    home = node_name()
    try:
        nodes = given_nodes(os.environ, home)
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
    found = _proofs(session, home, nodes, branch_needs(session, os.environ))
    joined = [node for node in nodes if not found[node.name]]
    if not joined:
        logger.warning("none of the session's other nodes can take a branch: every branch runs on %s", home)
        places = NodeCards({}, session.workload.tp, lambda _cards: True)
    else:
        places = toolbox.attach_nodes({node.name: node.cards for node in joined}, session.workload.tp)
        logger.info(
            "an agent's branch may be placed on %s; every test stays on %s",
            ", ".join(f"{node.name} (cards {','.join(map(str, node.cards))})" for node in joined),
            home,
        )
    entered = [node for node in nodes if not any(said.startswith(OTHER_NAME) for said in found[node.name])]
    kept = {node.name: node.client_env for node in entered if node.client_env}
    return OtherNodes(places, {node.name: node.launch for node in entered}, kept)


def agents_on_nodes(
    session: LegSession, toolbox: RealToolbox, home: AgentSandboxes, branch_dir: Callable[[str], Path]
) -> tuple[AgentSandboxes, NodePlaces | None]:
    """The sandboxes of the session's agents, an agent placed on one of this leg's other nodes run there and any other
    as ``home`` runs it, and what the scheduler asks of those nodes; ``home`` and ``None`` for a leg on one node.
    ``branch_dir`` is where a branch keeps its files. Raises as :func:`join_other_nodes`."""

    others = join_other_nodes(session, toolbox)
    if others is None:
        return home, None
    on_gone = partial(_leave_out, others.places)
    agents = NodeAgentSandboxes(home, others.lines, on_gone=on_gone, client_env=others.client_env)
    return agents, NodePlaces(others.places, agents.handle, lambda b: branch_dir(b) / SESSION_DIR / SANDBOX_DIR)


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


@dataclass(frozen=True)
class BranchNeeds:
    """What a branch needs of a node beside the session's directory: ``reads``, the paths it reads there as the
    session reads them at home, each after what it is, and ``credentials``, the names of the credentials its commands
    are given by name. ``absent`` are the paths the session names that are not there at home, which no node is asked
    for. ``runs`` are the programs its commands run by name, at the paths this machine finds them."""

    reads: Reads = ()
    credentials: tuple[str, ...] = ()
    absent: Reads = ()
    runs: Reads = ()


def bench_reads(canonical: Path, toolbox_dir: Path, timeout_sec: float) -> Reads:
    """What the gate's client of the session reads, which an agent's bench runs on the agent's node: the client says
    it itself (:meth:`~hyperloom.specialist.gate_client.GateClient.reads`), read as the agents' sessions read it. None
    for a session whose client cannot be read, which is refused for that where its agents are built."""

    try:
        return read_gate_client(canonical, toolbox_dir, timeout_sec).reads()
    except SuiteRoundRefused:
        return ()


def branch_needs(session: LegSession, environ: Mapping[str, str]) -> BranchNeeds:
    """What a branch of ``session`` needs of another node, read from this machine: the model where it is a path here
    and what the session's bench reads, each asked only where it is there at home and kept as absent where it is
    not; and, by name, the credentials ``environ`` gives an agent's commands
    (:func:`~hyperloom.specialist.remote_sandbox.forwarded_env`) and those it holds that a measured server is lent
    (:data:`~hyperloom_common.credential_names.LENT_CREDENTIAL_ENV_NAMES`), which an agent's server on a node takes
    from the node's own environment; and the programs of :data:`NODE_PROGRAMS` where ``environ``'s ``PATH`` finds
    them, since a command on a node is given that ``PATH``."""

    model = session.workload.model
    places = (*((("the model", model),) if Path(model).is_absolute() else ()), *session.reads())
    here = tuple(read for read in places if Path(read[1]).exists())
    held = {name for name, value in forwarded_env(environ).items() if value and held_on_node(name, value)}
    lent = {name for name in LENT_CREDENTIAL_ENV_NAMES if environ.get(name)}
    found = ((what, shutil.which(name, path=environ.get("PATH", ""))) for what, name in NODE_PROGRAMS)
    runs = tuple((what, path) for what, path in found if path)
    return BranchNeeds(here, tuple(sorted(held | lent)), tuple(read for read in places if read not in here), runs)


def _proofs(session: LegSession, home: str, nodes: Sequence[GivenNode], needs: BranchNeeds) -> dict[str, list[str]]:
    """What keeps each of ``nodes`` from taking a branch of ``session``, by name, empty for one that may: every node
    is asked at once, for ``needs`` too, and the answers are kept in :data:`NODES_RECORD` and said in the log."""

    proofs = session.toolbox_dir / NODES_DIR
    proofs.mkdir(parents=True, exist_ok=True)
    workload = session.workload

    def proved(node: GivenNode) -> list[str]:
        probe = proofs / f"{fs_safe_id(node.name)}.probe"
        request = NodeRequest(
            node.name,
            node.cards,
            workload.framework,
            str(session.directory),
            str(probe),
            workload.declared,
            session_card(os.environ),
        )
        request = replace(request, reads=needs.reads, credentials=needs.credentials, runs=needs.runs)
        sandbox = LaunchLineSandbox(node.name, node.launch, client_env=node.client_env)
        return sweep_then_prove(sandbox, request, session.image_digest)

    with ThreadPoolExecutor(max_workers=len(nodes), thread_name_prefix="hl-prove-node") as pool:
        found = dict(zip((node.name for node in nodes), pool.map(proved, nodes)))
    record = {
        "home": home,
        "nodes": [{"name": node.name, "cards": list(node.cards), "problems": found[node.name]} for node in nodes],
        "asked": {
            "reads": [list(read) for read in needs.reads],
            "runs": [list(run) for run in needs.runs],
            "credentials": list(needs.credentials),
        },
        "not_asked": [list(read) for read in needs.absent],
    }
    (proofs / NODES_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for name, problems in found.items():
        if problems:
            logger.warning("no branch is placed on %s: %s", name, "; ".join(problems))
    return found
