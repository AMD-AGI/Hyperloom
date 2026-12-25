# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How a session's launches on this host are isolated, as the path that makes each one makes it.

A session's manifest and report say how its agents ran, so each kind is read from the path that launches it, never
from a chooser that path does not call:

- a specialist is started by the agent runner as
  :func:`~hyperloom.specialist.launch.launch_env.resolve_launch_isolation` chooses, the function the runner
  calls: as an account, under bubblewrap, unconfined, or not at all where it must be isolated and cannot be;
- an agent or dev sandbox on this host (:class:`~hyperloom.specialist.agent_sandbox.LocalAgentSandbox`)
  runs its commands under bubblewrap where :func:`~hyperloom.common.isolation.agent_isolation.choose_sandbox_isolation`, the
  function its factory calls, gives it, else unconfined;
- a test measured on this host's cards runs in a sandbox the local toolbox's provider makes, which names no account
  for it and confines it by the runner's plan: under bubblewrap where
  :func:`~hyperloom.common.isolation.agent_isolation.choose_test_isolation` gives it, else unconfined;
- the agent of a branch placed on another node of the session runs in that node's container
  (:class:`~hyperloom.specialist.remote_sandbox.RemoteAgentSandbox`), which nothing confines it further in.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from dataclasses import dataclass

from hyperloom.common.isolation.agent_isolation import (
    ACCOUNT,
    BWRAP,
    NONE,
    REFUSED,
    AccountIsolation,
    BwrapIsolation,
    IsolationRefused,
    NoIsolation,
    choose_sandbox_isolation,
    choose_test_isolation,
    isolation_required,
)
from hyperloom.common.env_safety import RunAsError
from hyperloom.specialist.launch.launch_env import resolve_launch_isolation

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LaunchIsolation:
    """How a session's ``specialists``, its agent and dev ``sandboxes`` and its ``tests`` are launched: each
    :data:`~hyperloom.common.isolation.agent_isolation.BWRAP`, :data:`~hyperloom.common.isolation.agent_isolation.NONE` (unconfined) or
    :data:`~hyperloom.common.isolation.agent_isolation.REFUSED`, specialists also
    :data:`~hyperloom.common.isolation.agent_isolation.ACCOUNT`; ``required`` whether a
    launch must be isolated here; ``reasons`` why a launch on this host is not isolated. ``nodes`` are the session's
    other nodes, where an agent runs unconfined in the node's container whatever ``sandboxes`` says of this host."""

    specialists: str
    sandboxes: str
    tests: str
    required: bool
    reasons: tuple[str, ...]
    nodes: tuple[str, ...] = ()

    def kinds(self, how: str) -> tuple[str, ...]:
        """The kinds launched ``how``, as people name them."""
        kinds = (("specialists", self.specialists), ("agent and dev sandboxes", self.sandboxes), ("tests", self.tests))
        return tuple(name for name, launched in kinds if launched == how)

    def problems(self) -> str:
        """What runs unconfined on this host and what would be refused, and why; empty when nothing does."""
        unconfined, refused = self.kinds(NONE), self.kinds(REFUSED)
        said = [f"{' and '.join(unconfined)} run unconfined on this host"] if unconfined else []
        said += [f"{' and '.join(refused)} will be refused"] if refused else []
        here = [f"{'; '.join(said)} ({'; '.join(self.reasons)})"] if said else []
        there = [f"agents on {', '.join(self.nodes)} run unconfined in the node's container"] if self.nodes else []
        return "; ".join(here + there)

    def to_document(self) -> dict[str, object]:
        """The record as a JSON document, in the manifest and in the report; ``nodes`` only where there are any."""
        document = {**dataclasses.asdict(self), "reasons": list(self.reasons), "nodes": list(self.nodes)}
        if not self.nodes:
            del document["nodes"]
        return document

    def line(self) -> str:
        """The record as one line, for a session report."""
        text = f"agent isolation: specialists {self.specialists}, sandboxes {self.sandboxes}, tests {self.tests}"
        text += f", agents on {', '.join(self.nodes)} {NONE}" if self.nodes else ""
        return text + (": " + "; ".join(self.reasons) if self.reasons else "")


def launch_isolation(nodes: tuple[str, ...] = ()) -> LaunchIsolation:
    """How this process launches a session's agents and tests on this host's cards, and its agents on ``nodes``, the
    session's other nodes; never raises."""

    specialists, why = _specialist_isolation()
    where, here = _local_tier(choose_sandbox_isolation)
    tests, test_why = _local_tier(choose_test_isolation)
    reasons = tuple(dict.fromkeys((*why, *here, *test_why)))
    return LaunchIsolation(specialists, where, tests, isolation_required(), reasons, nodes)


def _specialist_isolation() -> tuple[str, tuple[str, ...]]:
    """How the agent runner launches a specialist now, and why it is not isolated."""

    try:
        found = resolve_launch_isolation()
    except IsolationRefused as refused:
        return REFUSED, refused.reasons
    except RunAsError as refused:
        return REFUSED, (str(refused),)
    if isinstance(found, AccountIsolation):
        return ACCOUNT, ()
    return (BWRAP, ()) if isinstance(found, BwrapIsolation) else (NONE, found.reasons)


def _local_tier(choose: Callable[[], BwrapIsolation | NoIsolation]) -> tuple[str, tuple[str, ...]]:
    """How a sandbox or test on this host is launched now, as ``choose`` gives it, and why it is not isolated. This is
    the tier: a test sandbox whose own paths bubblewrap cannot bind safely
    (:meth:`~hyperloom.sandbox.confined.SandboxConfiner.confine`) runs as before even where this says :data:`BWRAP`,
    which its own WARNING says."""

    found = choose()
    return (BWRAP, ()) if isinstance(found, BwrapIsolation) else (NONE, found.reasons)


def announce_launch_isolation(isolation: LaunchIsolation) -> None:
    """Say how a session launches its agents, once at its start: one WARNING when some run unconfined, on this host or
    on another node, or would be refused, naming which and why, else one INFO line."""

    problems = isolation.problems()
    if not problems:
        log.info("%s", isolation.line())
        return
    exposed = (
        ": they can read this account's files and credentials, as before"
        if isolation.kinds(NONE) or isolation.nodes
        else ""
    )
    log.warning("%s%s", problems, exposed)


__all__ = [
    "LaunchIsolation",
    "announce_launch_isolation",
    "launch_isolation",
]
