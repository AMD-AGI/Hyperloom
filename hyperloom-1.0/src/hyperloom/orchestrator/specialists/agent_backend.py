# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A launch as the AI work socket is asked for it, and what the socket asks of the agent CLI the launch runs,
whichever backend that is.

The socket isolates, launches and supervises a CLI. What one CLI needs on its command line, in its environment and in
its workspace is its backend's to say, so the socket decides nothing by a backend's name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

if TYPE_CHECKING:
    from hyperloom.common.agent_isolation import AgentIsolation

MCP_CONFIG_FLAG = "--mcp-config"

#: Environment variable that carries a specialist's MCP bearer token when its endpoint names no other.
DEFAULT_MCP_TOKEN_ENV = "HYPERLOOM_SPECIALIST_MCP_TOKEN"

ISOLATED = "isolated"

#: Refreshes a session's liveness; safe to call from any thread, a no-op once the session is over.
Beat = Callable[[], None]

#: Receives the session's ``beat`` at launch. The MCP service calls it periodically while a call made with
#: that session's token is in flight, so ``poll`` does not judge a session lost while it waits on the call. The reap loop
#: does not read the beat. An error it raises fails the launch, once the CLI it started is ended.
HeartbeatSink = Callable[[Beat], None]


class AgentConfigError(ValueError):
    """The launch spec cannot be turned into a safe session."""


@dataclass(frozen=True)
class McpEndpoint:
    name: str
    """Server name in the CLI configuration."""
    url: str
    """MCP service address."""
    token_env: str = DEFAULT_MCP_TOKEN_ENV
    """Environment variable holding the bearer token; the token itself lives only there."""


@dataclass(frozen=True)
class AgentLaunchSpec:
    task_id: str
    workspace: Path
    """Holds prompt.md (stdin), system_prompt.md, worktree/, and the per-session CLI config."""
    argv: tuple[str, ...]
    env: Mapping[str, str]
    cwd: Path
    gpus: int
    deadline_unix: float
    """Absolute wall-clock end of the session."""
    done_paths: tuple[Path, ...]
    heartbeat_path: Path
    backend: LaunchBackend
    """The agent CLI ``argv`` runs: what it needs wired before it starts, and how it is recorded."""
    mcp_servers: tuple[McpEndpoint, ...] = ()
    claude_config_dir: Literal["isolated", "inherit"] = ISOLATED
    heartbeat_sink: HeartbeatSink | None = None
    """Called once at launch with the session's ``beat`` function; an error it raises fails the launch."""
    stdin_open: bool = False
    """Keep the CLI's stdin open after prompt.md, so
    :meth:`~hyperloom.orchestrator.specialists.agent_runner.LocalAgentRunner.send` reaches the same session later; the
    CLI ends once :meth:`~hyperloom.orchestrator.specialists.agent_runner.LocalAgentRunner.close_stdin` closes it."""
    readable: tuple[Path, ...] = ()
    """Paths the CLI reads besides its toolchain (references, a model, a lease area): bound read-only when it runs in
    a bubblewrap sandbox; nothing changes in another tier."""
    git_admin: Path | None = None
    """The admin directory of ``cwd`` when that is a linked worktree, as the repository it was added from records it
    (:func:`~hyperloom_common.git_safety.recorded_admin_dir`): a bubblewrap sandbox shows that repository read-only,
    and no git metadata without it."""


@dataclass
class Wiring:
    """One launch as its backend wires it: the environment and the command line its CLI starts with, both changed in
    place, the MCP config written for the launch (``None`` when it names no server) and how the CLI is isolated."""

    spec: AgentLaunchSpec
    env: dict[str, str]
    argv: list[str]
    mcp_json: Path | None
    isolation: AgentIsolation

    def name_mcp_config(self) -> None:
        """Name the MCP config on the command line of a CLI that reads ``--mcp-config``."""
        if self.mcp_json is not None:
            if MCP_CONFIG_FLAG in self.argv:
                raise AgentConfigError("argv already carries --mcp-config; pass the servers through spec.mcp_servers")
            self.argv.extend([MCP_CONFIG_FLAG, str(self.mcp_json)])


class LaunchBackend(ABC):
    """One agent CLI the socket can launch. What is defined here is true of a CLI that logs in under any isolation,
    keeps nothing two live sessions could share, and prints its version when asked."""

    #: The name the backend is recorded by.
    name: ClassVar[str]

    def isolation(self, isolation: AgentIsolation, env: Mapping[str, str]) -> AgentIsolation:
        """How to isolate the CLI launched with ``env`` where launches are isolated as ``isolation``; raises
        :class:`AgentConfigError` when the CLI cannot run as it must."""
        return isolation

    def private_dir(self, spec: AgentLaunchSpec) -> Path | None:
        """The directory the launch gives its CLI that no other live session may use; ``None`` when it gives none."""
        return None

    @abstractmethod
    def wire(self, wiring: Wiring) -> None:
        """Add what the CLI needs to ``wiring.env`` and ``wiring.argv``, and write what it reads in the workspace."""

    def version(self, probe: Callable[[], str]) -> str:
        """The CLI's version, which ``probe`` reads from the launch's program; ``""`` when it cannot be told."""
        return probe()

    def config_dir_mode(self, spec: AgentLaunchSpec) -> str | None:
        """How the launch treats the CLI's config dir, for the runtime record; ``None`` for a CLI given no choice."""
        return None


__all__ = [
    "DEFAULT_MCP_TOKEN_ENV",
    "ISOLATED",
    "MCP_CONFIG_FLAG",
    "AgentConfigError",
    "AgentLaunchSpec",
    "Beat",
    "HeartbeatSink",
    "LaunchBackend",
    "McpEndpoint",
    "Wiring",
]
