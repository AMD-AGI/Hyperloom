# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the AI work socket asks of the agent CLI a launch runs, whichever backend that is.

The socket isolates, launches and supervises a CLI. What one CLI needs on its command line, in its environment and in
its workspace is its backend's to say, so the socket names no backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from hyperloom.common.agent_isolation import AgentIsolation

    from .agent_runner import AgentLaunchSpec

MCP_CONFIG_FLAG = "--mcp-config"


class AgentConfigError(ValueError):
    """The launch spec cannot be turned into a safe session."""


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


__all__ = ["MCP_CONFIG_FLAG", "AgentConfigError", "LaunchBackend", "Wiring"]
