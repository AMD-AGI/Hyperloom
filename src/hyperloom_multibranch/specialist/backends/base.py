# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session asks of the agent CLI its specialists run, whichever backend that is."""

from __future__ import annotations

import contextlib
import shutil
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from hyperloom_multibranch.specialist.agent_session import AgentCommand


class BackendUnavailable(RuntimeError):
    """This machine cannot run a backend's CLI; the message says what it lacks."""


class AgentBackend(ABC):
    """One agent CLI a specialist can run. What is defined here is true of a CLI that is a program of its own, found
    on ``PATH``, that takes message after message and needs nothing added to its environment."""

    #: The name ``INFERENCE_OPTIMIZER_AGENT_BACKEND`` selects the backend by, which is also its program's.
    name: ClassVar[str]
    #: Whether one CLI takes message after message on its stdin.
    interactive: ClassVar[bool] = True
    #: The operator's variables that reach the CLI besides the allowlisted ones.
    operator_env: ClassVar[tuple[str, ...]] = ()
    #: The variables the CLI reads its prompt-cache TTL from.
    prompt_cache_ttl_env: ClassVar[tuple[str, ...]] = ()

    def installed_dir(self, env: Mapping[str, str]) -> str | None:
        """The directory an installer puts the CLI in that ``env``'s ``PATH`` may lack; ``None`` when there is none."""
        return None

    def executable(self, env: Mapping[str, str]) -> str:
        """The program the specialists run, found on ``env``'s ``PATH``, else in :meth:`installed_dir`; raises
        :class:`BackendUnavailable` when this machine cannot run it."""
        installed = self.installed_dir(env)
        found = shutil.which(self.name, path=env.get("PATH"))
        if found is None and installed is not None:
            found = shutil.which(self.name, path=installed)
        if found is None:
            where = f" nor in {installed}" if installed else ""
            raise BackendUnavailable(f"the {self.name} CLI the specialists run is not on PATH{where}")
        return found

    def launch_env(self, env: Mapping[str, str]) -> dict[str, str]:
        """``env`` as the CLI is launched with it."""
        return dict(env)

    @abstractmethod
    def session_argv(
        self, command: AgentCommand, role_file: Path, worktree: Path, *, session_id: str = "", resume_id: str = ""
    ) -> tuple[str, ...]:
        """The command line of a specialist's session; the socket adds the MCP configuration. A CLI that keeps
        conversations starts the conversation ``session_id``, or goes on with ``resume_id``."""

    def onboard_argv(self, command: AgentCommand) -> tuple[str, ...]:
        """The command line of one headless, read-only run over an untrusted checkout; the prompt goes on stdin.
        Raises ValueError for a CLI that has no such run."""
        raise ValueError(f"onboarding needs a headless run that only reads, which {command.backend} has none of")

    @contextlib.contextmanager
    def onboard_home(self, log: Path) -> Iterator[Mapping[str, str]]:
        """The variables that give the onboarding run streaming to ``log`` a home of its own, removed once the run
        ended; none for a CLI that is told to keep nothing."""
        yield {}


__all__ = ["AgentBackend", "BackendUnavailable"]
