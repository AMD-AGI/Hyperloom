# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session asks of the backend it runs on, whichever that is: the agent CLI its specialists run, and where the
questions that take one reply each are sent."""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from hyperloom.agent_runtime.agent_backend import AgentLaunchSpec, Wiring
    from hyperloom.common.isolation.agent_isolation import AgentIsolation
    from hyperloom.specialist.agent_session import AgentCommand


#: The protocols a single question is asked over: Anthropic Messages, and OpenAI chat completions on the gateway the
#: process's environment configures.
MESSAGES, CHAT_COMPLETIONS = "messages", "chat_completions"
#: The directory this app's packages are imported from, and the variable that names a Python's other import paths.
PACKAGES = Path(__file__).resolve().parents[3]
IMPORT_PATH_ENV = "PYTHONPATH"


class BackendUnavailable(RuntimeError):
    """This machine cannot run a backend's CLI, or cannot reach its model; the message says what it lacks."""


@dataclass(frozen=True)
class SingleCall:
    """Where a backend sends the questions of a session that take one reply each (the judge's, the patch resolver's,
    the fix critic's and the playbook author's): the model they run on, the Anthropic-side variables the Messages
    request is made with, ``None`` for the process's own, and the protocol they are asked over."""

    model: str
    env: Mapping[str, str] | None = None
    protocol: str = MESSAGES


class AgentBackend(ABC):
    """One agent CLI a specialist can run, as the agent runner launches it and the session drives it. What is defined
    here is true of a CLI that is a program of its own, found on ``PATH``, that takes message after message, needs
    nothing added to its environment, logs in under any isolation, keeps nothing two live sessions could share, and
    prints its version when asked."""

    #: The name the backend is selected by and recorded by, which is also its program's.
    name: ClassVar[str]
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

    @abstractmethod
    def single_call(self, env: Mapping[str, str]) -> SingleCall:
        """Where a session of ``env`` sends its single questions; raises :class:`BackendUnavailable` when ``env``
        configures nothing the backend can tell will serve them."""

    def isolation(self, isolation: AgentIsolation, env: Mapping[str, str]) -> AgentIsolation:
        """How to isolate the CLI launched with ``env`` where launches are isolated as ``isolation``; raises
        :class:`~hyperloom.agent_runtime.agent_backend.AgentConfigError` when the CLI cannot run as it must."""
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


def other_imports(env: Mapping[str, str]) -> list[str]:
    """The directories ``env`` names for imports besides this app's packages."""
    return [entry for entry in env.get(IMPORT_PATH_ENV, "").split(os.pathsep) if entry and Path(entry) != PACKAGES]


def bridge_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` as a bridge is launched with it: this app's packages first among what its Python imports. A session's
    allowlisted environment does not say where they are, so a Python given ``env`` alone would run the copy it has
    installed, or none, where the app itself runs from a source tree."""
    return {**env, IMPORT_PATH_ENV: os.pathsep.join([str(PACKAGES), *other_imports(env)])}


class BridgeBackend(AgentBackend):
    """A backend whose runtime speaks no stream-json of its own: its CLI is a bridge module of this app
    (:mod:`~hyperloom.specialist.backends.bridge`), run on this Python."""

    #: The module the CLI runs as: ``python -m`` this.
    module: ClassVar[str]
    #: What a session's command line adds after the conversation's flags.
    session_flags: ClassVar[tuple[str, ...]] = ()

    def executable(self, env: Mapping[str, str]) -> str:
        """This Python, once :meth:`single_call` found that ``env`` configures a model the runtime can call."""
        self.single_call(env)
        return sys.executable

    def launch_env(self, env: Mapping[str, str]) -> dict[str, str]:
        return bridge_env(env)

    def session_argv(
        self, command: AgentCommand, role_file: Path, worktree: Path, *, session_id: str = "", resume_id: str = ""
    ) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        conversation = ("--resume", resume_id) if resume_id else ("--session-id", session_id) if session_id else ()
        role = ("--system-prompt-file", str(role_file))
        return (command.executable, "-m", self.module, *role, *model, *conversation, *self.session_flags)

    def onboard_argv(self, command: AgentCommand) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        return (command.executable, "-m", self.module, "--print", "--read-only", *model)


__all__ = [
    "CHAT_COMPLETIONS",
    "IMPORT_PATH_ENV",
    "MESSAGES",
    "PACKAGES",
    "AgentBackend",
    "BackendUnavailable",
    "BridgeBackend",
    "SingleCall",
    "bridge_env",
    "other_imports",
]
