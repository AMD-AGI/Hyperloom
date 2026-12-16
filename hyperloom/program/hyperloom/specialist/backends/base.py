# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session asks of the backend it runs on, whichever that is: the agent CLI its specialists run, and where the
questions that take one reply each are sent; and a launch as the agent runner is asked for it.

The runner isolates, launches and supervises a CLI. What one CLI needs on its command line, in its environment and in
its workspace is its backend's to say, so the runner decides nothing by a backend's name."""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol

from hyperloom_common.checkout import import_roots

if TYPE_CHECKING:
    from hyperloom.common.isolation.agent_isolation import AgentIsolation


#: The protocols a single question is asked over: Anthropic Messages, and OpenAI chat completions on the gateway the
#: process's environment configures.
MESSAGES, CHAT_COMPLETIONS = "messages", "chat_completions"
#: The directory this package is imported from; every directory the app's packages are imported from, that one
#: first; and the variable that names a Python's other import paths.
PACKAGES = Path(__file__).resolve().parents[3]
IMPORT_ROOTS = import_roots(Path(__file__).resolve().parents[2])
IMPORT_PATH_ENV = "PYTHONPATH"


MCP_CONFIG_FLAG = "--mcp-config"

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
    token_env: str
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
    backend: AgentBackend
    """The agent CLI ``argv`` runs: what it needs wired before it starts, and how it is recorded."""
    mcp_servers: tuple[McpEndpoint, ...] = ()
    claude_config_dir: Literal["isolated", "inherit"] = ISOLATED
    heartbeat_sink: HeartbeatSink | None = None
    """Called once at launch with the session's ``beat`` function; an error it raises fails the launch."""
    stdin_open: bool = False
    """Keep the CLI's stdin open after prompt.md, so
    :meth:`~hyperloom.specialist.launch.agent_runner.LocalAgentRunner.send` reaches the same session later; the
    CLI ends once :meth:`~hyperloom.specialist.launch.agent_runner.LocalAgentRunner.close_stdin` closes it."""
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


class CliCommand(Protocol):
    """What a backend reads of the :class:`~hyperloom.specialist.agent_session.AgentCommand` it builds a command line
    for. That class picks its backend from :data:`~hyperloom.specialist.backends.BACKENDS`, so it sits above every
    backend and no backend imports it."""

    @property
    def backend(self) -> str: ...

    @property
    def executable(self) -> str: ...

    @property
    def model(self) -> str: ...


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
        self, command: CliCommand, role_file: Path, worktree: Path, *, session_id: str = "", resume_id: str = ""
    ) -> tuple[str, ...]:
        """The command line of a specialist's session; the socket adds the MCP configuration. A CLI that keeps
        conversations starts the conversation ``session_id``, or goes on with ``resume_id``."""

    def onboard_argv(self, command: CliCommand) -> tuple[str, ...]:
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


def other_imports(env: Mapping[str, str]) -> list[str]:
    """The directories ``env`` names for imports besides this app's packages."""
    entries = env.get(IMPORT_PATH_ENV, "").split(os.pathsep)
    return [entry for entry in entries if entry and Path(entry) not in IMPORT_ROOTS]


def bridge_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` as a bridge is launched with it: this app's packages first among what its Python imports. A session's
    allowlisted environment does not say where they are, so a Python given ``env`` alone would run the copy it has
    installed, or none, where the app itself runs from a source tree."""
    return {**env, IMPORT_PATH_ENV: os.pathsep.join([*map(str, IMPORT_ROOTS), *other_imports(env)])}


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
        self, command: CliCommand, role_file: Path, worktree: Path, *, session_id: str = "", resume_id: str = ""
    ) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        conversation = ("--resume", resume_id) if resume_id else ("--session-id", session_id) if session_id else ()
        role = ("--system-prompt-file", str(role_file))
        return (command.executable, "-m", self.module, *role, *model, *conversation, *self.session_flags)

    def onboard_argv(self, command: CliCommand) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        return (command.executable, "-m", self.module, "--print", "--read-only", *model)


__all__ = [
    "CHAT_COMPLETIONS",
    "IMPORT_PATH_ENV",
    "IMPORT_ROOTS",
    "ISOLATED",
    "MCP_CONFIG_FLAG",
    "MESSAGES",
    "PACKAGES",
    "AgentBackend",
    "AgentConfigError",
    "AgentLaunchSpec",
    "BackendUnavailable",
    "Beat",
    "BridgeBackend",
    "CliCommand",
    "HeartbeatSink",
    "McpEndpoint",
    "SingleCall",
    "Wiring",
    "bridge_env",
    "other_imports",
]
