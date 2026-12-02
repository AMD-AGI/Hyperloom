# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The DeepSeek Harness as the agent CLI a specialist runs: how a session launches its bridge
(:mod:`~hyperloom_multibranch.specialist.backends.dsh_cli`), which reads and writes what a Claude CLI does.

The bridge is a module of this app run by this Python, whose harness SDK ships the runtime, so it is launched on
:func:`bridge_env`. The harness works in the directory it is started in, which the socket makes the worktree. An
onboarding run is the bridge's one shot in the composition whose only tools read files, with no shell at all and no
instructions or skills taken from the checkout, on a home of the run's own that is removed with it.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom_common.llm.deepseek_session import MAX_TOKENS_ENV, DeepSeekSessionUnavailableError, gateway_env
from hyperloom_common.llm.llm_config import AGENT_BACKEND_DEEPSEEK
from hyperloom_multibranch.specialist.backends.base import AgentBackend, BackendUnavailable

if TYPE_CHECKING:
    from hyperloom_multibranch.specialist.agent_session import AgentCommand

#: The module a session runs as its CLI: ``python -m`` this.
MODULE = "hyperloom_multibranch.specialist.backends.dsh_cli"
#: The variable that names the runtime's home, which the launcher sets: the conversation's log is kept there.
HOME_ENV = "DSH_HOME"
#: The directory this app's packages are imported from, and the variable that names such directories to a Python.
PACKAGES = Path(__file__).resolve().parents[3]
IMPORT_PATH_ENV = "PYTHONPATH"
#: The variable a session tells a Claude CLI its prompt-cache TTL in, which the bridge keeps its prompt cached by.
CACHE_TTL_ENV = "CLAUDE_CODE_PROMPT_CACHE_TTL"


def other_imports(env: Mapping[str, str]) -> list[str]:
    """The directories ``env`` names for imports besides this app's packages."""
    return [entry for entry in env.get(IMPORT_PATH_ENV, "").split(os.pathsep) if entry and Path(entry) != PACKAGES]


def bridge_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` as the bridge is launched with it: this app's packages first among what its Python imports. A session's
    allowlisted environment does not say where they are, so a Python given ``env`` alone would run the copy it has
    installed, or none, where the app itself runs from a source tree."""
    return {**env, IMPORT_PATH_ENV: os.pathsep.join([str(PACKAGES), *other_imports(env)])}


class DeepSeekHarness(AgentBackend):
    name = AGENT_BACKEND_DEEPSEEK
    #: The cap on the output tokens of the harness's model calls: its runtime starts below the bridge.
    operator_env = (MAX_TOKENS_ENV,)
    prompt_cache_ttl_env = (CACHE_TTL_ENV,)

    def executable(self, env: Mapping[str, str]) -> str:
        """The Python the specialists run the bridge on: this one. Raises :class:`BackendUnavailable` when ``env``
        configures no gateway the harness can call."""
        try:
            gateway_env(env)
        except DeepSeekSessionUnavailableError as exc:
            raise BackendUnavailable(f"the DeepSeek Harness the specialists run cannot reach a model: {exc}") from exc
        return sys.executable

    def launch_env(self, env: Mapping[str, str]) -> dict[str, str]:
        return bridge_env(env)

    def session_argv(
        self, command: AgentCommand, role_file: Path, worktree: Path, *, session_id: str = "", resume_id: str = ""
    ) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        conversation = ("--resume", resume_id) if resume_id else ("--session-id", session_id) if session_id else ()
        role = ("--system-prompt-file", str(role_file))
        return (command.executable, "-m", MODULE, *role, *model, *conversation, *command.extra_args)

    def onboard_argv(self, command: AgentCommand) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        return (command.executable, "-m", MODULE, "--print", "--read-only", *model)

    @contextlib.contextmanager
    def onboard_home(self, log: Path) -> Iterator[Mapping[str, str]]:
        """The run's home is beside ``log``, so the conversation the runtime keeps there does not persist."""
        home = log.with_suffix(".dsh")
        try:
            yield {HOME_ENV: str(home)}
        finally:
            shutil.rmtree(home, ignore_errors=True)


__all__ = [
    "CACHE_TTL_ENV",
    "DeepSeekHarness",
    "HOME_ENV",
    "IMPORT_PATH_ENV",
    "MODULE",
    "PACKAGES",
    "bridge_env",
    "other_imports",
]
