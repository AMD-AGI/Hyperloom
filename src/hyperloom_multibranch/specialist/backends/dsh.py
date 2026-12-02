# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configure the DeepSeek Harness specialist bridge and its one-shot onboarding mode."""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom_common.llm.deepseek_session import (
    CONTEXT_WINDOW_ENV,
    MAX_TOKENS_ENV,
    DeepSeekSessionUnavailableError,
    messages_env,
)
from hyperloom_common.llm.llm_config import AGENT_BACKEND_DEEPSEEK, resolve_forge_llm_model
from hyperloom_multibranch.specialist.backends.base import AgentBackend, BackendUnavailable, SingleCall

if TYPE_CHECKING:
    from hyperloom.orchestrator.specialists.agent_backend import Wiring
    from hyperloom_multibranch.specialist.agent_session import AgentCommand

MODULE = "hyperloom_multibranch.specialist.backends.dsh_cli"
HOME_ENV = "DSH_HOME"
PACKAGES = Path(__file__).resolve().parents[3]
IMPORT_PATH_ENV = "PYTHONPATH"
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
    #: The cap on the output tokens of the harness's model calls and the model's context window: its runtime starts
    #: below the bridge.
    operator_env = (MAX_TOKENS_ENV, CONTEXT_WINDOW_ENV)
    prompt_cache_ttl_env = (CACHE_TTL_ENV,)

    def executable(self, env: Mapping[str, str]) -> str:
        """The Python the specialists run the bridge on: this one. Raises :class:`BackendUnavailable` when ``env``
        configures no gateway the harness can call."""
        self.single_call(env)
        return sys.executable

    def single_call(self, env: Mapping[str, str]) -> SingleCall:
        """The harness's model on the gateway its runtime calls, over the protocol the runtime speaks to it, so a
        session on the harness needs the harness's configuration alone. Raises :class:`BackendUnavailable` when
        ``env`` configures no gateway."""
        try:
            return SingleCall(resolve_forge_llm_model(self.name, env=env), messages_env(env))
        except DeepSeekSessionUnavailableError as exc:
            raise BackendUnavailable(f"the DeepSeek Harness the specialists run cannot reach a model: {exc}") from exc

    def wire(self, wiring: Wiring) -> None:
        """Name the task's private harness home, where the runtime keeps the conversation a later launch resumes, and
        hand the bridge the MCP config, which it turns into rows of the runtime's own configuration."""
        from hyperloom.orchestrator.specialists.dsh_launch import dsh_home

        wiring.env[HOME_ENV] = str(dsh_home(wiring.spec.workspace))
        wiring.name_mcp_config()

    def version(self, probe: Callable[[], str]) -> str:
        """The installed SDK's: the launch's program is the Python that runs the bridge, and the runtime it boots is
        the SDK's."""
        from hyperloom.orchestrator.specialists.dsh_launch import dsh_sdk_version

        return dsh_sdk_version()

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
