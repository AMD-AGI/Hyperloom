# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Codex as the agent CLI a specialist runs: its app-server, driven through the Codex SDK by the bridge
:mod:`~hyperloom_multibranch.specialist.backends.codex_cli`, which keeps one thread across turns and reads and writes
what a Claude CLI does. Onboarding runs the bridge's read-only one-shot on a home of the run's own. A session's single
questions are asked on the same model over the gateway's chat completions."""

from __future__ import annotations

import contextlib
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom.orchestrator.specialists.launch_env import CODEX_BYPASS_FLAG
from hyperloom_common.llm.llm_config import AGENT_BACKEND_CODEX, resolve_forge_llm_model
from hyperloom_common.llm.reasoning_effort import REASONING_EFFORT_ENV
from hyperloom_multibranch.specialist.backends.base import (
    CHAT_COMPLETIONS,
    AgentBackend,
    BackendUnavailable,
    SingleCall,
)
from hyperloom_multibranch.specialist.backends.dsh import bridge_env

if TYPE_CHECKING:
    from hyperloom.orchestrator.specialists.agent_backend import Wiring
    from hyperloom_multibranch.specialist.agent_session import AgentCommand

#: The module a session runs as its CLI: ``python -m`` this.
MODULE = "hyperloom_multibranch.specialist.backends.codex_cli"
#: The variable that names Codex's home, where it keeps its threads and finds its MCP servers.
HOME_ENV = "CODEX_HOME"
#: The home a launch gives the CLI, in the task's workspace, and the suffix of an onboarding run's beside its log.
HOME_DIRNAME = ".codex"


class Codex(AgentBackend):
    name = AGENT_BACKEND_CODEX
    #: The effort the bridge runs the thread at.
    operator_env = (REASONING_EFFORT_ENV,)

    def executable(self, env: Mapping[str, str]) -> str:
        """The Python the specialists run the bridge on: this one, whose Codex SDK ships the app-server. Raises
        :class:`BackendUnavailable` when the SDK is not installed or ``env`` configures no gateway Codex can call."""
        from hyperloom.common.codex_session import CodexSessionUnavailableError, load_codex_sdk

        try:
            load_codex_sdk()
        except CodexSessionUnavailableError as exc:
            raise BackendUnavailable(f"the Codex the specialists run cannot start: {exc}") from exc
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
        # The bridge works in the directory it is started in, which the socket makes the worktree.
        return (command.executable, "-m", MODULE, *role, *model, *conversation, CODEX_BYPASS_FLAG, *command.extra_args)

    def onboard_argv(self, command: AgentCommand) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        return (command.executable, "-m", MODULE, "--print", "--read-only", *model)

    @contextlib.contextmanager
    def onboard_home(self, log: Path) -> Iterator[Mapping[str, str]]:
        """The run's home is beside ``log``, so the thread Codex keeps there does not persist; Codex refuses a home
        that does not exist."""
        home = log.with_suffix(HOME_DIRNAME)
        try:
            home.mkdir(mode=0o700)
            yield {HOME_ENV: str(home)}
        finally:
            shutil.rmtree(home, ignore_errors=True)

    def single_call(self, env: Mapping[str, str]) -> SingleCall:
        """The specialists' model, over the chat completions of the gateway Codex calls, so a codex session needs the
        OpenAI side alone. Raises :class:`BackendUnavailable` when ``env`` configures no such gateway."""
        from hyperloom.common.codex_session import CodexSessionUnavailableError, resolve_codex_provider_config

        try:
            resolve_codex_provider_config(env=dict(env))
        except CodexSessionUnavailableError as exc:
            raise BackendUnavailable(f"the Codex the specialists run cannot reach a model: {exc}") from exc
        model = resolve_forge_llm_model(self.name, env=env)
        return SingleCall(model, protocol=CHAT_COMPLETIONS)

    def wire(self, wiring: Wiring) -> None:
        """Give the CLI a home private to the task, as the dispatcher does, with the MCP servers as tables of its
        config, and turn its own sandbox off where the launch's isolation is one."""
        from hyperloom.orchestrator.specialists.agent_runner import wire_codex_mcp
        from hyperloom.orchestrator.specialists.launch_env import codex_sandbox_off, without_codex_sandbox

        wiring.env[HOME_ENV] = str(wiring.spec.workspace / HOME_DIRNAME)
        if wiring.mcp_json is not None:
            wire_codex_mcp(wiring.spec, wiring.env, wiring.mcp_json)
        if codex_sandbox_off(wiring.isolation):
            wiring.argv[:] = without_codex_sandbox(wiring.argv)

    def version(self, probe: Callable[[], str]) -> str:
        """The installed SDK's: the launch's program is the Python that runs the bridge, and the app-server it starts
        is the SDK's."""
        from hyperloom.common.codex_session import codex_sdk_version

        return codex_sdk_version()


__all__ = ["HOME_ENV", "MODULE", "Codex"]
