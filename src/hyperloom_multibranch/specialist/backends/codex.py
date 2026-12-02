# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``codex exec`` as the agent CLI a specialist runs: it reads one prompt and ends, keeps no conversation a session
names, and has no read-only headless run to onboard with."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom_common.llm.llm_config import AGENT_BACKEND_CODEX
from hyperloom_multibranch.specialist.backends.base import AgentBackend, SingleCall
from hyperloom_multibranch.specialist.backends.claude import anthropic_single_call

if TYPE_CHECKING:
    from hyperloom.orchestrator.specialists.agent_backend import Wiring
    from hyperloom_multibranch.specialist.agent_session import AgentCommand

#: The home a launch gives the CLI, in the task's workspace.
HOME_DIRNAME = ".codex"


class Codex(AgentBackend):
    name = AGENT_BACKEND_CODEX
    interactive = False

    def session_argv(
        self, command: AgentCommand, role_file: Path, worktree: Path, *, session_id: str = "", resume_id: str = ""
    ) -> tuple[str, ...]:
        model = ("-m", command.model) if command.model else ()
        return (
            command.executable,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--dangerously-bypass-approvals-and-sandbox",
            "-C",
            str(worktree),
            *model,
            *command.extra_args,
            "-",
        )

    def single_call(self, env: Mapping[str, str]) -> SingleCall:
        """A codex session asks its single questions on the Anthropic line: ``codex exec`` takes none."""
        return anthropic_single_call(env)

    def wire(self, wiring: Wiring) -> None:
        """Give the CLI a home private to the task, as the dispatcher does, with the MCP servers as tables of its
        config, and turn its own sandbox off where the launch's isolation is one."""
        from hyperloom.orchestrator.specialists.agent_runner import wire_codex_mcp
        from hyperloom.orchestrator.specialists.launch_env import codex_sandbox_off, without_codex_sandbox

        wiring.env["CODEX_HOME"] = str(wiring.spec.workspace / HOME_DIRNAME)
        if wiring.mcp_json is not None:
            wire_codex_mcp(wiring.spec, wiring.env, wiring.mcp_json)
        if codex_sandbox_off(wiring.isolation):
            wiring.argv[:] = without_codex_sandbox(wiring.argv)


__all__ = ["Codex"]
