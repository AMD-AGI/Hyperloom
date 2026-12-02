# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``codex exec`` as the agent CLI a specialist runs: it reads one prompt and ends, keeps no conversation a session
names, and has no read-only headless run to onboard with."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom_common.llm.llm_config import AGENT_BACKEND_CODEX
from hyperloom_multibranch.specialist.backends.base import AgentBackend

if TYPE_CHECKING:
    from hyperloom_multibranch.specialist.agent_session import AgentCommand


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


__all__ = ["Codex"]
