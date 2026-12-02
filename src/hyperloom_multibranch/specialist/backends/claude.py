# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Claude CLI as the agent CLI a specialist runs.

A session's CLI reads stream-json user messages on its stdin and streams partial messages into its log, bypassing
permissions in its worktree. An onboarding run gets no MCP server and only the tools that read: the file tools and a few
shell commands that print. A third-party checkout is untrusted, so nothing the CLI runs may write or execute what the
checkout holds, nor read its settings, whose hooks would run its code.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom.orchestrator.specialists.agent_backend import AgentConfigError, Wiring
from hyperloom_common.fs_utils import write_text_nofollow
from hyperloom_common.llm.llm_config import AGENT_BACKEND_CLAUDE, provider_model_defaults, resolve_forge_llm_model
from hyperloom_multibranch.specialist.backends.base import AgentBackend, SingleCall

if TYPE_CHECKING:
    from hyperloom.common.agent_isolation import AgentIsolation
    from hyperloom.orchestrator.specialists.agent_runner import AgentLaunchSpec
    from hyperloom_multibranch.specialist.agent_session import AgentCommand

#: The config dir a launch that isolates it gives the CLI, in the task's workspace.
CONFIG_DIRNAME = ".claude-config"
_PLUGIN_ENV_PREFIXES = ("CLAUDE_CODE_PLUGIN", "CLAUDE_PLUGIN")

#: Where install.sh installs the Claude CLI, below the home (``ensure_claude_cli``). Only a shell that sourced the
#: kernel-agent env file has it on ``PATH``; a command line started from any other shell does not.
INSTALLED_CLI_DIR = os.path.join(".local", "bin")
#: The variables that set a Claude CLI's prompt-cache TTL: its own, and its subagents'.
PROMPT_CACHE_TTL_ENV = ("CLAUDE_CODE_PROMPT_CACHE_TTL", "CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL")
STREAM_JSON = "stream-json"
#: The built-in tools an onboarding run has at all; what Bash may run is :data:`ALLOWED_TOOLS`.
TOOLS = ("Read", "Glob", "Grep", "Bash")
#: Shell commands that only print. ``find`` (``-delete``, ``-exec``) and ``git log``/``git show`` (``--output``) are not
#: among them: an option of theirs writes or runs.
ALLOWED_TOOLS = (
    "Read",
    "Glob",
    "Grep",
    "Bash(ls:*)",
    "Bash(cat:*)",
    "Bash(head:*)",
    "Bash(tail:*)",
    "Bash(wc:*)",
    "Bash(git ls-files:*)",
)


def anthropic_single_call(env: Mapping[str, str]) -> SingleCall:
    """The Anthropic line as ``env`` configures it: ``CLAUDE_MODEL``, else the model the configured Anthropic endpoint
    serves, else the default Claude model, asked with the process's own credential."""
    return SingleCall(resolve_forge_llm_model(AGENT_BACKEND_CLAUDE, env={**env, **provider_model_defaults(env)}))


class Claude(AgentBackend):
    name = AGENT_BACKEND_CLAUDE
    prompt_cache_ttl_env = PROMPT_CACHE_TTL_ENV

    def installed_dir(self, env: Mapping[str, str]) -> str | None:
        """:data:`INSTALLED_CLI_DIR` under ``env``'s home; ``None`` without an absolute ``HOME``."""
        home = env.get("HOME", "")
        return os.path.join(home, INSTALLED_CLI_DIR) if os.path.isabs(home) else None

    def session_argv(
        self, command: AgentCommand, role_file: Path, worktree: Path, *, session_id: str = "", resume_id: str = ""
    ) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        conversation = ("--resume", resume_id) if resume_id else ("--session-id", session_id) if session_id else ()
        return (
            command.executable,
            "--print",
            "--input-format",
            STREAM_JSON,
            "--output-format",
            STREAM_JSON,
            "--verbose",
            "--include-partial-messages",
            "--permission-mode",
            "bypassPermissions",
            "--system-prompt-file",
            str(role_file),
            *model,
            "--add-dir",
            str(worktree),
            *conversation,
            *command.extra_args,
        )

    def onboard_argv(self, command: AgentCommand) -> tuple[str, ...]:
        model = ("--model", command.model) if command.model else ()
        return (
            command.executable,
            "--print",
            "--output-format",
            STREAM_JSON,
            "--verbose",
            *model,
            "--tools",
            ",".join(TOOLS),
            "--allowedTools",
            ",".join(ALLOWED_TOOLS),
            # Anything not allowed above is denied, never asked: nobody answers a prompt of a headless run.
            "--permission-mode",
            "dontAsk",
            # With no --mcp-config this loads no MCP server at all, not even the user's.
            "--strict-mcp-config",
            # No settings file is read, so no hook the checkout ships runs, and no wrapper can bypass the permissions.
            "--restricted",
            "--no-session-persistence",
        )

    def single_call(self, env: Mapping[str, str]) -> SingleCall:
        return anthropic_single_call(env)

    def isolation(self, isolation: AgentIsolation, env: Mapping[str, str]) -> AgentIsolation:
        """Unconfined where a sandbox could not log the CLI in and need not be used, refused where it must be
        (:func:`~hyperloom.orchestrator.specialists.launch_env.claude_login_isolation`)."""
        from hyperloom.orchestrator.specialists.agent_cli_config import SpecialistAgentUnavailableError
        from hyperloom.orchestrator.specialists.launch_env import claude_login_isolation

        try:
            return claude_login_isolation(isolation, env)
        except SpecialistAgentUnavailableError as exc:
            raise AgentConfigError(str(exc)) from exc

    def private_dir(self, spec: AgentLaunchSpec) -> Path | None:
        """The config dir of a launch that isolates it."""
        from hyperloom.orchestrator.specialists.agent_runner import ISOLATED

        return spec.workspace / CONFIG_DIRNAME if spec.claude_config_dir == ISOLATED else None

    def wire(self, wiring: Wiring) -> None:
        """Name the MCP config, drop the operator's plugin variables, and point the CLI at its isolated config dir,
        which enables no plugin."""
        wiring.name_mcp_config()
        env = wiring.env
        for name in [key for key in env if key.startswith(_PLUGIN_ENV_PREFIXES)]:
            del env[name]
        config_dir = self.private_dir(wiring.spec)
        if config_dir is not None:
            config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            settings = config_dir / "settings.json"
            if not settings.exists():
                write_text_nofollow(config_dir, (settings.name,), json.dumps({"enabledPlugins": {}}) + "\n")
            env["CLAUDE_CONFIG_DIR"] = str(config_dir)

    def config_dir_mode(self, spec: AgentLaunchSpec) -> str | None:
        return spec.claude_config_dir


__all__ = [
    "ALLOWED_TOOLS",
    "CONFIG_DIRNAME",
    "Claude",
    "INSTALLED_CLI_DIR",
    "PROMPT_CACHE_TTL_ENV",
    "TOOLS",
    "anthropic_single_call",
]
