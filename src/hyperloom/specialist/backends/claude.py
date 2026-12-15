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

from hyperloom_common.env import is_truthy
from hyperloom_common.fs_utils import write_text_nofollow
from hyperloom_common.llm.llm_config import AGENT_BACKEND_CLAUDE, has_anthropic_credential, resolve_forge_llm_model
from hyperloom.common.isolation.agent_isolation import BwrapIsolation, NoIsolation, isolation_required
from hyperloom.specialist.backends.base import (
    ISOLATED,
    AgentBackend,
    AgentConfigError,
    AgentLaunchSpec,
    SingleCall,
    Wiring,
)
from hyperloom.specialist.backends.cli_config import SpecialistAgentUnavailableError

if TYPE_CHECKING:
    from hyperloom.common.isolation.agent_isolation import AgentIsolation
    from hyperloom.specialist.agent_session import AgentCommand

#: The variable naming the directory a Claude CLI keeps its state in, transcripts included, and that directory in its
#: home when the variable names none.
CONFIG_ENV = "CLAUDE_CONFIG_DIR"
STATE_DIRNAME = ".claude"
#: The config dir a launch that isolates it gives the CLI, in the task's workspace.
CONFIG_DIRNAME = ".claude-config"
_PLUGIN_ENV_PREFIXES = ("CLAUDE_CODE_PLUGIN", "CLAUDE_PLUGIN")

#: Where install.sh installs the Claude CLI, below the home (``ensure_claude_cli``). Only a shell that sourced the
#: kernel-agent env file has it on ``PATH``; a command line started from any other shell does not.
INSTALLED_CLI_DIR = os.path.join(".local", "bin")
#: The variables that set a Claude CLI's prompt-cache TTL: its own, and its subagents'.
PROMPT_CACHE_TTL_ENV = ("CLAUDE_CODE_PROMPT_CACHE_TTL", "CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL")
STREAM_JSON = "stream-json"
#: The variable that has a claude CLI log in to Bedrock.
BEDROCK_ENV = "CLAUDE_CODE_USE_BEDROCK"
_BEDROCK_KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
#: The files a Bedrock-backed claude CLI may take its AWS credentials from; bound read-only, never masked.
BEDROCK_FILE_VARIABLES = ("AWS_SHARED_CREDENTIALS_FILE", "AWS_CONFIG_FILE")
_CLAUDE_LOGIN_FILE = (
    "the agent's bubblewrap sandbox cannot show it its login file without showing that file to the agent"
)
_CLAUDE_LOGIN_GIVEN = (
    "give it ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or CLAUDE_CODE_OAUTH_TOKEN (`claude setup-token` prints one), or "
    "CLAUDE_CODE_USE_BEDROCK=1 with AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or with AWS_SHARED_CREDENTIALS_FILE or "
    "AWS_CONFIG_FILE naming a file, which the sandbox then reads"
)
#: Why a claude CLI with no login in its environment runs unconfined where its launch need not be isolated.
CLAUDE_LOGIN_UNCONFINED = (
    f"a claude CLI with no login in its environment runs unconfined: {_CLAUDE_LOGIN_FILE}; {_CLAUDE_LOGIN_GIVEN}, "
    "to run it confined"
)
#: Why a claude CLI with no login in its environment is refused where its launch must be isolated.
CLAUDE_LOGIN_REFUSAL = (
    f"a claude CLI with no login in its environment cannot run here, where it must be isolated: {_CLAUDE_LOGIN_FILE}; "
    f"{_CLAUDE_LOGIN_GIVEN}"
)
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
    return SingleCall(resolve_forge_llm_model(AGENT_BACKEND_CLAUDE, env=env))


def bedrock_files(env: Mapping[str, str]) -> tuple[Path, ...]:
    """The AWS files a Bedrock-backed claude CLI takes its credentials from, as ``env`` names them (absolute and
    present); none unless ``CLAUDE_CODE_USE_BEDROCK`` is on. A sandbox binds them read-only and does not mask them."""
    if not is_truthy(env.get(BEDROCK_ENV)):
        return ()
    named = (env.get(name, "") for name in BEDROCK_FILE_VARIABLES)
    return tuple(Path(value) for value in named if os.path.isabs(value) and os.path.isfile(value))


def claude_login_isolation(isolation: AgentIsolation, env: Mapping[str, str]) -> AgentIsolation:
    """How to isolate a claude CLI launched with ``env`` where ``isolation`` was chosen: as chosen, unless that is a
    bubblewrap sandbox and the CLI has no login it can read there. Its own login file (under the app's home or
    ``CLAUDE_CONFIG_DIR``) is not bound, and binding it would show it to the agent; a token in ``env`` logs it in, and
    so does Bedrock with its keys in ``env`` or a credentials file ``env`` names (:func:`bedrock_files`). Without one,
    a launch that must be isolated (a hosted run, or ``HYPERLOOM_SPECIALIST_USER`` set) is refused, and any other
    runs unconfined, as on a host without bubblewrap (:data:`CLAUDE_LOGIN_UNCONFINED`), which :func:`~hyperloom.specialist.launch.launch_env.prepare_launch`
    says and counts for the session report.

    Raises:
        SpecialistAgentUnavailableError: :data:`CLAUDE_LOGIN_REFUSAL`.
    """
    if not isinstance(isolation, BwrapIsolation) or has_anthropic_credential(env):
        return isolation
    if is_truthy(env.get(BEDROCK_ENV)) and (all(env.get(name) for name in _BEDROCK_KEYS) or bedrock_files(env)):
        return isolation
    if isolation_required():
        raise SpecialistAgentUnavailableError(CLAUDE_LOGIN_REFUSAL)
    return NoIsolation((CLAUDE_LOGIN_UNCONFINED,))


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
        (:func:`claude_login_isolation`)."""
        try:
            return claude_login_isolation(isolation, env)
        except SpecialistAgentUnavailableError as exc:
            raise AgentConfigError(str(exc)) from exc

    def private_dir(self, spec: AgentLaunchSpec) -> Path | None:
        """The config dir of a launch that isolates it."""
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
            env[CONFIG_ENV] = str(config_dir)

    def config_dir_mode(self, spec: AgentLaunchSpec) -> str | None:
        return spec.claude_config_dir


__all__ = [
    "ALLOWED_TOOLS",
    "BEDROCK_ENV",
    "BEDROCK_FILE_VARIABLES",
    "CLAUDE_LOGIN_REFUSAL",
    "CLAUDE_LOGIN_UNCONFINED",
    "CONFIG_DIRNAME",
    "CONFIG_ENV",
    "Claude",
    "INSTALLED_CLI_DIR",
    "PROMPT_CACHE_TTL_ENV",
    "STATE_DIRNAME",
    "TOOLS",
    "anthropic_single_call",
    "bedrock_files",
    "claude_login_isolation",
]
