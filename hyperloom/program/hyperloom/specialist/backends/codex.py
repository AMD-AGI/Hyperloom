# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Codex as the agent CLI a specialist runs: its app-server, driven through the Codex SDK by the bridge
:mod:`~hyperloom.specialist.backends.codex_cli`, which keeps one thread across turns and reads and writes
what a Claude CLI does. Onboarding runs the bridge's read-only one-shot on a home of the run's own. A session's single
questions are asked on the same model over the gateway's chat completions."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom_common.llm.llm_config import AGENT_BACKEND_CODEX, resolve_forge_llm_model
from hyperloom_common.llm.reasoning_effort import REASONING_EFFORT_ENV
from hyperloom_common.fs_utils import read_text_nofollow, write_text_nofollow
from hyperloom_common.llm.codex_provider import PRIVATE_HEADER_ENV_PREFIX, toml_string
from hyperloom_common.visible_devices import GPU_MASK_ENV_NAMES
from hyperloom.common.env_safety import AGENT_CLI_ENV_NAMES, AGENT_CLI_HOST_ENV_NAMES, AGENT_CLI_SECRET_ENV_NAMES
from hyperloom.specialist.backends.base import (
    CHAT_COMPLETIONS,
    AgentConfigError,
    AgentLaunchSpec,
    BackendUnavailable,
    BridgeBackend,
    SingleCall,
)
from hyperloom.specialist.backends.cli_config import (
    McpServer,
    SpecialistAgentUnavailableError,
    _private_mcp_env_name,
    _resolve_env_references,
    load_mcp_servers,
)

if TYPE_CHECKING:
    from hyperloom.specialist.backends.base import Wiring

#: The module a session runs as its CLI: ``python -m`` this.
MODULE = "hyperloom.specialist.backends.codex_cli"
#: The variable that names Codex's home, where it keeps its threads and finds its MCP servers.
HOME_ENV = "CODEX_HOME"
#: The home a launch gives the CLI, in the task's workspace, and the suffix of an onboarding run's beside its log.
HOME_DIRNAME = ".codex"
#: The flag a launch passes the bridge to say its thread runs with no approval asked and no sandbox of Codex's own.
CODEX_BYPASS_FLAG = "--dangerously-bypass-approvals-and-sandbox"
#: The lines around the MCP tables a launch writes into the home's ``config.toml``, so a relaunch replaces them.
_MCP_BLOCK_BEGIN = "# >>> hyperloom agent_runner mcp"
_MCP_BLOCK_END = "# <<< hyperloom agent_runner mcp"

_CODEX_MCP_SERVER_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_CODEX_MCP_ENV_PREFIX = "HYPERLOOM_CODEX_MCP_ENV_"
_CODEX_MCP_RESERVED_ENV_NAMES: frozenset[str] = frozenset(
    {
        *AGENT_CLI_ENV_NAMES,
        *AGENT_CLI_HOST_ENV_NAMES,
        *AGENT_CLI_SECRET_ENV_NAMES,
        # Every mask spelling, not the three canonical ones: the reason a mask
        # is reserved is that setting it re-pins the specialist's cards, and a
        # guard that names only the modern spellings is bypassed by the legacy
        # ones it honours just as well.
        *GPU_MASK_ENV_NAMES,
        "API_TIMEOUT_MS",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        HOME_ENV,
        "DISABLE_AUTOUPDATER",
        "IS_SANDBOX",
    }
)


def _codex_stdio_env_value(
    name: str,
    key: str,
    raw_value: str,
    *,
    source: Mapping[str, str],
    protected_env_names: frozenset[str],
) -> str:
    """Resolve one stdio MCP server env value, refusing a key reserved for specialist or provider control."""
    if (
        key in _CODEX_MCP_RESERVED_ENV_NAMES
        or key in protected_env_names
        or key.startswith((PRIVATE_HEADER_ENV_PREFIX, _CODEX_MCP_ENV_PREFIX))
    ):
        raise SpecialistAgentUnavailableError(
            f"Codex MCP server {name!r} env key {key!r} is reserved for specialist control or provider configuration"
        )
    return _resolve_env_references(
        raw_value,
        source=source,
        context=f"Codex MCP server {name!r} env {key!r}",
    )


def codex_mcp_config(
    config_path: str | None,
    *,
    source: Mapping[str, str],
    child_env: Mapping[str, str],
    protected_env_names: frozenset[str],
) -> tuple[list[str], dict[str, str]]:
    """Render the MCP servers of a Claude-style config as secret-free Codex TOML lines.

    Stdio environment values and HTTP header values are copied into the child
    environment. The generated TOML contains only their variable names through
    Codex's verified ``env_vars`` and ``env_http_headers`` fields.
    """
    lines: list[str] = []
    env_additions: dict[str, str] = {}
    header_index = 0
    for server in load_mcp_servers(config_path):
        name = server.name
        if not _CODEX_MCP_SERVER_NAME_RE.fullmatch(name):
            raise SpecialistAgentUnavailableError(
                f"Codex MCP server name {name!r} is not translatable; "
                "use a letter followed by letters, digits, '_' or '-'"
            )
        lines.append(f"[mcp_servers.{name}]")
        if server.is_http:
            server_lines, header_index = _codex_http_server_lines(
                server,
                header_index,
                source=source,
                env_additions=env_additions,
                protected_env_names=protected_env_names,
            )
        else:
            server_lines = _codex_stdio_server_lines(
                server,
                source=source,
                child_env=child_env,
                env_additions=env_additions,
                protected_env_names=protected_env_names,
            )
        lines.extend(server_lines)
        lines.append("")
    return lines, env_additions


def _codex_http_server_lines(
    server: McpServer,
    header_index: int,
    *,
    source: Mapping[str, str],
    env_additions: dict[str, str],
    protected_env_names: frozenset[str],
) -> tuple[list[str], int]:
    """Render one HTTP MCP server body, moving its header values into ``env_additions``; return the next index."""
    name = server.name
    lines = [f"url = {toml_string(server.url)}"]
    header_rows: list[tuple[str, str]] = []
    for header, raw_value in server.headers:
        value = _resolve_env_references(
            raw_value,
            source=source,
            context=f"Codex MCP server {name!r} header {header!r}",
        )
        env_name = _private_mcp_env_name(
            header_index,
            source=source,
            additions=env_additions,
            protected_env_names=protected_env_names,
            prefix=_CODEX_MCP_ENV_PREFIX,
        )
        header_index += 1
        env_additions[env_name] = value
        header_rows.append((header, env_name))
    if header_rows:
        lines.extend(["", f"[mcp_servers.{name}.env_http_headers]"])
        lines.extend(f"{toml_string(header)} = {toml_string(env_name)}" for header, env_name in header_rows)
    return lines, header_index


def _codex_stdio_server_lines(
    server: McpServer,
    *,
    source: Mapping[str, str],
    child_env: Mapping[str, str],
    env_additions: dict[str, str],
    protected_env_names: frozenset[str],
) -> list[str]:
    """Render one stdio MCP server body, moving its env values into ``env_additions``."""
    name = server.name
    env_names: list[str] = []
    for key, raw_value in server.env:
        resolved_value = _codex_stdio_env_value(
            name, key, raw_value, source=source, protected_env_names=protected_env_names
        )
        existing_value = env_additions.get(key, child_env.get(key))
        if existing_value is not None and existing_value != resolved_value:
            raise SpecialistAgentUnavailableError(
                f"Codex MCP server {name!r} env key {key!r} collides with an existing child environment value"
            )
        if existing_value is None:
            env_additions[key] = resolved_value
        env_names.append(key)
    lines = [f"command = {toml_string(server.command)}"]
    lines.append(f"args = {json.dumps(list(server.args), ensure_ascii=False)}")
    if env_names:
        lines.append(f"env_vars = {json.dumps(env_names)}")
    return lines


def write_private_codex_config(
    *,
    codex_home: Path,
    developer_instructions: str,
    mcp_lines: list[str],
) -> Path:
    """Write task-local Codex configuration with private filesystem modes."""
    codex_home.mkdir(parents=True, mode=0o700, exist_ok=True)
    # A previous run's account could own, or have replaced with a link, what is here.
    dir_fd = os.open(codex_home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchmod(dir_fd, 0o700)
    finally:
        os.close(dir_fd)
    config_path = codex_home / "config.toml"
    lines: list[str] = []
    if developer_instructions:
        lines.extend(
            [
                f"developer_instructions = {toml_string(developer_instructions)}",
                "",
            ]
        )
    lines.extend(mcp_lines)
    temporary = write_text_nofollow(
        codex_home, (config_path.with_suffix(".toml.tmp").name,), "\n".join(lines).rstrip() + "\n", mode=0o600
    )
    os.replace(temporary, config_path)
    config_path.chmod(0o600)
    return config_path


def _strip_mcp_block(text: str) -> str:
    """Remove a block a launch wrote on an earlier launch, so a relaunch does not duplicate tables."""
    out: list[str] = []
    skipping = False
    for line in text.splitlines():
        if line.strip() == _MCP_BLOCK_BEGIN:
            skipping = True
        elif line.strip() == _MCP_BLOCK_END:
            skipping = False
        elif not skipping:
            out.append(line)
    return "\n".join(out)


def wire_codex_mcp(spec: AgentLaunchSpec, env: dict[str, str], mcp_json: Path) -> None:
    """Append the ``[mcp_servers.*]`` tables to the task's private Codex home and add the private header variables."""
    lines, additions = codex_mcp_config(
        str(mcp_json), source=dict(env), child_env=dict(env), protected_env_names=frozenset()
    )
    codex_home = Path(env[HOME_ENV])
    config = codex_home / "config.toml"
    existing = _strip_mcp_block(read_text_nofollow(config)) if config.exists() else ""
    for endpoint in spec.mcp_servers:
        if re.search(rf"^\[mcp_servers\.{re.escape(endpoint.name)}[.\]]", existing, re.MULTILINE):
            raise AgentConfigError(f"Codex config already defines MCP server {endpoint.name!r}")
    block = [_MCP_BLOCK_BEGIN, *lines, _MCP_BLOCK_END]
    write_private_codex_config(
        codex_home=codex_home,
        developer_instructions="",
        mcp_lines=[*existing.splitlines(), "", *block],
    )
    env.update(additions)


class Codex(BridgeBackend):
    name = AGENT_BACKEND_CODEX
    module = MODULE
    # The bridge works in the directory it is started in, which the socket makes the worktree.
    session_flags = (CODEX_BYPASS_FLAG,)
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
        return super().executable(env)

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
        """Give the CLI a home private to the task, with the MCP servers as tables of its config."""
        wiring.env[HOME_ENV] = str(wiring.spec.workspace / HOME_DIRNAME)
        if wiring.mcp_json is not None:
            wire_codex_mcp(wiring.spec, wiring.env, wiring.mcp_json)

    def version(self, probe: Callable[[], str]) -> str:
        """The installed SDK's: the launch's program is the Python that runs the bridge, and the app-server it starts
        is the SDK's."""
        from hyperloom.common.codex_session import codex_sdk_version

        return codex_sdk_version()


__all__ = ["CODEX_BYPASS_FLAG", "HOME_ENV", "MODULE", "Codex"]
