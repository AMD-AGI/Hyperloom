# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The DeepSeek Harness as the agent CLI a specialist runs: its bridge
(:mod:`~hyperloom.specialist.backends.dsh_cli`), its one-shot onboarding mode, and the private ``DSH_HOME`` its
``dsh`` runtime boots from.

The home holds the system prompt as ``AGENTS.md`` (sent as the run's baseline instructions) and a patch overlay for
the shipped profile; the run's record is the session log the harness writes under that home.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom_common.fs_utils import write_text_nofollow
from hyperloom_common.llm.deepseek_session import (
    COMPACTION_PATCH,
    GATEWAY_BASE_URL_ENV,
    GATEWAY_PROVIDER_ROUTE,
    MAX_TOKENS_ENV,
    DeepSeekSessionUnavailableError,
    gateway_env,
    gateway_route_patch,
    max_tokens_from_env,
    messages_env,
)
from hyperloom_common.llm.llm_config import AGENT_BACKEND_DEEPSEEK, resolve_forge_llm_model
from hyperloom.specialist.backends.base import BackendUnavailable, BridgeBackend, SingleCall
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
MODULE = "hyperloom.specialist.backends.dsh_cli"
HOME_ENV = "DSH_HOME"
CACHE_TTL_ENV = "CLAUDE_CODE_PROMPT_CACHE_TTL"
# dsh-mcp-client's ``serverName`` rule.
_PATCH_CONFIG = "  config:"
_MCP_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_MCP_ENV_PREFIX = "HYPERLOOM_DSH_MCP_ENV_"
# The shipped headless profile's default instruction budget; raised when the system prompt needs more.
_DEFAULT_INSTRUCTION_BYTES = 65536
_PRIVATE_DIR_MODE = 0o700
_PRIVATE_FILE_MODE = 0o600
_ENCODING = "utf-8"


def dsh_home(workspace: Path) -> Path:
    """The private ``DSH_HOME`` of the task whose workspace is ``workspace``."""
    return workspace / ".dsh"


def dsh_sdk_version() -> str:
    """The version of the installed DeepSeek Harness SDK, whose bundled runtime it starts; ``""`` without one."""
    try:
        return metadata.version("deepseek-harness-sdk")
    except metadata.PackageNotFoundError:
        return ""


def _yaml_string(value: str) -> str:
    """Encode a string as a YAML double-quoted scalar (JSON strings are a subset)."""
    return json.dumps(str(value), ensure_ascii=False)


class _McpRows:
    """Render validated MCP servers as ``dsh-mcp-client`` patch rows.

    Header and env values are resolved into child-only variables that the rows
    reference, so the patch file carries no secret.
    """

    def __init__(self, source: Mapping[str, str], protected_env_names: frozenset[str]) -> None:
        self.source = source
        self.protected_env_names = protected_env_names
        self.rows: list[str] = []
        self.env_additions: dict[str, str] = {}

    def add(self, server: McpServer) -> None:
        name = server.name
        if not _MCP_SERVER_NAME_RE.fullmatch(name):
            raise SpecialistAgentUnavailableError(
                f"dsh MCP server name {name!r} is not translatable; use 1-32 letters, digits, '_' or '-'"
            )
        self.rows.extend(
            [
                f"    - id: {_yaml_string('mcp-' + name)}",
                "      name: '@deepseek-ai/dsh-mcp-client'",
                "      config:",
                f"        serverName: {_yaml_string(name)}",
            ]
        )
        if server.is_http:
            self._http(server)
        else:
            self._stdio(server)

    def _private_reference(self, raw_value: str, *, context: str) -> str:
        """Hold one value in a child-only variable; return the patch expression that reads it."""
        env_name = _private_mcp_env_name(
            len(self.env_additions),
            source=self.source,
            additions=self.env_additions,
            protected_env_names=self.protected_env_names,
            prefix=_MCP_ENV_PREFIX,
        )
        self.env_additions[env_name] = _resolve_env_references(raw_value, source=self.source, context=context)
        return f"!!js process.env.{env_name}"

    def _http(self, server: McpServer) -> None:
        self.rows.extend(["        transport: streamable-http", f"        url: {_yaml_string(server.url)}"])
        if server.headers:
            self.rows.append("        headers:")
        for header, raw_value in server.headers:
            reference = self._private_reference(raw_value, context=f"dsh MCP server {server.name!r} header {header!r}")
            self.rows.append(f"          {_yaml_string(header)}: {reference}")

    def _stdio(self, server: McpServer) -> None:
        self.rows.extend(
            [
                "        transport: stdio",
                f"        command: {_yaml_string(server.command)}",
                f"        args: {json.dumps(list(server.args), ensure_ascii=False)}",
            ]
        )
        if server.env:
            self.rows.append("        env:")
        for key, raw_value in server.env:
            reference = self._private_reference(raw_value, context=f"dsh MCP server {server.name!r} env {key!r}")
            self.rows.append(f"          {_yaml_string(key)}: {reference}")


def _mcp_rows(config_path: str | None, *, source: Mapping[str, str], protected_env_names: frozenset[str]) -> _McpRows:
    """The ``dsh-mcp-client`` rows for the servers of a Claude-style MCP config file."""
    rows = _McpRows(source, protected_env_names)
    for server in load_mcp_servers(config_path):
        rows.add(server)
    return rows


def _render_patch(
    *,
    model: str,
    route: str,
    instruction_bytes: int,
    mcp_rows: list[str],
    compaction: str = COMPACTION_PATCH,
) -> str:
    """The patch overlay a specialist's ``dsh`` runtime boots with: ``route`` is the gateway route's rows
    (:func:`gateway_route_patch`), ``compaction`` the ``compaction-basic`` ones."""
    lines = [
        # The shipped headless profile enables a session-title plugin whose
        # implementation package (@deepseek-ai/dsh-session-title-llm) the
        # runtime does not ship, and boot fails while it is enabled.
        "- id: session-title-llm",
        "  disabled: true",
        # The harness compresses its session log by default, a format its own
        # documentation says is to be read through the backend; the harvest
        # reads the plain JSONL instead.
        "- id: session-persistence-jsonl",
        _PATCH_CONFIG,
        "    root: !!js dshHomePath('sessions')",
        "    compression: none",
        "- id: agent-default-model",
        _PATCH_CONFIG,
        f"    provider: {GATEWAY_PROVIDER_ROUTE}",
        f"    model: {_yaml_string(model)}",
        # ``$DSH_HOME/AGENTS.md`` carries the system prompt; never clip it.
        "- id: agent-instructions",
        _PATCH_CONFIG,
        f"    maxBytes: {instruction_bytes + _DEFAULT_INSTRUCTION_BYTES}",
        *compaction.splitlines(),
        *route.splitlines(),
    ]
    if mcp_rows:
        lines.append("- insert:")
        lines.extend(mcp_rows)
    return "\n".join(lines) + "\n"


def _write_private_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` readable by the owner only."""
    write_text_nofollow(path.parent, (path.name,), text, mode=_PRIVATE_FILE_MODE)


@contextlib.contextmanager
def _private_home(home: Path) -> Iterator[None]:
    """Make ``home`` a directory only its owner reads, for the block that writes it; an OS failure while it is made
    or written is a specialist that cannot be launched."""
    try:
        home.mkdir(parents=True, mode=_PRIVATE_DIR_MODE, exist_ok=True)
        # A previous run's account could have replaced the directory with a link.
        dir_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            os.fchmod(dir_fd, _PRIVATE_DIR_MODE)
        finally:
            os.close(dir_fd)
        yield
    except OSError as exc:
        raise SpecialistAgentUnavailableError(f"cannot prepare private dsh home under {home}: {exc}") from exc


def _write_home(home: Path, *, instructions: str, patch: str) -> Path:
    """Write the instructions and the patch of a private ``DSH_HOME``; return its patch file."""
    patch_path = home / "specialist_patch.yml"
    _write_private_text(home / "AGENTS.md", instructions)
    _write_private_text(patch_path, patch)
    return patch_path


@dataclass(frozen=True)
class DshSessionBoot:
    """What the runtime of a conversation boots with: its patch file, and the env values only that runtime sees."""

    patch: Path
    env_additions: dict[str, str]


@dataclass(frozen=True)
class DshSessionHome:
    """What the ``DSH_HOME`` of a conversation that outlives one ``dsh`` process is written with.

    Attributes:
        home: The conversation's private ``DSH_HOME``.
        model: Harness model id.
        instructions: Sent as the conversation's baseline instructions.
        mcp_config_path: Claude-style MCP config to translate, if any.
        disabled: Rows of the booted profile the conversation runs without.
        cache_retention: How long the gateway route keeps the conversation's prompt cached: ``long`` is an hour;
            empty leaves the route's default of 5 minutes.
        compaction: The ``compaction-basic`` rows of its patch; the runtime must boot with the same rows.
    """

    home: Path
    model: str
    instructions: str = ""
    mcp_config_path: str | None = None
    disabled: tuple[str, ...] = ()
    cache_retention: str = ""
    compaction: str = COMPACTION_PATCH


def prepare_session_home(request: DshSessionHome, env: Mapping[str, str]) -> DshSessionBoot:
    """Write the private ``DSH_HOME`` of a conversation a later ``dsh`` process may resume.

    The sessions an earlier process left there are kept: a resume reads them. They are written uncompressed, which
    a killed runtime leaves readable up to its last flushed record.

    Args:
        request: The home and what its patch names.
        env: The environment the runtime starts with; ``${NAME}`` references of the MCP config are read from it.

    Raises:
        SpecialistAgentUnavailableError: When the MCP config or the private home cannot be prepared.
    """
    mcp = _mcp_rows(request.mcp_config_path, source=env, protected_env_names=frozenset())
    try:
        gateway, max_tokens = gateway_env(env), max_tokens_from_env(env)
    except DeepSeekSessionUnavailableError as exc:
        raise SpecialistAgentUnavailableError(str(exc)) from exc
    patch = _render_patch(
        model=request.model,
        route=gateway_route_patch(
            gateway[GATEWAY_BASE_URL_ENV], request.model, max_tokens=max_tokens, cache_retention=request.cache_retention
        ),
        instruction_bytes=len(request.instructions.encode(_ENCODING)),
        mcp_rows=mcp.rows,
        compaction=request.compaction,
    )
    patch += "".join(f"- id: {row}\n  disabled: true\n" for row in request.disabled)
    with _private_home(request.home):
        patch_path = _write_home(request.home, instructions=request.instructions, patch=patch)
    return DshSessionBoot(patch_path, mcp.env_additions)


class DeepSeekHarness(BridgeBackend):
    name = AGENT_BACKEND_DEEPSEEK
    module = MODULE
    #: The cap on the output tokens of the harness's model calls: its runtime starts below the bridge.
    operator_env = (MAX_TOKENS_ENV,)
    prompt_cache_ttl_env = (CACHE_TTL_ENV,)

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
        wiring.env[HOME_ENV] = str(dsh_home(wiring.spec.workspace))
        wiring.name_mcp_config()

    def version(self, probe: Callable[[], str]) -> str:
        """The installed SDK's: the launch's program is the Python that runs the bridge, and the runtime it boots is
        the SDK's."""
        return dsh_sdk_version()

    @contextlib.contextmanager
    def onboard_home(self, log: Path) -> Iterator[Mapping[str, str]]:
        """The run's home is beside ``log``, so the conversation the runtime keeps there does not persist."""
        home = log.with_suffix(".dsh")
        try:
            yield {HOME_ENV: str(home)}
        finally:
            shutil.rmtree(home, ignore_errors=True)
