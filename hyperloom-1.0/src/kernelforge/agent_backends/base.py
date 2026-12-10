# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Provider-neutral contracts for Forge agent execution backends."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

from hyperloom_common.llm.reasoning_effort import DEFAULT_REASONING_EFFORT, REASONING_EFFORT_RANK
from kernelforge.utils.protected_paths import ProtectedPathRules

if TYPE_CHECKING:
    from pydantic import BaseModel


#: Environment overlay applied to every session started inside the current
#: context. Held in a ``ContextVar`` rather than in ``os.environ`` because
#: several sessions run concurrently in one process: each asyncio task carries
#: its own copy of the context, so one task's overlay is invisible to its
#: siblings, while an ``os.environ`` write would be the last writer's for all of
#: them. Read by :meth:`AgentRunSpec.resolved`.
_session_environment: ContextVar[Mapping[str, str]] = ContextVar(
    "forge_agent_session_environment",
    default={},
)

#: Under every session's overlay: imports would write byte-code beside protected
#: ``benchmark/`` or ``test/`` modules, which the workspace guard rejects.
_SESSION_BASE_ENVIRONMENT: Mapping[str, str] = {"PYTHONDONTWRITEBYTECODE": "1"}


@contextmanager
def session_environment(overlay: Mapping[str, str]) -> Iterator[None]:
    """Give the sessions started in this context their own environment overlay."""
    token = _session_environment.set(dict(overlay))
    try:
        yield
    finally:
        _session_environment.reset(token)


def _clamped_effort(effort: str, ceiling: str) -> str:
    """Return ``effort``, lowered to ``ceiling`` when it outranks it.

    Ranked by :data:`REASONING_EFFORT_RANK`, the vocabulary both Hyperloom and
    Forge speak. A name outside the ladder is not ranked and therefore never
    clamped -- an unknown effort is the provider's to reject, not this
    function's to silently rewrite into something the caller did not ask for.
    """
    if not ceiling:
        return effort
    asked = REASONING_EFFORT_RANK.get(effort.strip().lower())
    limit = REASONING_EFFORT_RANK.get(ceiling.strip().lower())
    if asked is None or limit is None or asked <= limit:
        return effort
    return ceiling.strip().lower()


#: Attribute a provider sets to ``True`` on an error that is a VERDICT about
#: what a session did to the workspace, as opposed to the provider failing at its
#: own bookkeeping. Callers classify by this attribute rather than by class name,
#: because a provider raises one class for both: a snapshot it could not read or
#: a Git query that timed out on NFS says nothing about the session and recovers
#: on its own, while matching on the name made such a failure abandon the work.
AGENT_SAFETY_REJECTION_ATTR = "agent_safety_rejection"


class AgentProviderError(RuntimeError):
    """Base provider error; workspace safety rejections set AGENT_SAFETY_REJECTION_ATTR."""


class AgentProviderUnavailableError(AgentProviderError):
    """Report a provider that cannot run in the current environment."""


@dataclass(frozen=True)
class AgentCapabilities:
    """Declare optional features implemented by one Agent provider."""

    writable: bool = True
    resumable: bool = False
    # Whether the provider runs the callbacks in ``AgentRunSpec.hooks``.
    stop_hooks: bool = False
    native_subagents: bool = False
    # Whether the provider judges what the session did to the workspace: edits outside its targets, a moved HEAD, a
    # changed protected measurement file.
    workspace_guard: bool = False
    mcp: bool = False
    sandbox: bool = False
    probe: bool = False
    requires_workspace_cwd: bool = False
    # Whether the provider applies ``AgentRunSpec.env`` over the environment it spawns the session with.
    session_env: bool = False
    # Whether the provider marks every process a session starts and ends them with the session. The mark is what
    # ``kernelforge.utils.session_kill`` selects by, so only a session of such a provider can use it.
    session_process_mark: bool = False
    # Whether a shell command that signals processes chosen by name out of every process on the host is refused
    # before it runs: by the hooks of a provider that runs ``AgentRunSpec.hooks``, or by the provider's own check.
    kill_by_name_denied: bool = False
    # Whether ``AgentRunSpec.shared_prompt_prefix`` becomes a cache entry of its own that a later session sending the
    # same prefix reads, and whether the provider reports ``on_response_started``.
    shared_prompt_cache: bool = False


#: How long a launch probe waits for its one-word reply. It asks under the campaign's own model and effort, which a
#: busy gateway can take most of a minute to answer, and a probe that times out sends the whole campaign to the
#: fallback provider -- so this bounds a hung route, not a slow one.
_PROBE_TIMEOUT_SEC = 300


@dataclass(frozen=True)
class AgentRuntimeConfig:
    """Hold provider-neutral runtime configuration for one selected Agent CLI."""

    provider: str
    model: str
    executable: str = ""
    timeout_sec: int = 1800
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    sandbox_mode: str = "bypass"
    precheck: bool = True
    fallback_provider: str = ""
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate generic runtime values without imposing provider semantics."""
        if not self.provider.strip():
            raise ValueError("provider must not be empty")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be greater than zero")

    @property
    def probe_timeout_sec(self) -> int:
        """How long a launch probe waits for its reply; never longer than one session may run."""
        return min(_PROBE_TIMEOUT_SEC, self.timeout_sec)


@dataclass(frozen=True)
class AgentRuntimeSettings:
    """The runtime settings a provider's session runs with; blank strings resolve to the defaults."""

    executable: str = ""
    timeout_sec: int = 1800
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    sandbox_mode: str = "bypass"
    precheck: bool = True
    fallback_provider: str = ""
    options: Mapping[str, Any] | None = None


def with_writable_sandbox(runtime: AgentRuntimeConfig) -> AgentRuntimeConfig:
    """Return ``runtime`` permitted to write, without loosening it any further."""
    if runtime.sandbox_mode.strip().lower() != "read-only":
        return runtime
    return replace(runtime, sandbox_mode="workspace-write")


@dataclass(frozen=True)
class AgentToolPolicy:
    """Describe provider-neutral tools and turn limits for one session."""

    read: bool = True
    search: bool = True
    write: bool = False
    shell: bool = False
    # None delegates session termination entirely to AgentRunSpec.timeout_sec.
    max_turns: int | None = 1
    permission_mode: str = ""
    bare: bool = True
    thinking_budget_tokens: int = 0
    extra_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentHook:
    """Bind one provider-neutral lifecycle callback to a tool matcher."""

    matcher: str
    callback: Any
    timeout_sec: int | None = None


@dataclass
class AgentHooks:
    """Collect generic callbacks that hook-capable providers may expose."""

    pre_tool_use: list[AgentHook] = field(default_factory=list)
    post_tool_use: list[AgentHook] = field(default_factory=list)
    stop: list[AgentHook] = field(default_factory=list)


@dataclass(frozen=True)
class AgentRole:
    """Describe one provider-neutral read-only or writable subagent role."""

    description: str
    instructions: str
    model: str = ""
    reasoning_effort: str = ""
    writable: bool = False
    tool_policy: AgentToolPolicy | None = None


@dataclass(frozen=True)
class StdioMcpServer:
    """Describe one provider-neutral stdio MCP server."""

    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    startup_timeout_sec: int | None = None
    tool_timeout_sec: int | None = None
    tools: tuple[str, ...] = ()


@dataclass
class AgentRunSpec:
    """Describe one backend agent session."""

    system_prompt: str
    user_prompt: str
    cwd: str
    model: str = ""
    writable: bool = True
    timeout_sec: int | None = None
    reasoning_effort: str = ""
    additional_directories: list[str] = field(default_factory=list)
    target_files: list[str] = field(default_factory=list)
    driver_script: str = ""
    protected_globs: list[str] = field(default_factory=list)
    allow_dirty_targets: bool = False
    allow_untracked: bool = False
    # A resumed, read-only follow-up may need to inspect a workspace after the implementer has left staged or
    # non-target changes behind.
    read_only_resume: bool = False
    tool_policy: AgentToolPolicy | None = None
    hooks: AgentHooks | None = None
    subagents: dict[str, AgentRole] = field(default_factory=dict)
    mcp_servers: dict[str, StdioMcpServer] = field(default_factory=dict)
    provider_options: dict[str, Any] = field(default_factory=dict)
    # Append-only observability sink.
    progress_log: list[str] | None = None
    # A WRITABLE turn may equally have to start from a worktree the caller already left dirty in ways the turn never
    # touches — a long serving campaign leaves framework runtime files modified and staged.
    allow_dirty_baseline: bool | None = None
    # Exact protected measurement paths that are not necessarily the primary driver.
    protected_paths: list[str] = field(default_factory=list)
    # Environment variables applied over the inherited process environment when the provider spawns this session, so
    # that two sessions running side by side in one Forge process can be given different values for the same variable.
    env: dict[str, str] = field(default_factory=dict)
    # Untracked paths a tool is known to drop in the workspace on its own, as fnmatch patterns relative to the
    # workspace root.
    ignored_untracked_globs: list[str] = field(default_factory=list)
    # Ceiling on the effort this session may run at, in the generic vocabulary
    # ranked by :data:`REASONING_EFFORT_RANK`. Empty for every ordinary session: the
    # deployment's effort is the one that runs, and a call site that thinks it
    # knows better is exactly what ``resolved`` stopped honouring.
    #
    # It exists for the calls that are not the deepest reasoning work -- the
    # round partition divides ground the analyses already name -- where the
    # deployment's ``max`` buys nothing and is billed anyway. A ceiling only
    # ever lowers: an operator who runs the campaign at ``low`` still gets
    # ``low`` here.
    # Appended, like the field above, to keep the positional contract.
    max_reasoning_effort: str = ""
    # What this session is for, in a name a human reading the campaign summary
    # will recognise: "implementer", "analysis", "supervisor", "fusion
    # author". Purely for accounting -- no provider changes behaviour on it --
    # but without it a campaign's spend is one number, and a number that cannot
    # be attributed cannot be argued with. Empty folds into "unattributed" so a
    # caller that names nothing still has its tokens counted.
    # Appended for the same reason as the field above.
    role: str = ""
    # Campaign source globs use KEEP matching and remain visible to integrity/export.
    commit_new_paths: list[str] = field(default_factory=list)
    # False for a session that may write and run things in the workspace but must leave every tracked file as it
    # found it: any tracked change is then a violation, rolled back and rejected like a change to the measurement
    # surface. Unlike ``protected_globs=["*"]`` it reaches no ignored file, so a build the session runs is neither
    # snapshotted nor counted. Appended for the same reason as the fields above.
    allow_tracked_changes: bool = True
    # The caller's rules for which workspace paths this session must leave as they are; ``protected_paths`` and
    # ``protected_globs`` add to them per session. A session that can write is refused without them, so a caller that
    # forgets them cannot run with nothing protected. Appended for the same reason as the fields above.
    protected_path_rules: ProtectedPathRules | None = None
    # The tools a provider describes to the model, when they must differ from the ones ``tool_policy`` lets this
    # session use. A resumed follow-up keeps the definitions of the conversation it continues, because they open the
    # cached prefix every earlier turn was billed against. The provider refuses every described tool ``tool_policy``
    # does not allow, whatever its permission mode or settings would approve.
    # Appended for the same reason as the fields above.
    declared_tool_policy: AgentToolPolicy | None = None
    # A leading part of ``user_prompt`` that sibling sessions send verbatim. ``user_prompt`` stays the whole prompt;
    # a provider with ``shared_prompt_cache`` caches this part on its own, so a sibling started after the first reads
    # it instead of writing it again. Appended for the same reason as the fields above.
    shared_prompt_prefix: str = ""
    # Called once, when the model starts answering this session's first request: from then on a prefix that request
    # wrote can be read by another session. A provider without ``shared_prompt_cache`` never calls it.
    on_response_started: Callable[[], None] | None = None
    # The shape the session's final answer must take. A provider that can constrain its answer to a JSON Schema is
    # given this model's; one that cannot is told the schema in its prompt. Read the answer back with
    # ``structured_answer``. Appended for the same reason as the fields above.
    output_schema: type[BaseModel] | None = None

    def resolved(self, runtime: AgentRuntimeConfig) -> AgentRunSpec:
        """Settle this session's model, effort and environment.

        The runtime's reasoning effort wins over the spec's. With the spec
        winning, every call site that wrote an effort of its own -- most of
        them -- would be immune to ``FORGE_AGENT_REASONING_EFFORT``, and an
        operator who set it would read the campaign as evidence about a setting
        most sessions never ran under. An effort written in code
        is this repository's opinion; one written in the environment is the
        operator's decision about the run in front of them, and the operator has
        to win or the variable is decorative. The spec's own value survives only
        for a runtime that names none, which no provider in this repository
        builds.

        ``max_reasoning_effort`` is the one thing a call site may still say
        about effort, and it can only lower: a session that is structurally not
        reasoning work is capped there, while an operator running the campaign
        below the cap keeps their own value.
        """
        return replace(
            self,
            model=self.model.strip() or runtime.model,
            timeout_sec=(self.timeout_sec if self.timeout_sec is not None else runtime.timeout_sec),
            reasoning_effort=_clamped_effort(
                runtime.reasoning_effort.strip() or self.reasoning_effort.strip(),
                self.max_reasoning_effort,
            ),
            env={**_SESSION_BASE_ENVIRONMENT, **_session_environment.get(), **self.env},
        )


#: Extra time an outer watchdog adds over ``AgentRunSpec.timeout_sec``. A watchdog
#: set to the same budget races the backend's own deadline, and the cancel it
#: delivers destroys the outputs that deadline was about to preserve.
AGENT_WATCHDOG_GRACE_SEC: int = 300


def watchdog_timeout_sec(session_timeout: float | int) -> float:
    """Return the outer-watchdog budget for a session bounded by ``session_timeout``."""
    return float(session_timeout) + AGENT_WATCHDOG_GRACE_SEC


@dataclass
class AgentRunResult:
    """Normalize one backend session result for the Forge loop."""

    text: str = ""
    subtype: str = ""
    num_turns: int | None = None
    end_reason: str = "agent_stopped"
    session_id: str = ""
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    file_changes: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)
    edit_count: int = 0
    target_edit_count: int | None = None
    stderr_tail: str = ""
    # Set when the session's workspace could not be cleared of leftover processes: one of ours survived SIGKILL, or
    # one that is not ours to kill is holding a device node.
    workspace_contention: str = ""
    # The answer a provider constrained to ``AgentRunSpec.output_schema`` itself, as the JSON value it returned; None
    # when the provider returned the answer as text.
    structured_output: Any = None


class AgentBackend(Protocol):
    """Run one Forge agent session through a concrete provider."""

    name: str
    capabilities: AgentCapabilities
    runtime: AgentRuntimeConfig

    async def run(self, spec: AgentRunSpec, usage: Any = None) -> AgentRunResult:
        """Execute one agent session and return a normalized result."""
        raise NotImplementedError


class ResumableAgentBackend(AgentBackend, Protocol):
    """Extend an agent backend with explicit session continuation."""

    async def resume(
        self,
        spec: AgentRunSpec,
        session_id: str,
        feedback: str,
        usage: Any = None,
    ) -> AgentRunResult:
        """Continue one prior session with deterministic gate feedback."""
        raise NotImplementedError
