# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DeepSeekSession — one live DeepSeek Harness runtime and the thread held on it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hyperloom_common.paths import user_cache_root
from hyperloom_common.llm.llm_config import (
    AGENT_BACKEND_DEEPSEEK,
    LLMConfigError,
    resolve_forge_llm_model,
    resolve_openai_client_config,
)
from hyperloom_common.llm.reasoning_effort import DEFAULT_REASONING_EFFORT, harness_reasoning_effort

#: The route every Hyperloom harness runtime sends its model requests through:
#: the gateway, spoken to over the Anthropic Messages protocol by the harness's
#: ``llm-pi-ai`` adapter. The adapter replays the ``redacted_thinking`` blocks
#: the gateway returns; the route is declared by :func:`gateway_route_patch`.
GATEWAY_PROVIDER_ROUTE = "gateway"

#: Names the runtime reads the gateway from; :func:`gateway_env` sets them. The
#: route patch is rendered from the base URL and names the key variable, and the
#: harness's ``web_search`` tool derives its endpoint from the same pair.
GATEWAY_BASE_URL_ENV = "DEEPSEEK_BASE_URL"
GATEWAY_API_KEY_ENV = "DEEPSEEK_API_KEY"

#: Context window declared for the gateway model. Compaction triggers on a
#: fraction of it, so it fixes the size of a request when the harness compacts.
_GATEWAY_CONTEXT_WINDOW = 1_000_000
_GATEWAY_REASONING_LEVELS = ("low", "high", "max")
_GATEWAY_PATCH_NAME = "hyperloom-gateway-route.yml"

#: Instructions the harness needs in order to read prompts written for Claude's
#: tool names. The harness exposes equivalent capabilities under its own names,
#: and an unrecognized literal name would otherwise read as a missing tool.
DEEPSEEK_RUNTIME_MAPPING = """\
## DeepSeek Harness runtime mapping
Use the read, glob and grep tools to inspect and search files, and bash to run
commands. References below to Read, Edit, Write, Grep, Glob, or Bash describe
equivalent capabilities, not literal tool names.

Do not run git commands that change repository state. Do not commit, reset,
checkout, stash, clean, or alter branches.
"""

#: Patch rows every Hyperloom harness runtime boots with. The harness compacts a
#: conversation once a request reaches 80% of the model's window, which the
#: gateway route declares as 1M tokens. Every model step resends the whole
#: conversation, so a long session carried about 700K tokens on each request
#: before it compacted once; a quarter of the window keeps a request near what
#: the Claude and Codex routes carry.
COMPACTION_PATCH = """\
- id: compaction-basic
  config:
    thresholdRatio: 0.25
"""
_COMPACTION_PATCH_NAME = "hyperloom-compaction.yml"

#: Handshake budget. Initialization spawns a Node runtime and mounts the plugin
#: composition, so it is slower than any later turn on the same runtime.
_INITIALIZE_TIMEOUT_SEC = 120.0

#: Environment variable that caps the output tokens of each model request. Unset
#: keeps the ``llm-pi-ai`` default of 128000.
MAX_TOKENS_ENV = "HYPERLOOM_DSH_MAX_TOKENS"

#: Harness token fields, in their wire spelling, mapped onto the shared names.
#: ``totalTokens`` is deliberately absent: the harness reports it as a running
#: total for the whole turn, so summing it across steps would count the same
#: prefix once per step.
_USAGE_WIRE_NAMES: dict[str, str] = {
    "inputTokens": "input_tokens",
    "outputTokens": "output_tokens",
    "cacheReadTokens": "cache_read_input_tokens",
    "cacheWriteTokens": "cache_creation_input_tokens",
    "reasoningTokens": "reasoning_output_tokens",
}


class DeepSeekSessionError(RuntimeError):
    """Base error for a DeepSeek Harness session."""


class DeepSeekSessionUnavailableError(DeepSeekSessionError):
    """Raised when the SDK or its configuration cannot serve any session."""


class DeepSeekSessionTimeoutError(DeepSeekSessionError):
    """Raised when one turn outlives its budget."""


@dataclass(frozen=True)
class DeepSeekSessionResult:
    """Normalized outcome of one DeepSeek Harness turn."""

    text: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    session_id: str = ""
    error: str = ""
    finish_reason: str = ""


def load_harness_sdk() -> Any:
    """Import the harness SDK, naming the extra that provides it when absent."""
    try:
        import deepseek_harness
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise DeepSeekSessionUnavailableError(
            "the DeepSeek Harness SDK is not installed: install the 'deepseek' extra"
        ) from exc
    return deepseek_harness


def sdk_failures() -> tuple[type[BaseException], ...]:
    """The failures a harness call is expected to end in: the SDK's own, a timeout, or the OS refusing."""
    errors = load_harness_sdk().errors
    return (errors.HarnessError, asyncio.TimeoutError, TimeoutError, OSError)


def max_tokens_from_env(env: Mapping[str, str]) -> int | None:
    """The per-request output-token cap ``MAX_TOKENS_ENV`` sets, or ``None`` when it is unset."""
    raw = env.get(MAX_TOKENS_ENV, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise DeepSeekSessionUnavailableError(f"{MAX_TOKENS_ENV} must be a positive integer, got {raw!r}")
    return value


def gateway_env(env: Mapping[str, str]) -> dict[str, str]:
    """The ``DEEPSEEK_*`` names the harness runtime reads, set from the gateway ``env`` configures.

    This repository configures the gateway on the OpenAI-compatible line; the
    harness reaches the same gateway over the Anthropic Messages protocol.
    """
    try:
        gateway = resolve_openai_client_config(env=dict(env))
    except LLMConfigError as exc:
        raise DeepSeekSessionUnavailableError(
            f"the DeepSeek Harness takes its gateway from OPENAI_BASE_URL and OPENAI_API_KEY: {exc}"
        ) from exc
    if not gateway.base_url or not gateway.api_key:
        raise DeepSeekSessionUnavailableError(
            "the DeepSeek Harness takes its gateway from OPENAI_BASE_URL and OPENAI_API_KEY, and needs both"
        )
    return {GATEWAY_BASE_URL_ENV: gateway.base_url, GATEWAY_API_KEY_ENV: gateway.api_key}


def _messages_root(base_url: str) -> str:
    """The root the Anthropic Messages client appends ``/v1/messages`` to: the OpenAI-compatible ``base_url``, which
    ends in ``/v1``, without that segment."""
    return base_url.strip().rstrip("/").removesuffix("/v1")


def messages_env(env: Mapping[str, str]) -> dict[str, str]:
    """The Anthropic-side variables one Messages request reaches the harness's gateway with.

    They name the root and the key the runtime itself calls, so a single request is served wherever a harness session
    is, and needs no Anthropic configuration of its own.

    Raises:
        DeepSeekSessionUnavailableError: As :func:`gateway_env` does.
    """
    gateway = gateway_env(env)
    return {
        "ANTHROPIC_BASE_URL": _messages_root(gateway[GATEWAY_BASE_URL_ENV]),
        "ANTHROPIC_API_KEY": gateway[GATEWAY_API_KEY_ENV],
    }


def gateway_route_patch(base_url: str, model: str, *, max_tokens: int | None = None, cache_retention: str = "") -> str:
    """The ``llm-pi-ai`` patch row that declares the gateway route serving ``model``.

    ``base_url`` is the OpenAI-compatible gateway root, which ends in ``/v1``; the
    Anthropic Messages client appends ``/v1/messages`` itself, so the segment is
    dropped. The key is read from ``GATEWAY_API_KEY_ENV`` at request time, so the
    patch carries no secret.

    Args:
        base_url: The gateway root as configured for the OpenAI-compatible line.
        model: The model id the gateway serves.
        max_tokens: Per-request output-token cap, or ``None`` for the ``llm-pi-ai`` default.
        cache_retention: How long the route keeps a prompt cached: ``long`` is an hour;
            empty leaves the ``llm-pi-ai`` default of 5 minutes.
    """
    root = _messages_root(base_url)
    model_lines = [
        f"          - id: {json.dumps(model, ensure_ascii=False)}",
        f"            contextWindow: {_GATEWAY_CONTEXT_WINDOW}",
    ]
    if max_tokens is not None:
        model_lines.append(f"            maxTokens: {max_tokens}")
    model_lines.append("            reasoningEfforts:")
    model_lines.append("              off:")
    model_lines.extend(f"              {level}: {level}" for level in _GATEWAY_REASONING_LEVELS)
    lines = [
        "- id: llm-pi-ai",
        "  config:",
        "    providers:",
        f"      {GATEWAY_PROVIDER_ROUTE}:",
        "        api: anthropic-messages",
        f"        baseURL: {json.dumps(root)}",
        f"        apiKeyEnv: {GATEWAY_API_KEY_ENV}",
        f"        reasoning: {DEFAULT_REASONING_EFFORT}",
        *([f"        cacheRetention: {cache_retention}"] if cache_retention else []),
        "        models:",
        *model_lines,
    ]
    return "\n".join(lines) + "\n"


def child_environment(overrides: Mapping[str, str] | None, permission_mode: str) -> dict[str, str]:
    """Build the environment a harness runtime subprocess is spawned with.

    ``overrides`` is applied over the process environment before the gateway is
    resolved, so a caller that scopes the gateway per session is honoured.
    """
    base = os.environ.copy()
    if overrides:
        base.update(overrides)
    env = {**base, **gateway_env(base)}
    env["DSH_PERMISSION_MODE"] = permission_mode
    # These outrank -C and cwd, so a caller that set them to reach one
    # repository would answer every git command the session runs anywhere.
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    return env


@dataclass(frozen=True)
class HarnessLaunch:
    """What a harness runtime is initialized with."""

    dsh_home: Path
    cwd: Path
    model: str
    reasoning_effort: str
    env: Mapping[str, str]
    request_timeout_sec: float
    initialize_timeout_sec: float = _INITIALIZE_TIMEOUT_SEC
    #: The profile the runtime boots, and the patch files laid over it after the compaction and gateway patches, in
    #: order.
    profile: str = "sdk"
    patches: tuple[Path, ...] = ()
    #: The ``compaction-basic`` rows the runtime boots with.
    compaction: str = COMPACTION_PATCH


def start_harness(sdk: Any, launch: HarnessLaunch) -> Any:
    """Construct a harness and run its handshake, stopping the runtime if the handshake fails.

    Construction is lazy in the SDK, so only the handshake proves the binary
    runs and the model and effort are accepted. The output-token cap comes from
    ``launch.env``, so every caller that starts a runtime applies it. It rides on
    the route patch only: the runtime takes a request's cap from the route's model
    entry and ignores the SDK's own ``max_tokens`` once the entry names one.
    """
    max_tokens = max_tokens_from_env(launch.env)
    workspace = str(launch.cwd)
    launch.dsh_home.mkdir(parents=True, exist_ok=True)
    compaction_patch = launch.dsh_home / _COMPACTION_PATCH_NAME
    compaction_patch.write_text(launch.compaction, encoding="utf-8")
    gateway_patch = launch.dsh_home / _GATEWAY_PATCH_NAME
    gateway_patch.write_text(
        gateway_route_patch(launch.env[GATEWAY_BASE_URL_ENV], launch.model, max_tokens=max_tokens), encoding="utf-8"
    )
    harness = sdk.DeepSeekHarness(
        dsh_home=str(launch.dsh_home),
        cwd=workspace,
        # The harness reads its sandbox root from the subprocess working
        # directory, so a runtime rooted anywhere else would confine a
        # read-only session to the wrong tree.
        runtime_cwd=workspace,
        provider=GATEWAY_PROVIDER_ROUTE,
        model=launch.model,
        reasoning_effort=launch.reasoning_effort,
        env=dict(launch.env),
        initialize_timeout_seconds=launch.initialize_timeout_sec,
        request_timeout_seconds=launch.request_timeout_sec,
        profile=launch.profile,
        patches=(str(compaction_patch), str(gateway_patch), *map(str, launch.patches)),
    )
    try:
        harness.start()
    except BaseException:
        with contextlib.suppress(*sdk_failures()):
            harness.close()
        raise
    return harness


def step_usage(event: Mapping[str, Any]) -> dict[str, int] | None:
    """The token counts one ``assistant/message`` event reports, or ``None`` for any other event.

    One implementation for every reader of the harness's records: the live
    events of a turn and the records of a session log share this shape.
    """
    return _reported_usage(event, "assistant/message")


def compaction_usage(event: Mapping[str, Any]) -> dict[str, int] | None:
    """The token counts one ``compaction/summary`` event reports, or ``None`` for any other event and for a
    compaction that called no model.

    The runtime summarizes the messages it drops from a long conversation with a model call of its own, which no
    ``assistant/message`` reports.
    """
    return _reported_usage(event, "compaction/summary")


def _reported_usage(event: Mapping[str, Any], kind: str) -> dict[str, int] | None:
    if event.get("type") != kind:
        return None
    data = event.get("data")
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    step: dict[str, int] = {}
    for wire, name in _USAGE_WIRE_NAMES.items():
        value = usage.get(wire)
        if isinstance(value, bool):
            continue
        with contextlib.suppress(TypeError, ValueError):
            parsed = int(value)
            if parsed >= 0:
                step[name] = parsed
    return step


def usage_from_events(events: list[dict[str, Any]]) -> dict[str, int]:
    """Sum the per-step token counts the harness reports for one turn."""
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    seen = False
    peak = 0
    for event in events:
        step = step_usage(event) if isinstance(event, dict) else None
        if step is None:
            continue
        seen = True
        for name, count in step.items():
            totals[name] = totals.get(name, 0) + count
        # ``inputTokens`` excludes the cached prefix and the prefix being cached, and every step resends the whole
        # context, so one step's uncached, cache-read and cache-written input is that request's context size; the
        # largest of them is the turn's peak.
        peak = max(
            peak,
            step.get("input_tokens", 0)
            + step.get("cache_read_input_tokens", 0)
            + step.get("cache_creation_input_tokens", 0),
        )
    if not seen:
        return {}
    totals["context_tokens_peak"] = peak
    return totals


def turn_end_failure(events: list[dict[str, Any]]) -> str:
    """Return the message of the last failing ``turn/end``, if it carries one."""
    for event in reversed(events):
        if not isinstance(event, dict) or event.get("type") != "turn/end":
            continue
        data = event.get("data")
        reason = data.get("reason") if isinstance(data, dict) else None
        error = reason.get("error") if isinstance(reason, dict) else None
        if isinstance(error, dict):
            code = str(error.get("code") or "").strip()
            message = str(error.get("message") or "").strip()
            return f"{code}: {message}" if code and message else message or code
        break
    return ""


def normalize_run_result(result: Any, session_id: str) -> DeepSeekSessionResult:
    """Normalize one completed harness activity interval into a session result.

    ``finish_reason`` is the kind of the last ``turn/end`` in the interval: the
    harness reports a provider failure or a spent output cap there while the run
    itself completes, so an unexamined result reads as a turn that simply had
    nothing to say.
    """
    events = [event for event in (getattr(result, "events", ()) or ()) if isinstance(event, dict)]
    text = str(getattr(result, "final_response", "") or "").strip()
    resolved_id = str(getattr(result, "session_id", "") or session_id)

    error = ""
    finish_reason = str(getattr(result, "finish_reason", "") or "")
    if finish_reason == "max-tokens":
        error = "the turn stopped on the output token cap before it finished its reply"
    elif finish_reason and finish_reason != "completed":
        error = turn_end_failure(events) or f"the turn ended with turn/end {finish_reason!r}"

    return DeepSeekSessionResult(
        text=text,
        usage=usage_from_events(events),
        session_id=resolved_id,
        error=error,
        finish_reason=finish_reason,
    )


@dataclass
class DeepSeekSession:
    """One harness runtime plus the durable conversation currently held on it.

    The runtime is held for the session's lifetime rather than rebuilt per turn
    because the SDK cannot adopt a persisted conversation from a second process:
    a later resume against an id this process already ran is answered with
    ``session "<id>" already exists``. Keeping one live runtime is what lets
    :meth:`turn` continue the conversation instead of starting a fresh one that
    has never seen the work it is reasoning about.
    """

    cwd: Path
    #: Empty takes the harness model ``DSH_MODEL`` names, or the shared default.
    model: str = ""
    #: Carried on the first message of each conversation. The harness owns its
    #: system prompt through its plugin composition and its SDK exposes no
    #: per-session field for one, so there is nowhere else to put these.
    instructions: str = ""
    reasoning_effort: str = ""
    permission_mode: str = "read-only"
    env: Mapping[str, str] | None = None
    request_timeout_sec: float = 300.0

    dsh_home: Path = field(init=False)
    _harness: Any = field(default=None, init=False, repr=False)
    _session_id: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        """Resolve the workspace, the model and the harness home before any turn runs."""
        self.model = self.model.strip() or resolve_forge_llm_model(AGENT_BACKEND_DEEPSEEK)
        self.cwd = Path(self.cwd).expanduser().resolve()
        self.dsh_home = (user_cache_root() / "hyperloom" / "dsh_home").resolve()

    def _child_environment(self) -> dict[str, str]:
        """Build the environment the harness runtime subprocess is spawned with."""
        return child_environment(self.env, self.permission_mode)

    async def start(self) -> None:
        """Spawn the harness runtime and mount its plugin composition."""
        if self._harness is not None:
            return
        sdk = load_harness_sdk()
        try:
            self.dsh_home.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DeepSeekSessionUnavailableError(f"cannot prepare the harness home {self.dsh_home}: {exc}") from exc
        child_env = self._child_environment()
        try:
            self._harness = await asyncio.to_thread(self._spawn, sdk, child_env)
        except sdk_failures() as exc:
            raise DeepSeekSessionUnavailableError(f"the DeepSeek Harness runtime failed to start: {exc}") from exc

    def _spawn(self, sdk: Any, child_env: dict[str, str]) -> Any:
        return start_harness(
            sdk,
            HarnessLaunch(
                dsh_home=self.dsh_home,
                cwd=self.cwd,
                model=self.model,
                # Initialization refuses an empty or unsupported effort, so an
                # unset one takes the shared default and an unsupported one is
                # rounded up to a level the harness has.
                reasoning_effort=harness_reasoning_effort(self.reasoning_effort or DEFAULT_REASONING_EFFORT),
                env=child_env,
                request_timeout_sec=self.request_timeout_sec,
            ),
        )

    def reset_conversation(self) -> None:
        """Drop the held conversation so the next turn opens a fresh one.

        Re-scoping instructions needs this: they ride the first message of a
        conversation, so a running one cannot be told about a new set.
        """
        self._session_id = ""

    async def turn(self, prompt: str, *, timeout_sec: float) -> DeepSeekSessionResult:
        """Run one turn on the held conversation and normalize its outcome.

        The SDK has no per-turn cancel: abandoning the await leaves the turn running, and spending, on a runtime
        the next turn would share. Closing the runtime is the only way to stop it, so a turn that ends in any way
        but a result closes it, and the next turn starts a new runtime and a new conversation.
        """
        if self._harness is None:
            await self.start()
        opening = not self._session_id
        if opening:
            self._session_id = str(uuid.uuid4())
        body = f"{self.instructions}\n\n{prompt}" if opening and self.instructions else prompt
        session_id = self._session_id
        run = asyncio.to_thread(self._harness.run, body, session_id=session_id)
        try:
            sdk_result = await asyncio.wait_for(run, timeout=timeout_sec)
        except asyncio.TimeoutError as exc:
            await self.aclose()
            raise DeepSeekSessionTimeoutError(f"the harness turn outlived its {timeout_sec}s budget") from exc
        except asyncio.CancelledError:
            await self.aclose()
            raise
        except sdk_failures() as exc:
            await self.aclose()
            raise DeepSeekSessionError(f"the harness turn failed: {exc}") from exc
        result = normalize_run_result(sdk_result, session_id)
        self._session_id = result.session_id or session_id
        return result

    async def aclose(self) -> None:
        """Release the runtime: SDK client, child process, harness home handle."""
        harness, self._harness = self._harness, None
        self._session_id = ""
        if harness is None:
            return
        with contextlib.suppress(*sdk_failures()):
            await asyncio.to_thread(harness.close)


__all__ = [
    "COMPACTION_PATCH",
    "DEEPSEEK_RUNTIME_MAPPING",
    "GATEWAY_BASE_URL_ENV",
    "GATEWAY_PROVIDER_ROUTE",
    "DeepSeekSession",
    "DeepSeekSessionError",
    "DeepSeekSessionResult",
    "DeepSeekSessionTimeoutError",
    "DeepSeekSessionUnavailableError",
    "HarnessLaunch",
    "MAX_TOKENS_ENV",
    "child_environment",
    "compaction_usage",
    "gateway_env",
    "gateway_route_patch",
    "load_harness_sdk",
    "max_tokens_from_env",
    "messages_env",
    "normalize_run_result",
    "sdk_failures",
    "start_harness",
    "step_usage",
    "turn_end_failure",
    "usage_from_events",
]
