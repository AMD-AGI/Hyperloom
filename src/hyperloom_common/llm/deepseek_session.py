# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DeepSeekSession — one live DeepSeek Harness runtime and the thread held on it."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import urllib.request
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
#: conversation once a request reaches 80% of the model's window. Every model
#: step resends the whole conversation, so on a 1M-token model a long session
#: carried about 700K tokens on each request before it compacted once; a
#: quarter of the window keeps a request near what the Claude and Codex routes
#: carry.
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
#: takes the cap the gateway reports for the model, or the ``llm-pi-ai`` default
#: of 128000 when it reports none.
MAX_TOKENS_ENV = "HYPERLOOM_DSH_MAX_TOKENS"

#: Environment variable that states the model's context window in tokens. Unset
#: takes the window the gateway reports for the model.
CONTEXT_WINDOW_ENV = "HYPERLOOM_DSH_CONTEXT_WINDOW"

#: Budget of one read of the gateway's model table.
_MODEL_INFO_TIMEOUT_SEC = 30.0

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


def _positive_int_from_env(env: Mapping[str, str], name: str) -> int | None:
    """The positive integer ``name`` sets in ``env``, or ``None`` when it is unset."""
    raw = env.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise DeepSeekSessionUnavailableError(f"{name} must be a positive integer, got {raw!r}")
    return value


def max_tokens_from_env(env: Mapping[str, str]) -> int | None:
    """The per-request output-token cap ``MAX_TOKENS_ENV`` sets, or ``None`` when it is unset."""
    return _positive_int_from_env(env, MAX_TOKENS_ENV)


@dataclass(frozen=True)
class ModelLimits:
    """The capacity the gateway route declares for one model."""

    context_window: int
    #: ``None`` keeps the ``llm-pi-ai`` default.
    max_tokens: int | None


def _gateway_root(base_url: str) -> str:
    """The gateway root of an OpenAI-compatible ``base_url``, without its trailing ``/v1``."""
    return base_url.strip().rstrip("/").removesuffix("/v1")


@functools.lru_cache(maxsize=8)
def _gateway_model_info(url: str, api_key: str) -> tuple[dict[str, Any], ...]:
    """The rows of the gateway's model table at ``url``, read once per process."""
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=_MODEL_INFO_TIMEOUT_SEC) as response:
        body = json.loads(response.read().decode("utf-8"))
    rows = body.get("data") if isinstance(body, dict) else None
    if not isinstance(rows, list):
        raise ValueError("the response has no 'data' list")
    return tuple(row for row in rows if isinstance(row, dict))


def _reported_tokens(infos: list[dict[str, Any]], field_name: str) -> int | None:
    """The smallest positive ``field_name`` among the gateway's deployments of one model."""
    values = [
        info[field_name]
        for info in infos
        if isinstance(info.get(field_name), int) and not isinstance(info[field_name], bool) and info[field_name] > 0
    ]
    return min(values) if values else None


def model_limits(env: Mapping[str, str], model: str) -> ModelLimits:
    """The context window and output-token cap the gateway route declares for ``model``.

    ``CONTEXT_WINDOW_ENV`` and ``MAX_TOKENS_ENV`` state them directly. When the
    window is not stated, the gateway's ``/model/info`` table is read for both:
    ``max_input_tokens`` is the window and ``max_output_tokens`` the cap, which
    a stated cap overrides. A deployment that reports less wins when the gateway
    serves the model from several.

    Args:
        env: Carries ``GATEWAY_BASE_URL_ENV`` and ``GATEWAY_API_KEY_ENV``, and the overrides.
        model: The model id the gateway serves.

    Raises:
        DeepSeekSessionUnavailableError: When an override is not a positive
            integer, or no window is stated and the gateway reports none for ``model``.
    """
    max_tokens = max_tokens_from_env(env)
    window = _positive_int_from_env(env, CONTEXT_WINDOW_ENV)
    if window is not None:
        return ModelLimits(context_window=window, max_tokens=max_tokens)
    url = f"{_gateway_root(env[GATEWAY_BASE_URL_ENV])}/model/info"
    remedy = f"set {CONTEXT_WINDOW_ENV} to the model's context window in tokens"
    try:
        rows = _gateway_model_info(url, env[GATEWAY_API_KEY_ENV])
    except (OSError, ValueError) as exc:
        raise DeepSeekSessionUnavailableError(
            f"cannot read the context window of {model!r} from the gateway's {url}: {exc}; {remedy}"
        ) from exc
    infos = [
        row["model_info"] for row in rows if row.get("model_name") == model and isinstance(row.get("model_info"), dict)
    ]
    window = _reported_tokens(infos, "max_input_tokens")
    if window is None:
        raise DeepSeekSessionUnavailableError(
            f"the gateway's {url} reports no context window (max_input_tokens) for {model!r}; {remedy}"
        )
    if max_tokens is None:
        max_tokens = _reported_tokens(infos, "max_output_tokens")
    return ModelLimits(context_window=window, max_tokens=max_tokens)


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


def messages_env(env: Mapping[str, str]) -> dict[str, str]:
    """The Anthropic-side variables one Messages request reaches the harness's gateway with.

    They name the root and the key the runtime itself calls, so a single request is served wherever a harness session
    is, and needs no Anthropic configuration of its own.

    Raises:
        DeepSeekSessionUnavailableError: As :func:`gateway_env` does.
    """
    gateway = gateway_env(env)
    return {
        "ANTHROPIC_BASE_URL": _gateway_root(gateway[GATEWAY_BASE_URL_ENV]),
        "ANTHROPIC_API_KEY": gateway[GATEWAY_API_KEY_ENV],
    }


def gateway_route_patch(base_url: str, model: str, limits: ModelLimits, *, cache_retention: str = "") -> str:
    """The ``llm-pi-ai`` patch row that declares the gateway route serving ``model``.

    ``base_url`` is the OpenAI-compatible gateway root, which ends in ``/v1``; the
    Anthropic Messages client appends ``/v1/messages`` itself, so the segment is
    dropped. The key is read from ``GATEWAY_API_KEY_ENV`` at request time, so the
    patch carries no secret.

    Args:
        base_url: The gateway root as configured for the OpenAI-compatible line.
        model: The model id the gateway serves.
        limits: The model's context window, on which compaction triggers, and output-token cap.
        cache_retention: How long the route keeps a prompt cached: ``long`` is an hour;
            empty leaves the ``llm-pi-ai`` default of 5 minutes.
    """
    root = _gateway_root(base_url)
    model_lines = [
        f"          - id: {json.dumps(model, ensure_ascii=False)}",
        f"            contextWindow: {limits.context_window}",
    ]
    if limits.max_tokens is not None:
        model_lines.append(f"            maxTokens: {limits.max_tokens}")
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
    runs and the model and effort are accepted. The model's context window and
    output-token cap are resolved from ``launch.env``, so every caller that
    starts a runtime applies them. They ride on the route patch only: the runtime
    takes a request's cap from the route's model entry and ignores the SDK's own
    ``max_tokens`` once the entry names one.
    """
    limits = model_limits(launch.env, launch.model)
    workspace = str(launch.cwd)
    launch.dsh_home.mkdir(parents=True, exist_ok=True)
    compaction_patch = launch.dsh_home / _COMPACTION_PATCH_NAME
    compaction_patch.write_text(launch.compaction, encoding="utf-8")
    gateway_patch = launch.dsh_home / _GATEWAY_PATCH_NAME
    gateway_patch.write_text(
        gateway_route_patch(launch.env[GATEWAY_BASE_URL_ENV], launch.model, limits), encoding="utf-8"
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
        self.dsh_home = (Path.home() / ".cache" / "hyperloom" / "dsh_home").resolve()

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
    "CONTEXT_WINDOW_ENV",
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
    "ModelLimits",
    "child_environment",
    "compaction_usage",
    "gateway_env",
    "gateway_route_patch",
    "load_harness_sdk",
    "max_tokens_from_env",
    "messages_env",
    "model_limits",
    "normalize_run_result",
    "sdk_failures",
    "start_harness",
    "step_usage",
    "turn_end_failure",
    "usage_from_events",
]
