# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Single-shot, tool-free Claude completions: through the Claude Agent SDK, or the Messages API when a key allows."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .llm_config import (
    ANTHROPIC_CREDENTIAL_ENV_ORDER,
    ANTHROPIC_TRANSPORT_SDK,
    AnthropicMessageResult,
    LLMConfigError,
    aanthropic_messages,
    anthropic_transport,
    claude_sdk_env_options,
    get_async_anthropic_client,
)

__all__ = [
    "DISALLOWED_TOOLS",
    "AnthropicCompletionRequest",
    "ClaudeOneShotClient",
    "aanthropic_completion",
    "message_text",
]

# Claude Code must behave as a plain completion client here.
DISALLOWED_TOOLS: tuple[str, ...] = (
    "Bash",
    "BashOutput",
    "KillShell",
    "Read",
    "Write",
    "Edit",
    "NotebookEdit",
    "Glob",
    "Grep",
    "Agent",
    "Task",
    "TaskOutput",
    "TaskStop",
    "WebFetch",
    "WebSearch",
    "TodoWrite",
    "AskUserQuestion",
    "EnterPlanMode",
    "ExitPlanMode",
    "Skill",
    "SlashCommand",
)

# ClaudeAgentOptions has no max_tokens field; the CLI reads the cap from its own environment instead, which is the
# only way to keep an output budget here.
OUTPUT_TOKEN_CAP_ENV = "CLAUDE_CODE_MAX_OUTPUT_TOKENS"

log = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SEC = 60.0

_NO_CREDENTIAL = f"no Anthropic credential configured: set one of {' / '.join(ANTHROPIC_CREDENTIAL_ENV_ORDER)}"


def _load_sdk() -> Any:
    """Import ``claude_agent_sdk`` and check the attributes this module uses."""
    try:
        import claude_agent_sdk as sdk
    except ImportError as exc:
        raise RuntimeError("claude_agent_sdk is not installed") from exc
    if not (hasattr(sdk, "query") and hasattr(sdk, "ClaudeAgentOptions")):
        raise RuntimeError("claude_agent_sdk missing query / ClaudeAgentOptions")
    return sdk


def message_text(message: Any) -> list[str]:
    """Extract text fragments from one Claude SDK message."""
    if isinstance(message, str):
        return [message]
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return [text]
    parts: list[str] = []
    content = getattr(message, "content", None)
    if isinstance(content, list):
        for block in content:
            block_text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if isinstance(block_text, str):
                parts.append(block_text)
    result_text = getattr(message, "result", None)
    if isinstance(result_text, str) and result_text:
        parts.append(result_text)
    return parts


def _prompt_from_messages(messages: Sequence[Mapping[str, Any]] | None) -> str:
    """Flatten Anthropic-style turns into the single prompt the SDK accepts."""
    parts: list[str] = []
    for turn in messages or ():
        content = turn.get("content") if isinstance(turn, Mapping) else None
        if isinstance(content, str) and content.strip():
            parts.append(content)
            continue
        if isinstance(content, Iterable) and not isinstance(content, (str, bytes)):
            for block in content:
                block_text = block.get("text") if isinstance(block, Mapping) else getattr(block, "text", None)
                if isinstance(block_text, str) and block_text.strip():
                    parts.append(block_text)
    prompt = "\n\n".join(parts).strip()
    if not prompt:
        raise ValueError("claude one-shot completion requires at least one non-empty message")
    return prompt


async def _drive(sdk: Any, prompt: str, options: Any) -> AnthropicMessageResult:
    """Consume one ``query`` stream and flatten it onto the shared result type."""
    final = ""
    chunks: list[str] = []
    usage: Any = None
    stop_reason: str | None = None
    async with aclosing(sdk.query(prompt=prompt, options=options)) as stream:
        async for message in stream:
            message_usage = getattr(message, "usage", None)
            if isinstance(message_usage, Mapping):
                usage = dict(message_usage)
            elif message_usage is not None:
                # Reported rather than dropped: every consumer folds a missing usage into zero tokens, so an SDK shape
                # change would quietly under-count spend instead of failing.
                log.warning("claude_oneshot: ignoring usage of unexpected type %s", type(message_usage).__name__)
            reason = getattr(message, "stop_reason", None)
            if isinstance(reason, str) and reason:
                stop_reason = reason
            result = getattr(message, "result", None)
            if isinstance(result, str) and result.strip():
                final = result
                continue
            chunks.extend(message_text(message))
    return AnthropicMessageResult(
        text=final.strip() or "".join(chunks).strip(),
        stop_reason=stop_reason,
        usage=usage,
    )


@dataclass
class ClaudeOneShotClient:
    """Tool-free Claude completion client shaped like the Anthropic HTTP one."""

    timeout_s: float = _DEFAULT_TIMEOUT_SEC
    env: Mapping[str, str] | None = None
    component: str = ""
    operation: str = ""

    def _options(self, sdk: Any, *, model: str, system: str | None, max_tokens: int | None) -> Any:
        """Assemble the tool-free, single-turn options for one completion."""
        kwargs: dict[str, Any] = dict(
            claude_sdk_env_options(model=model, env=self.env, component=self.component, operation=self.operation)
        )
        if max_tokens:
            # claude_sdk_env_options returns {} when no provider signal is set; fall back to the caller's environment
            # so the cap is the only addition.
            base = kwargs.get("env") or (self.env if self.env is not None else os.environ)
            child_env = dict(base)
            child_env[OUTPUT_TOKEN_CAP_ENV] = str(int(max_tokens))
            kwargs["env"] = child_env
        kwargs.update(
            {
                "model": model or None,
                "system_prompt": system or None,
                "tools": [],
                "setting_sources": [],
                "skills": [],
                "strict_mcp_config": True,
                "mcp_servers": {},
                "plugins": [],
                "max_turns": 1,
                "allowed_tools": [],
                "disallowed_tools": list(DISALLOWED_TOOLS),
            }
        )
        return sdk.ClaudeAgentOptions(**kwargs)

    async def amessages(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> AnthropicMessageResult:
        """Run one completion and return its text, stop reason and usage."""
        sdk = _load_sdk()
        options = self._options(sdk, model=model, system=system, max_tokens=max_tokens)
        return await asyncio.wait_for(
            _drive(sdk, _prompt_from_messages(messages), options),
            timeout=max(0.1, float(self.timeout_s)),
        )


@dataclass(frozen=True)
class AnthropicCompletionRequest:
    """One single-shot Anthropic completion: the Messages body and the time budget it may take.

    ``timeout_s`` bounds the whole call on both transports. ``timeout`` is the HTTP client's (``timeout_s`` when unset):
    it bounds connecting and each wait for the next event of the streamed reply, not the reply as a whole.
    """

    model: str
    messages: Sequence[Mapping[str, object]]
    max_tokens: int
    system: str | None = None
    timeout: object | None = None
    timeout_s: float | None = None

    def http_params(self) -> dict[str, object]:
        """Assemble the Messages request body, omitting an absent system prompt."""
        params: dict[str, object] = {
            "model": self.model,
            "messages": list(self.messages),
            "max_tokens": int(self.max_tokens),
        }
        if self.system:
            params["system"] = self.system
        return params


async def aanthropic_completion(
    *,
    request: AnthropicCompletionRequest,
    env: Mapping[str, str] | None = None,
    component: str = "",
    operation: str = "",
) -> AnthropicMessageResult:
    """Issue one single-shot Anthropic completion over whichever transport works."""
    transport = anthropic_transport(env)
    if transport == ANTHROPIC_TRANSPORT_SDK:
        timeout = _DEFAULT_TIMEOUT_SEC if request.timeout_s is None else float(request.timeout_s)
        client = ClaudeOneShotClient(timeout_s=timeout, env=env, component=component, operation=operation)
        return await client.amessages(
            model=request.model,
            messages=request.messages,
            system=request.system,
            max_tokens=request.max_tokens,
        )
    if not transport:
        raise LLMConfigError(_NO_CREDENTIAL)
    http_client = get_async_anthropic_client(
        env=dict(env) if env is not None else None, timeout=request.timeout or request.timeout_s
    )
    async with http_client:  # type: ignore[attr-defined]
        return await aanthropic_messages(
            http_client,
            component=component,
            operation=operation,
            timeout_s=request.timeout_s,
            **request.http_params(),
        )
