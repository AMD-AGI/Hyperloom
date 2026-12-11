# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How the scheduling side makes the :data:`~hyperloom_multibranch.contracts.llm.Completion` the contracts declare.

The judge, the integrator's patch resolver and the fix critic take a ``Completion`` through their constructors, so
tests hand them a deterministic stand-in; production builds one with :func:`completion` over ``llm_config``, sent
where the session's backend says, over the protocol it names, and priced from the price sheet when it lists the model.
:func:`recorded` writes what each reply cost to the blackboard as the scheduler's own LLM usage.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping

from hyperloom_common.llm.llm_config import (
    AnthropicCompletionRequest,
    aanthropic_completion,
    achat_completion,
    apply_reasoning_effort,
    build_http_timeout,
    get_async_openai_client,
)
from hyperloom_common.llm.token_usage import openai_usage_counts
from hyperloom_multibranch.contracts.llm import STOPPED_AT_MAX_TOKENS, Completion, CompletionFailed, CompletionReply
from hyperloom_multibranch.contracts.llm_prices import TokenCounts, price_of
from hyperloom_multibranch.contracts.blackboard.interfaces import UsageSink
from hyperloom_multibranch.contracts.blackboard.records import LlmUsage
from hyperloom_multibranch.contracts.blackboard.vocab import UsageSource
from hyperloom_multibranch.specialist.backends import SingleCall
from hyperloom_multibranch.specialist.backends.base import CHAT_COMPLETIONS, MESSAGES


logger = logging.getLogger(__name__)

COMPLETION_MAX_TOKENS = 8192
# src/hyperloom/orchestrator/kernel/patch_conflict_merge.py _LLM_CONNECT_TIMEOUT_S / _LLM_TIMEOUT_S: httpx's
# default 5 s read timeout ends a long reply before it arrives.
MB_LLM_CONNECT_TIMEOUT_SECONDS = 15.0
MB_LLM_READ_TIMEOUT_SECONDS = 120.0
# A patch resolver's reply carries a whole unified diff, far longer than a judgement: under the judge's 8192-token cap
# a session lost every one of a branch's cumulative patches to replies cut off at the cap.
MB_RESOLVER_MAX_TOKENS = 32768
# The slowest output rate a resolver reply is waited for at. The read timeout follows from it, so a reply the cap allows
# arrives before the timeout ends it; a read timeout sized for a judgement once lost merge candidates.
_SLOWEST_OUTPUT_TOKENS_PER_SECOND = 40.0
MB_RESOLVER_READ_TIMEOUT_SECONDS = MB_RESOLVER_MAX_TOKENS / _SLOWEST_OUTPUT_TOKENS_PER_SECOND
#: The finish reason of a chat completion the output token cap cut off.
LENGTH_FINISH = "length"


def _transport_errors() -> tuple[type[BaseException], ...]:
    """What ``aanthropic_completion`` raises when a call fails.

    The HTTP transport raises RuntimeError on a bad status or body (LLMConfigError is one too) and httpx errors on
    the wire; the SDK transport raises the SDK's own errors and a TimeoutError. Both SDKs ship in the ``llm`` extra a
    session cannot run without, and are imported here so importing this module stays cheap.
    """

    import httpx
    from claude_agent_sdk import ClaudeSDKError

    return (RuntimeError, OSError, TimeoutError, asyncio.TimeoutError, httpx.HTTPError, ClaudeSDKError)


def recorded(completion: Completion, blackboard: UsageSink, source: UsageSource) -> Completion:
    """``completion``, recording what each reply cost in ``blackboard`` as the scheduler's ``source``; a failed call
    records nothing."""

    async def complete(system: str, user: str) -> CompletionReply:
        reply = await completion(system, user)
        usage = LlmUsage("", source, reply.cost_usd, reply.tokens)
        await blackboard.record_llm_usage(usage)
        return reply

    return complete


def anthropic_completion(
    call: SingleCall,
    *,
    component: str,
    operation: str,
    read_seconds: float = MB_LLM_READ_TIMEOUT_SECONDS,
    max_tokens: int = COMPLETION_MAX_TOKENS,
) -> Completion:
    """A :data:`Completion` over ``llm_config``'s Anthropic transport, sent where ``call`` says, tagged with
    ``component`` and ``operation``, each reply priced at the model's rates; a model the price sheet does not list
    gives replies with no cost, which no dollar cap counts, and says so once here. ``read_seconds`` bounds how long a
    reply may take to arrive, and ``max_tokens`` how long it may be."""

    model = call.model
    price = price_of(model)
    if price is None:
        logger.warning("%s runs on %s, which the price sheet does not list: it records tokens only", operation, model)
    errors = _transport_errors()
    timeout = build_http_timeout(connect=MB_LLM_CONNECT_TIMEOUT_SECONDS, read=read_seconds)

    async def complete(system: str, user: str) -> CompletionReply:
        request = AnthropicCompletionRequest(
            model=model,
            messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
            system=system,
            timeout=timeout,
            timeout_s=read_seconds,
        )
        try:
            result = await aanthropic_completion(
                request=request, env=call.env, component=component, operation=operation
            )
        except errors as exc:
            raise CompletionFailed(f"{operation} call failed: {type(exc).__name__}: {exc}") from exc
        usage = result.usage if isinstance(result.usage, Mapping) else {}
        tokens = TokenCounts.from_anthropic_usage(usage)
        return CompletionReply(
            result.text, tokens, None if price is None else price.cost_usd(tokens), result.stop_reason
        )

    return complete


def _chat_errors() -> tuple[type[BaseException], ...]:
    """What a chat completion raises when a call fails: the client's configuration error (an LLMConfigError, which is
    a RuntimeError), the SDK's errors, and httpx's and the socket's on the wire."""

    import httpx
    from openai import OpenAIError

    return (RuntimeError, OSError, TimeoutError, asyncio.TimeoutError, httpx.HTTPError, OpenAIError)


def chat_completion(
    call: SingleCall,
    *,
    component: str,
    operation: str,
    read_seconds: float = MB_LLM_READ_TIMEOUT_SECONDS,
    max_tokens: int = COMPLETION_MAX_TOKENS,
) -> Completion:
    """A :data:`Completion` over ``llm_config``'s chat completions, on the gateway the process's environment
    configures, priced and bounded as :func:`anthropic_completion`'s; a reply the token cap cut off says so as a
    Messages reply does."""

    model = call.model
    price = price_of(model)
    if price is None:
        logger.warning("%s runs on %s, which the price sheet does not list: it records tokens only", operation, model)
    errors = _chat_errors()
    timeout = build_http_timeout(connect=MB_LLM_CONNECT_TIMEOUT_SECONDS, read=read_seconds)

    async def complete(system: str, user: str) -> CompletionReply:
        params: dict[str, object] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_completion_tokens": max_tokens,
        }
        apply_reasoning_effort(params)
        try:
            async with get_async_openai_client(timeout=timeout) as client:
                result = await achat_completion(client, component=component, operation=operation, **params)
        except errors as exc:
            raise CompletionFailed(f"{operation} call failed: {type(exc).__name__}: {exc}") from exc
        stopped = STOPPED_AT_MAX_TOKENS if result.finish_reason == LENGTH_FINISH else result.finish_reason
        tokens = TokenCounts.from_anthropic_usage(openai_usage_counts(result.usage))
        return CompletionReply(result.text, tokens, None if price is None else price.cost_usd(tokens), stopped)

    return complete


_BY_PROTOCOL = {MESSAGES: anthropic_completion, CHAT_COMPLETIONS: chat_completion}


def completion(
    call: SingleCall,
    *,
    component: str,
    operation: str,
    read_seconds: float = MB_LLM_READ_TIMEOUT_SECONDS,
    max_tokens: int = COMPLETION_MAX_TOKENS,
) -> Completion:
    """A :data:`Completion` over the protocol ``call`` names, as :func:`anthropic_completion` or
    :func:`chat_completion` makes it."""

    return _BY_PROTOCOL[call.protocol](
        call, component=component, operation=operation, read_seconds=read_seconds, max_tokens=max_tokens
    )


__all__ = [
    "LENGTH_FINISH",
    "MB_LLM_CONNECT_TIMEOUT_SECONDS",
    "MB_LLM_READ_TIMEOUT_SECONDS",
    "MB_RESOLVER_MAX_TOKENS",
    "MB_RESOLVER_READ_TIMEOUT_SECONDS",
    "anthropic_completion",
    "chat_completion",
    "completion",
    "recorded",
]
