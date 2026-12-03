# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The production completion: it returns the reply text with its tokens, cached ones apart, and their cost from the
price sheet, refuses a model the sheet cannot price, and turns every transport failure into one error; a recorded
completion writes what each reply cost to the blackboard as the scheduler's own spend.

``aanthropic_completion`` is the network boundary, so these tests replace it in place.
"""

from __future__ import annotations

import httpx
import pytest
from claude_agent_sdk import ClaudeSDKError

from hyperloom_common.llm.llm_config import (
    DEFAULT_DEEPSEEK_HARNESS_MODEL,
    AnthropicCompletionRequest,
    AnthropicMessageResult,
)
from hyperloom_multibranch.contracts.llm import CompletionFailed, CompletionReply
from hyperloom_multibranch.contracts.llm_prices import TokenCounts, price_of
from hyperloom_multibranch.contracts.blackboard.records import LlmUsage, LlmUsageRecord
from hyperloom_multibranch.contracts.blackboard.vocab import UsageSource
from hyperloom_multibranch.scheduling import llm
from hyperloom_multibranch.specialist.backends import BACKENDS, BackendUnavailable, SingleCall

MODEL = "claude-sonnet-5-5"
CALL = SingleCall(MODEL)
#: The harness's gateway beside a whole Anthropic configuration, which a session on the harness must not read.
HARNESS_GATEWAY = {"OPENAI_BASE_URL": "https://gateway.invalid/v1", "OPENAI_API_KEY": "gateway-key"}
CLAUDE_SIDE = {
    "ANTHROPIC_BASE_URL": "https://claude.invalid",
    "ANTHROPIC_API_KEY": "claude-key",
    "CLAUDE_MODEL": "claude-opus-5-5",
}
GATEWAY_MESSAGES = {"ANTHROPIC_BASE_URL": "https://gateway.invalid", "ANTHROPIC_API_KEY": "gateway-key"}


def _answering(monkeypatch: pytest.MonkeyPatch, usage: object) -> list[AnthropicCompletionRequest]:
    asked: list[AnthropicCompletionRequest] = []

    async def transport(
        *, request: AnthropicCompletionRequest, env: object = None, component: str = "", operation: str = ""
    ) -> AnthropicMessageResult:
        asked.append(request)
        return AnthropicMessageResult(text="reply", stop_reason="end_turn", usage=usage)

    monkeypatch.setattr(llm, "aanthropic_completion", transport)
    return asked


async def test_the_completion_returns_the_reply_text_its_tokens_and_their_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _answering(
        monkeypatch,
        {"input_tokens": 40, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 60, "output_tokens": 25},
    )

    reply = await llm.anthropic_completion(CALL, component="c", operation="judge")("sys", "user")

    tokens = TokenCounts(input=40, output=25, cache_read=900, cache_write=60)
    assert reply == CompletionReply("reply", tokens, price_of(MODEL).cost_usd(tokens), "end_turn")
    assert reply.cost_usd == pytest.approx((40 * 2 + 25 * 10 + 900 * 0.1 + 60 * 2.5) / 1e6)
    (request,) = asked
    assert (request.model, request.system, list(request.messages)) == (
        MODEL,
        "sys",
        [{"role": "user", "content": "user"}],
    )


async def test_a_reply_may_take_as_long_as_the_caller_allows_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The read timeout is the caller's: a judgement is a sentence, a resolved patch is a whole unified diff."""

    asked = _answering(monkeypatch, {})

    await llm.anthropic_completion(CALL, component="c", operation="judge")("sys", "user")
    await llm.anthropic_completion(
        CALL, component="c", operation="patch_resolve", read_seconds=llm.MB_RESOLVER_READ_TIMEOUT_SECONDS
    )("sys", "user")

    judge, resolver = asked
    assert judge.timeout_s == llm.MB_LLM_READ_TIMEOUT_SECONDS
    assert resolver.timeout_s == llm.MB_RESOLVER_READ_TIMEOUT_SECONDS > llm.MB_LLM_READ_TIMEOUT_SECONDS
    assert (judge.timeout.read, resolver.timeout.read) == (judge.timeout_s, resolver.timeout_s)
    assert judge.timeout.connect == resolver.timeout.connect == llm.MB_LLM_CONNECT_TIMEOUT_SECONDS


async def test_a_reply_may_be_as_long_as_the_caller_allows_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The output cap is the caller's too: a resolved patch can be many times as long as a judgement."""

    asked = _answering(monkeypatch, {})

    await llm.anthropic_completion(CALL, component="c", operation="judge")("sys", "user")
    await llm.anthropic_completion(
        CALL, component="c", operation="patch_resolve", max_tokens=llm.MB_RESOLVER_MAX_TOKENS
    )("sys", "user")

    judge, resolver = asked
    assert judge.max_tokens == llm.COMPLETION_MAX_TOKENS < resolver.max_tokens == llm.MB_RESOLVER_MAX_TOKENS


async def test_cache_writes_split_by_lifetime_are_priced_at_their_own_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    _answering(
        monkeypatch,
        {
            "input_tokens": 10,
            "cache_creation_input_tokens": 300,
            "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
            "output_tokens": 5,
        },
    )

    reply = await llm.anthropic_completion(CALL, component="c", operation="judge")("sys", "user")

    assert reply.tokens == TokenCounts(input=10, output=5, cache_write=100, cache_write_1h=200)
    assert reply.cost_usd == pytest.approx((10 * 2 + 5 * 10 + 100 * 2.5 + 200 * 4) / 1e6)


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": None, "output_tokens": -1}])
async def test_a_reply_without_usable_counts_used_no_tokens(monkeypatch: pytest.MonkeyPatch, usage: object) -> None:
    _answering(monkeypatch, usage)

    reply = await llm.anthropic_completion(CALL, component="c", operation="judge")("sys", "user")

    assert reply == CompletionReply("reply", TokenCounts(), 0.0, "end_turn")


async def test_a_model_the_price_sheet_does_not_list_replies_with_its_tokens_and_no_cost(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _answering(monkeypatch, {"input_tokens": 40, "cache_read_input_tokens": 900, "output_tokens": 25})

    reply = await llm.anthropic_completion(SingleCall("glm-5-3"), component="c", operation="judge")("sys", "user")

    assert reply == CompletionReply("reply", TokenCounts(input=40, output=25, cache_read=900), None, "end_turn")
    assert "judge runs on glm-5-3, which the price sheet does not list" in caplog.text


class _Usages:
    def __init__(self) -> None:
        self.recorded: list[LlmUsage] = []

    async def record_llm_usage(self, usage: LlmUsage) -> LlmUsageRecord:
        self.recorded.append(usage)
        return LlmUsageRecord(f"u{len(self.recorded)}", 0.0, usage)


async def test_a_recorded_completion_writes_each_reply_s_cost_as_the_scheduler_s_own() -> None:
    usages = _Usages()
    failing = True

    async def resolver(system: str, user: str) -> CompletionReply:
        if failing:
            raise CompletionFailed("patch_resolve call failed")
        return CompletionReply("r", TokenCounts(input=7, output=3, cache_read=50), 0.25)

    recorded = llm.recorded(resolver, usages, UsageSource.RESOLVER)
    with pytest.raises(CompletionFailed):
        await recorded("sys", "user")
    failing = False
    assert (await recorded("sys", "user")).text == "r"

    assert usages.recorded == [LlmUsage("", UsageSource.RESOLVER, 0.25, TokenCounts(input=7, output=3, cache_read=50))]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("anthropic messages status=529"),
        httpx.ReadTimeout("slow"),
        TimeoutError("slow"),
        OSError("reset"),
        ClaudeSDKError("cli exited"),
    ],
)
async def test_every_transport_failure_is_a_completion_failure(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    async def transport(**kwargs: object) -> AnthropicMessageResult:
        raise error

    monkeypatch.setattr(llm, "aanthropic_completion", transport)

    with pytest.raises(CompletionFailed, match=type(error).__name__):
        await llm.anthropic_completion(CALL, component="c", operation="judge")("sys", "user")


async def test_a_bug_is_not_a_completion_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    async def transport(**kwargs: object) -> AnthropicMessageResult:
        raise KeyError("bug")

    monkeypatch.setattr(llm, "aanthropic_completion", transport)

    with pytest.raises(KeyError):
        await llm.anthropic_completion(CALL, component="c", operation="judge")("sys", "user")


def test_the_deepseek_harness_asks_its_single_questions_of_its_own_gateway_and_model() -> None:
    harness = BACKENDS["deepseek"]

    assert harness.single_call({**HARNESS_GATEWAY, **CLAUDE_SIDE}) == SingleCall(
        DEFAULT_DEEPSEEK_HARNESS_MODEL, GATEWAY_MESSAGES
    )
    assert harness.single_call({**HARNESS_GATEWAY, "DSH_MODEL": "deepseek-v4-pro"}).model == "deepseek-v4-pro"


def test_a_deepseek_harness_without_a_gateway_serves_no_single_question() -> None:
    with pytest.raises(BackendUnavailable, match="cannot reach a model.*OPENAI_"):
        BACKENDS["deepseek"].single_call({"CLAUDE_MODEL": "claude-opus-5-5"})


@pytest.mark.parametrize("backend", ["claude", "codex"])
def test_claude_and_codex_ask_their_single_questions_on_the_anthropic_line(backend: str) -> None:
    assert BACKENDS[backend].single_call({**HARNESS_GATEWAY, **CLAUDE_SIDE}) == SingleCall("claude-opus-5-5")


async def test_a_question_is_asked_where_its_call_says(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, object]] = []

    async def transport(
        *, request: AnthropicCompletionRequest, env: object = None, component: str = "", operation: str = ""
    ) -> AnthropicMessageResult:
        sent.append((request.model, env))
        return AnthropicMessageResult(text="reply", stop_reason="end_turn", usage={})

    monkeypatch.setattr(llm, "aanthropic_completion", transport)

    for call in (BACKENDS["deepseek"].single_call(HARNESS_GATEWAY), CALL):
        await llm.anthropic_completion(call, component="c", operation="judge")("sys", "user")

    assert sent == [(DEFAULT_DEEPSEEK_HARNESS_MODEL, GATEWAY_MESSAGES), (MODEL, None)]
