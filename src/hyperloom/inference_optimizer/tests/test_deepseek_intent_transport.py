# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DeepSeek Harness intent transport: an envelope no schema is holding the model to."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom_common.llm import deepseek_session
from hyperloom_common.llm.deepseek_session import (
    DeepSeekSession,
    DeepSeekSessionError,
    DeepSeekSessionResult,
    DeepSeekSessionUnavailableError,
    compaction_usage,
    normalize_run_result,
    usage_from_events,
)


@pytest.fixture(autouse=True)
def _private_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the harness home every session writes its patches into out of the real home."""
    monkeypatch.setenv("HOME", str(tmp_path))


_KERNEL_REQUEST_PAYLOAD = {
    "target_agent": "kernel_agent",
    "kind": "run_optimization",
    "kernel_id": "k001",
    "backend": "forge",
}


def _reply(intent_type: str, payload: dict[str, Any]) -> str:
    """Render the envelope the output contract asks the model for."""
    return json.dumps({"intents": [{"intent_type": intent_type, "payload": json.dumps(payload)}]})


def _stub_turn(
    monkeypatch: pytest.MonkeyPatch,
    result: DeepSeekSessionResult | BaseException,
) -> dict[str, Any]:
    """Replace the SDK session with a recorder returning ``result``."""
    captured: dict[str, Any] = {"resets": 0}

    async def _start(session: DeepSeekSession) -> None:
        captured["instructions"] = session.instructions

    async def _turn(session: DeepSeekSession, prompt: str, *, timeout_sec: float) -> DeepSeekSessionResult:
        captured["prompt"] = prompt
        captured["timeout_sec"] = timeout_sec
        captured["instructions"] = session.instructions
        if isinstance(result, BaseException):
            raise result
        return result

    async def _aclose(session: DeepSeekSession) -> None:
        captured["closed"] = True

    def _reset(session: DeepSeekSession) -> None:
        captured["resets"] += 1

    monkeypatch.setattr(DeepSeekSession, "start", _start)
    monkeypatch.setattr(DeepSeekSession, "turn", _turn)
    monkeypatch.setattr(DeepSeekSession, "aclose", _aclose)
    monkeypatch.setattr(DeepSeekSession, "reset_conversation", _reset)
    return captured


def _stub_turns(monkeypatch: pytest.MonkeyPatch, results: list[DeepSeekSessionResult]) -> list[str]:
    """Replace the SDK session with one replying ``results`` in order; returns the prompts it was sent."""
    prompts: list[str] = []
    _stub_turn(monkeypatch, DeepSeekSessionResult(text=""))

    async def _turn(session: DeepSeekSession, prompt: str, *, timeout_sec: float) -> DeepSeekSessionResult:
        prompts.append(prompt)
        return results[len(prompts) - 1]

    monkeypatch.setattr(DeepSeekSession, "turn", _turn)
    return prompts


# The reply shapes a model can emit when nothing enforces a schema.


# What the harness is told, given it has no field for a system prompt.


# Failures the harness reports without failing the call.


def test_a_spent_output_cap_is_surfaced_rather_than_read_as_silence() -> None:
    """``max-tokens`` completes the run, so an unexamined result looks like no reply."""
    result = normalize_run_result(SimpleNamespace(final_response="", finish_reason="max-tokens", events=[]), "s1")
    assert "output token cap" in result.error


def test_a_turn_end_error_is_quoted_in_the_result() -> None:
    """The reason the harness gives is more useful than the finish_reason alone."""
    events = [{"type": "turn/end", "data": {"reason": {"error": {"code": "E_AUTH", "message": "bad key"}}}}]
    result = normalize_run_result(SimpleNamespace(final_response="", finish_reason="error", events=events), "s1")
    assert result.error == "E_AUTH: bad key"


# What the runtime is started with.


def _pin_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure exactly one OpenAI-compatible gateway; a session cannot start without one."""
    for key in _GATEWAY_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-key")


class _FakeHarnessError(Exception):
    """Stands in for ``deepseek_harness.errors.HarnessError``."""


def _install_fake_sdk(monkeypatch: pytest.MonkeyPatch, harness_cls: type) -> None:
    """Replace the SDK module with one whose harness class is ``harness_cls``."""
    sdk = SimpleNamespace(DeepSeekHarness=harness_cls, errors=SimpleNamespace(HarnessError=_FakeHarnessError))
    monkeypatch.setattr(deepseek_session, "load_harness_sdk", lambda: sdk)


def _capture_harness_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the SDK with one whose harness records its construction kwargs."""
    captured: dict[str, Any] = {}

    class _Harness:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def start(self) -> None:
            captured["started"] = True

    _install_fake_sdk(monkeypatch, _Harness)
    return captured


async def test_an_unset_effort_starts_the_runtime_at_a_level_it_accepts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The harness refuses an empty effort at initialization, before any prompt runs."""
    _pin_gateway(monkeypatch)
    captured = _capture_harness_kwargs(monkeypatch)
    await DeepSeekSession(cwd=tmp_path, model="deepseek-v4-flash").start()

    assert captured["reasoning_effort"] in {"low", "high", "max"}


async def test_an_effort_the_harness_lacks_is_rounded_up_to_one_it_has(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``medium`` is not a harness level; asking for more deliberation must not yield less."""
    _pin_gateway(monkeypatch)
    captured = _capture_harness_kwargs(monkeypatch)
    await DeepSeekSession(cwd=tmp_path, model="deepseek-v4-flash", reasoning_effort="medium").start()

    assert captured["reasoning_effort"] == "high"


async def test_the_runtime_compacts_at_a_quarter_of_the_model_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The harness compacts at 80% of a DeepSeek model's 1M-token window by default.

    Every model step resends the whole conversation, so a long session carried
    about 700K tokens on each request before it compacted once.
    """
    import yaml

    _pin_gateway(monkeypatch)
    captured = _capture_harness_kwargs(monkeypatch)
    await DeepSeekSession(cwd=tmp_path, model="deepseek-v4-flash").start()

    patch = next(p for p in captured["patches"] if Path(p).name == "hyperloom-compaction.yml")
    rows = {row["id"]: row for row in yaml.safe_load(Path(patch).read_text(encoding="utf-8"))}
    assert rows["compaction-basic"]["config"] == {"thresholdRatio": 0.25}


_GATEWAY_ENV_KEYS = (
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "LLM_GATEWAY_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_API_KEY",
)


async def test_the_gateway_reaches_the_harness_as_the_credential_its_adapter_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runtime reads DEEPSEEK_*; the gateway is configured on the OpenAI-compatible line."""
    _pin_gateway(monkeypatch)
    captured = _capture_harness_kwargs(monkeypatch)
    await DeepSeekSession(cwd=tmp_path, model="deepseek-v4-flash").start()

    assert captured["env"]["DEEPSEEK_BASE_URL"] == "https://gateway.invalid/v1"
    assert captured["env"]["DEEPSEEK_API_KEY"] == "gateway-key"


async def test_an_unconfigured_gateway_fails_at_start_not_at_the_first_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Otherwise every turn completes with MISSING_CREDENTIAL and reads as a model that said nothing."""
    for key in _GATEWAY_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    _capture_harness_kwargs(monkeypatch)
    with pytest.raises(DeepSeekSessionUnavailableError, match="OPENAI_BASE_URL"):
        await DeepSeekSession(cwd=tmp_path, model="deepseek-v4-flash").start()


class _RecordingHarness:
    """A harness that records its lifecycle; subclasses decide what ``run`` and ``start`` do."""

    instances: list[Any]

    def __init__(self, **_kwargs: Any) -> None:
        self.closed = False
        self.instances.append(self)

    def start(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def run(self, _body: str, *, session_id: str) -> Any:
        return SimpleNamespace(final_response="ok", finish_reason="completed", events=[], session_id=session_id)


def _recording_harness(monkeypatch: pytest.MonkeyPatch, **behaviour: Any) -> list[Any]:
    """Install a recording harness whose methods are overridden by ``behaviour``; return its instances."""
    instances: list[Any] = []
    namespace = {"instances": instances, **behaviour}
    _install_fake_sdk(monkeypatch, type("_Harness", (_RecordingHarness,), namespace))
    return instances


def _session(tmp_path: Path) -> DeepSeekSession:
    return DeepSeekSession(cwd=tmp_path, model="deepseek-v4-flash")


async def test_a_timed_out_turn_is_stopped_and_the_next_one_runs_on_a_fresh_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK has no per-turn cancel, so a timed-out turn keeps spending until its runtime is closed."""
    import threading

    _pin_gateway(monkeypatch)
    release = threading.Event()

    def _run(self: Any, _body: str, *, session_id: str) -> Any:
        if len(instances) == 1:
            release.wait(timeout=5)
        return SimpleNamespace(final_response="ok", finish_reason="completed", events=[], session_id=session_id)

    def _close(self: Any) -> None:
        self.closed = True
        release.set()

    instances = _recording_harness(monkeypatch, run=_run, close=_close)
    session = _session(tmp_path)
    await session.start()

    with pytest.raises(deepseek_session.DeepSeekSessionTimeoutError):
        await session.turn("slow", timeout_sec=0.05)
    assert instances[0].closed

    result = await session.turn("fast", timeout_sec=5)
    assert len(instances) == 2
    assert result.text == "ok"
    await session.aclose()


async def test_a_dead_runtime_is_closed_so_the_next_turn_does_not_write_to_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the runtime process is gone every later turn fails on the same write; only a new runtime recovers."""
    _pin_gateway(monkeypatch)

    def _run(self: Any, _body: str, *, session_id: str) -> Any:
        if len(instances) == 1:
            raise _FakeHarnessError("Failed to write to DeepSeek Harness runtime")
        return SimpleNamespace(final_response="ok", finish_reason="completed", events=[], session_id=session_id)

    instances = _recording_harness(monkeypatch, run=_run)
    session = _session(tmp_path)

    with pytest.raises(DeepSeekSessionError, match="Failed to write"):
        await session.turn("first", timeout_sec=5)
    assert instances[0].closed

    assert (await session.turn("second", timeout_sec=5)).text == "ok"
    assert len(instances) == 2
    await session.aclose()


async def test_a_cancelled_turn_stops_its_runtime_instead_of_leaving_it_spending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The coordinator cancels a turn with ``wait_for``; the abandoned thread would otherwise keep running and billing."""
    import asyncio
    import threading

    _pin_gateway(monkeypatch)
    entered = threading.Event()
    release = threading.Event()

    def _run(self: Any, _body: str, *, session_id: str) -> Any:
        entered.set()
        release.wait(timeout=5)
        return SimpleNamespace(final_response="late", finish_reason="completed", events=[], session_id=session_id)

    def _close(self: Any) -> None:
        self.closed = True
        release.set()

    instances = _recording_harness(monkeypatch, run=_run, close=_close)
    session = _session(tmp_path)
    task = asyncio.create_task(session.turn("slow", timeout_sec=30))
    while not entered.is_set():
        await asyncio.sleep(0.01)

    task.cancel()
    await asyncio.wait([task])
    assert task.cancelled()
    assert instances[0].closed


async def test_start_runs_the_handshake_so_a_bad_configuration_is_not_retried_as_transient(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK starts lazily, so constructing it proves nothing: a missing binary or a bogus model must fail here."""
    _pin_gateway(monkeypatch)

    def _start(self: Any) -> None:
        raise _FakeHarnessError("initialize refused model 'bogus'")

    instances = _recording_harness(monkeypatch, start=_start)
    with pytest.raises(DeepSeekSessionUnavailableError, match="initialize refused"):
        await _session(tmp_path).start()
    # The runtime the failed handshake spawned is stopped, not left running.
    assert instances[0].closed


# Token accounting.


def test_per_step_counts_are_summed_and_the_running_total_is_ignored() -> None:
    """``totalTokens`` is a turn-wide running total; summing it double-counts."""
    events = [
        {"type": "assistant/message", "data": {"usage": {"inputTokens": 100, "outputTokens": 5, "totalTokens": 105}}},
        {"type": "assistant/message", "data": {"usage": {"inputTokens": 110, "outputTokens": 7, "totalTokens": 222}}},
    ]
    usage = usage_from_events(events)
    assert usage["input_tokens"] == 210
    assert usage["output_tokens"] == 12
    assert "total_tokens" not in usage


def test_cache_writes_are_booked_as_cache_creation_input() -> None:
    """``inputTokens`` excludes both cache counters; dropping ``cacheWriteTokens`` leaves that spend off the ledger."""
    events = [
        {
            "type": "assistant/message",
            "data": {
                "usage": {"inputTokens": 3, "cacheReadTokens": 8253, "cacheWriteTokens": 4071, "totalTokens": 12384}
            },
        },
        {
            "type": "assistant/message",
            "data": {
                "usage": {"inputTokens": 3, "cacheReadTokens": 8253, "cacheWriteTokens": 7070, "totalTokens": 15400}
            },
        },
    ]
    usage = usage_from_events(events)
    assert usage["cache_creation_input_tokens"] == 4071 + 7070
    assert usage["cache_read_input_tokens"] == 8253 * 2


def test_the_context_peak_counts_the_cache_writes_of_the_request() -> None:
    events = [
        {
            "type": "assistant/message",
            "data": {"usage": {"inputTokens": 3, "cacheReadTokens": 8253, "cacheWriteTokens": 4071}},
        },
        {
            "type": "assistant/message",
            "data": {"usage": {"inputTokens": 3, "cacheReadTokens": 8253, "cacheWriteTokens": 7070}},
        },
    ]
    assert usage_from_events(events)["context_tokens_peak"] == 3 + 8253 + 7070


def test_the_context_peak_is_the_largest_single_step_request() -> None:
    """Each step resends the whole context; summing steps overstates it, and inputTokens alone omits the cache."""
    events = [
        {"type": "assistant/message", "data": {"usage": {"inputTokens": 100, "cacheReadTokens": 900}}},
        {"type": "assistant/message", "data": {"usage": {"inputTokens": 50, "cacheReadTokens": 1000}}},
    ]
    usage = usage_from_events(events)
    assert usage["context_tokens_peak"] == 1050
    assert usage["input_tokens"] == 150


def test_a_turn_reporting_no_usage_reports_no_fields() -> None:
    """Zeroed counts would be indistinguishable from a turn that really cost nothing."""
    assert usage_from_events([{"type": "tool/call", "data": {"name": "read"}}]) == {}


def test_a_compaction_s_summary_reports_the_tokens_of_its_own_model_call() -> None:
    spent = {"inputTokens": 4, "outputTokens": 1837, "cacheReadTokens": 17535, "cacheWriteTokens": 11864}
    summary = {"type": "compaction/summary", "data": {"model": "m", "usage": {**spent, "totalTokens": 31240}}}

    assert compaction_usage(summary) == {
        "input_tokens": 4,
        "output_tokens": 1837,
        "cache_read_input_tokens": 17535,
        "cache_creation_input_tokens": 11864,
    }
    # A compaction that only pruned called no model, and a step's reply is not a compaction's.
    assert compaction_usage({"type": "compaction/summary", "data": {"summary": []}}) is None
    assert compaction_usage({"type": "assistant/message", "data": {"usage": spent}}) is None
