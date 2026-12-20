# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The shared stand-ins for the agent (arbor/tests/fake_agent.py), which many test files rely on: what FakeAgent
answers and refuses, and what FakeSDK records and plays. A fake that answered a turn it should refuse would let a
test pass on a loop that ran the wrong turns."""

from __future__ import annotations

import asyncio
import sys

import pytest

from arbor.policy import claude_loop
from arbor.tests.fake_agent import FakeAgent, FakeSDK, Msg


def _turn(label="agent", **kw):
    return asyncio.run(claude_loop._run_claude("the prompt", "/ws", ["Bash"], label=label, **kw))


def test_the_fake_agent_answers_each_label_and_records_each_turn(monkeypatch):
    agent = FakeAgent(monkeypatch, agent=["DONE: a", "DONE: b"], critic=lambda prompt, **kw: f"saw {prompt}")
    asked = claude_loop._Asks(skills=["k"])
    assert _turn() == "DONE: a" and _turn("critic", asks=asked) == "saw the prompt" and _turn() == "DONE: b"
    assert [lab for lab, _p, _asks in agent.calls] == ["agent", "critic", "agent"]
    assert agent.calls[1][2] == asked and agent.prompts("critic") == ["the prompt"]
    assert agent.calls[0][2] is claude_loop._ASKS_NOTHING, "a turn that said none asked nothing"


def test_the_fake_agent_fails_a_turn_it_was_not_given(monkeypatch):
    FakeAgent(monkeypatch, agent=["DONE: a"])
    with pytest.raises(AssertionError, match="an unexpected bench turn ran"):
        _turn("bench")
    _turn()
    with pytest.raises(AssertionError, match="more agent turns ran than the test gave answers for"):
        _turn()


def test_the_fake_agent_s_default_answers_every_other_label(monkeypatch):
    agent = FakeAgent(monkeypatch, default="DECISION: UPHOLD", agent="DONE: a")
    assert _turn() == "DONE: a" and _turn("critic") == "DECISION: UPHOLD" and _turn("anything") == "DECISION: UPHOLD"
    assert len(agent.calls) == 3


def test_the_fake_agent_raises_what_it_is_given_and_awaits_a_slow_turn(monkeypatch):
    async def slow(prompt, **kw):
        await asyncio.sleep(0)
        return "late"

    FakeAgent(monkeypatch, agent=RuntimeError("the CLI died"), bench=slow)
    with pytest.raises(RuntimeError, match="the CLI died"):
        _turn()
    assert _turn("bench") == "late"


def test_an_answer_is_told_its_label_and_the_fake_stands_in_where_it_is_asked_to(monkeypatch):
    from arbor import master
    agent = FakeAgent(monkeypatch, into=(master,), default=lambda prompt, label, **kw: f"{label} answered")
    assert asyncio.run(master._run_claude("p", "/ws", ["Bash"], label="merge:c1")) == "merge:c1 answered"
    assert agent.calls[0][0] == "merge:c1"


def test_a_keyword_the_turn_does_not_take_is_refused_by_the_turn_and_by_its_stand_in(monkeypatch):
    """The turn once took any keyword and dropped it without a word, and so did its stand-in: a call that
    said ``dirs`` beside the prompt, where the turn takes it in ``asks``, ran, and the turn had none."""
    with pytest.raises(TypeError, match="dirs"):
        _turn(dirs=["/s"])
    agent = FakeAgent(monkeypatch, default="DONE: a")
    with pytest.raises(TypeError, match="dirs"):
        _turn(dirs=["/s"])
    assert agent.calls == [] and _turn(asks=claude_loop._Asks(dirs=["/s"])) == "DONE: a"
    assert agent.calls[0][2].dirs == ["/s"]


def test_the_fake_sdk_plays_its_turns_in_order_and_records_what_each_was_given(monkeypatch):
    def custom(prompt, options):
        async def stream():
            yield Msg(f"custom {options.cwd}")
        return stream()

    sdk = FakeSDK(monkeypatch, [["one", Msg("two")], custom])
    assert "claude_agent_sdk" in sys.modules and sys.modules["claude_agent_sdk"] is sdk.module
    nothing = claude_loop._ASKS_NOTHING
    assert asyncio.run(claude_loop._run_claude_once("p1", "/a", ["Bash"], "agent", nothing)) == "one\ntwo"
    assert asyncio.run(claude_loop._run_claude_once("p2", "/b", ["Bash"], "agent", nothing)) == "custom /b"
    assert asyncio.run(claude_loop._run_claude_once("p3", "/c", ["Bash"], "agent", nothing)) == "", "no more turns"
    assert sdk.prompts == ["p1", "p2", "p3"] and [o.cwd for o in sdk.options] == ["/a", "/b", "/c"]


def test_a_named_turn_plays_its_steps_and_raises_a_fresh_error_each_time(monkeypatch):
    def exits(options):
        raise RuntimeError("exit 1")

    sdk = FakeSDK(monkeypatch, ["boom", "boom", "plain words"], named={"boom": [Msg("half"), exits]})
    errors = []
    for _ in range(2):
        with pytest.raises(RuntimeError) as raised:
            asyncio.run(claude_loop._run_claude_once("p", "/a", ["Bash"], "agent", claude_loop._ASKS_NOTHING))
        errors.append(raised.value)
    assert errors[0] is not errors[1] and all(e.arbor_started for e in errors)
    assert asyncio.run(claude_loop._run_claude_once("p", "/a", ["Bash"], "agent",
                                                    claude_loop._ASKS_NOTHING)) == "plain words"
    assert len(sdk.prompts) == 3


def test_the_fake_sdk_without_an_option_is_an_older_sdk(monkeypatch):
    sdk = FakeSDK(monkeypatch, without=("env", "model"))
    assert set(sdk.Options.__dataclass_fields__).isdisjoint({"env", "model"})
    assert {"cwd", "hooks", "skills"} <= set(sdk.Options.__dataclass_fields__)
