# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One stand-in for the agent, shared by the tests (round 1 of the component tests counted 13 copies of a fake
``_run_claude`` and 6 of a fake ``claude_agent_sdk``).

- :class:`FakeSDK` is a ``claude_agent_sdk`` of the names Arbor imports: ``ClaudeAgentOptions`` (a dataclass, so Arbor
  reads which options this SDK has from its fields), ``query`` (plays one scripted turn per call) and ``HookMatcher``.
  Installed, it drives the real ``claude_loop._run_claude`` and ``_run_claude_once``.
- :class:`FakeAgent` stands in for ``claude_loop._run_claude`` itself and answers each turn by its label, for tests of
  what the loop does with the answers.

Neither sleeps, starts a process or needs a network.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys
import types
from typing import Any

#: Every option Arbor may pass to ``ClaudeAgentOptions`` (arbor/policy/claude_loop/ ``_run_claude_once``). An SDK
#: without some of them is made with ``FakeSDK(without=...)``: Arbor then runs the turn as an older SDK allows.
OPTIONS = (
    "cwd",
    "allowed_tools",
    "permission_mode",
    "stderr",
    "add_dirs",
    "disallowed_tools",
    "setting_sources",
    "skills",
    "plugins",
    "env",
    "model",
    "hooks",
)


class Text:
    """A text block of a message: the agent's words."""

    def __init__(self, text: str):
        self.text = text


class Tool:
    """A tool call block of a message."""

    def __init__(self, name: str, **given):
        self.name, self.input = name, given


class Msg:
    """One message of a turn, as the SDK streams it: blocks, the model that wrote it, and the result fields."""

    def __init__(
        self,
        *blocks,
        model: str | None = "claude-test",
        parent: str | None = None,
        is_error: bool = False,
        result: str | None = None,
        subtype: str | None = None,
        data: dict | None = None,
    ):
        self.content = [Text(b) if isinstance(b, str) else b for b in blocks]
        self.model, self.parent_tool_use_id = model, parent
        self.is_error, self.result, self.subtype, self.data = is_error, result, subtype, data


def error_result(text: str) -> Msg:
    """The CLI's own error result (no blocks): ``is_error`` with the text as its result."""
    msg = Msg(is_error=True, result=text)
    del msg.content
    return msg


def init(skills: list[str]) -> Msg:
    """The SDK's ``init`` system message: the skills the CLI discovered."""
    msg = Msg(subtype="init", data={"skills": list(skills)})
    del msg.content
    return msg


class FakeSDK:
    """A ``claude_agent_sdk`` whose ``query`` plays ``turns``, one per call, in order.

    A turn is a list of steps, played in order: a :class:`Msg` (or a plain string, a message of that text) is
    yielded; an exception is raised; a callable is called with the turn's options (to write a line to its
    ``stderr``, say). A turn may also be one callable ``(prompt, options)`` that returns the async iterator itself,
    or a name: the steps ``named`` gives it (a callable step there can raise, so each play raises a fresh error);
    a name ``named`` lacks is one message of that text. ``options`` and ``prompts`` record what each turn was
    given."""

    def __init__(
        self,
        monkeypatch,
        turns: list | None = None,
        without: tuple[str, ...] = (),
        named: dict[str, list] | None = None,
    ):
        self.turns: list = list(turns or [])
        self.named = dict(named or {})
        self.options: list = []
        self.prompts: list[str] = []
        self.matchers: list = []
        sdk = self
        fields = [(name, Any, dataclasses.field(default=None)) for name in OPTIONS if name not in without]
        self.Options = dataclasses.make_dataclass(
            "ClaudeAgentOptions", fields, namespace={"__post_init__": lambda made: sdk.options.append(made)}
        )

        class HookMatcher:
            def __init__(self, matcher=None, hooks=None):
                self.matcher, self.hooks = matcher, list(hooks or [])
                sdk.matchers.append(self)

        self.module = types.SimpleNamespace(ClaudeAgentOptions=self.Options, query=self._query, HookMatcher=HookMatcher)
        monkeypatch.setitem(sys.modules, "claude_agent_sdk", self.module)
        monkeypatch.delenv("ARBOR_AGENT_BACKEND", raising=False)

    def _query(self, prompt: str, options):
        self.prompts.append(prompt)
        turn = self.turns.pop(0) if self.turns else []
        if isinstance(turn, str):
            turn = self.named.get(turn, [turn])
        if callable(turn):
            return turn(prompt, options)
        return self._play(turn, options)

    @staticmethod
    async def _play(steps: list, options):
        for step in steps:
            if isinstance(step, BaseException):
                raise step
            if callable(step):
                step(options)
            else:
                yield Msg(step) if isinstance(step, str) else step


#: ``FakeAgent``'s ``default`` when none is given: a label with no answer fails the test.
NO_DEFAULT = object()


class FakeAgent:
    """``claude_loop._run_claude``, answering by the turn's label (``agent``, ``critic``, ``server``, ``bench`` ...).

    An answer is a string (the turn's output), an exception (raised), a callable ``(prompt, label=..., asks=...)``
    returning the output (or an awaitable of it: a turn that takes its time), or a list of those, one per turn of that
    label, in order. ``default`` answers every other label; without it, a label with no answer fails the test: the
    loop ran a turn it was not expected to. ``calls`` records ``(label, prompt, asks)`` for each turn: ``asks`` is
    what the turn asked beside its prompt (claude_loop's ``_Asks``), the value with every default for a turn that
    said none. It takes the turn's own parameters and no other: a keyword the turn does not take is refused here
    too. ``into``: the modules whose ``_run_claude`` it stands in for (arbor.master imports its own name). With
    none, the loop's: claude_loop is a package, and a turn is started by a function of one of four of its parts,
    each of which looks the name up in its own part; another module reads it through the package's entry."""

    def __init__(self, monkeypatch, default: Any = NO_DEFAULT, into: tuple = (), **answers):
        from arbor.policy import claude_loop

        self.answers: dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, v in answers.items()}
        self.default = default
        self.calls: list[tuple[str, str, Any]] = []
        self.asks_nothing = claude_loop._ASKS_NOTHING
        for module in into:
            monkeypatch.setattr(module, "_run_claude", self._run)
        if not into:
            monkeypatch.setattr(claude_loop, "_run_claude", self._run)  # read through it: arbor/triggers.py
            monkeypatch.setattr(claude_loop.propose, "_run_claude", self._run)  # the proposing turn
            monkeypatch.setattr(claude_loop.serve, "_run_claude", self._run)  # the server's turn
            monkeypatch.setattr(claude_loop.measure, "_run_claude", self._run)  # the bench turn
            monkeypatch.setattr(claude_loop.ruling, "_run_claude", self._run)  # the critic's turn

    def prompts(self, label: str = "agent") -> list[str]:
        return [prompt for lab, prompt, _asks in self.calls if lab == label]

    async def _run(self, prompt, cwd, allowed_tools, label="agent", asks=None):
        asks = self.asks_nothing if asks is None else asks
        self.calls.append((label, prompt, asks))
        if label not in self.answers and self.default is NO_DEFAULT:
            raise AssertionError(f"an unexpected {label} turn ran")
        answer = self.answers.get(label, self.default)
        if isinstance(answer, list):
            if not answer:
                raise AssertionError(f"more {label} turns ran than the test gave answers for")
            answer = answer.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            answer = answer(prompt, label=label, asks=asks)
        if inspect.isawaitable(answer):
            answer = await answer
        return answer
