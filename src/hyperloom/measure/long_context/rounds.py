# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The pass of the check: one server of the test's own launch answers every prompt, and what it answered is recorded.

The server is the test's own, which the backend gives (:class:`PassHost`); the check boots none. This module
owns the order, the time budget and what is recorded. A launch that serves less context than the prompts need is refused
before a prompt is sent; a server that cannot be reached, a request that fails
and a phase cap that leaves prompts unsent each end the check ``incomplete`` with the reason, never as a pass.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

from hyperloom.contracts.long_context import LONG_CONTEXT_HELD, PROMPT_ERROR, PROMPT_NOT_RUN, PROMPT_OK
from hyperloom.measure.long_context.client import CompletionError, complete_text, discover_model, request_timeout
from hyperloom.measure.long_context.outputs import OutputsFile, PromptEntry, RunFacts, read_outputs, write_outputs
from hyperloom.measure.long_context.plan import LongContextPlan
from hyperloom.measure.long_context.prompts import Prompt

__all__ = ["CheckServer", "PassFailed", "PassHost", "Serving", "model_of", "run_long_context"]

log = logging.getLogger(__name__)

_PHASE_CAP = "the phase cap ended the check before every prompt was sent"
_REQUEST_CAP = "the phase cap ended this prompt's request"


class PassFailed(Exception):
    """A server that could not be reached; the message is the reason recorded for it."""


@dataclass(frozen=True)
class Serving:
    """A running server: where it listens, and the model name to fall back on when it does not list its own."""

    base_url: str
    model: str = ""


class PassHost(Protocol):
    """Gives a check the test's own server; it starts no server of its own."""

    async def start(self, index: int, deadline: float) -> Serving:
        """The server of process ``index`` (the test's own: 0), to answer before ``deadline`` (a ``time.monotonic()``
        instant).

        Raises:
            PassFailed: There is no server to ask.
        """

    async def stop(self) -> None:
        """Release what ``start`` gave; called after every start, also one that raised."""

    def should_stop(self) -> bool:
        """Whether the run is being stopped, so the check is to end."""


def model_of(serving: Serving, deadline: float) -> str:
    """The model the server lists, else the name ``serving`` falls back on.

    Raises:
        CompletionError: The server lists no model and ``serving`` names none.
    """
    try:
        return discover_model(serving.base_url, request_timeout(deadline))
    except CompletionError:
        if serving.model:
            return serving.model
        raise


def _unanswered(prompt: Prompt, status: str, reason: str, seconds: float = 0.0) -> PromptEntry:
    return PromptEntry(prompt.id, prompt.task, prompt.references, prompt.tokens, status, reason, seconds=seconds)


def _ask(plan: LongContextPlan, serving: Serving, model: str, deadline: float, prompt: Prompt) -> PromptEntry:
    """One prompt's entry: answered, failed, or not sent because the deadline had passed."""
    began = time.monotonic()
    if began >= deadline:
        return _unanswered(prompt, PROMPT_NOT_RUN, _PHASE_CAP)
    try:
        answer = complete_text(
            serving.base_url,
            model,
            prompt.text,
            max_new_tokens=plan.max_new_tokens,
            timeout_sec=request_timeout(deadline),
        )
    except CompletionError as exc:
        reason = _REQUEST_CAP if time.monotonic() >= deadline else str(exc)
        return _unanswered(prompt, PROMPT_ERROR, reason, time.monotonic() - began)
    return PromptEntry(
        prompt.id, prompt.task, prompt.references, prompt.tokens, PROMPT_OK, "", answer.text, answer.finish_reason,
        answer.prompt_tokens, time.monotonic() - began,
    )  # fmt: skip


def _ask_all(plan: LongContextPlan, prompts: Sequence[Prompt], serving: Serving, deadline: float) -> list[PromptEntry]:
    """Every prompt's entry, ``plan.concurrency`` requests at a time, in the order of ``prompts``."""
    model = model_of(serving, deadline)
    with ThreadPoolExecutor(max_workers=plan.concurrency) as pool:
        return list(pool.map(lambda prompt: _ask(plan, serving, model, deadline, prompt), prompts))


def _too_short(plan: LongContextPlan, served: int | None) -> str:
    if served is None or served >= plan.needed_context:
        return ""
    return (
        f"served context too short: the launch serves {served} tokens, the check needs {plan.needed_context} "
        f"({plan.length} for the prompt and {plan.needed_context - plan.length} for the answer); build the set with "
        f"--served-context {served}"
    )


class _Answered(NamedTuple):
    """What a server gave the check: the entries, why it ended early (or ``""``) and the seconds the server took to come up."""

    entries: list[PromptEntry]
    stopped: str
    boot_seconds: float


async def _answered(plan: LongContextPlan, prompts: Sequence[Prompt], host: PassHost, deadline: float) -> _Answered:
    """Start the server, ask it every prompt before ``deadline`` (a ``time.monotonic()`` instant) and stop it."""
    started = time.monotonic()
    try:
        serving = await host.start(0, deadline)
        booted = time.monotonic() - started
        entries = await asyncio.to_thread(_ask_all, plan, prompts, serving, deadline)
    except (PassFailed, CompletionError) as exc:
        return _Answered([], str(exc), time.monotonic() - started)
    except Exception as exc:  # an unforeseen end is the check's incomplete, not the test's failure
        log.warning("the long-context check ended on an unforeseen error; it is incomplete", exc_info=True)
        return _Answered([], f"{type(exc).__name__} while running the check", time.monotonic() - started)
    finally:
        await host.stop()
    unsent = any(entry.status == PROMPT_NOT_RUN for entry in entries)
    return _Answered(entries, _PHASE_CAP if unsent else "", booted)


@dataclass(frozen=True)
class CheckServer:
    """The server a check asks, as its outputs file records it: the context its launch serves (``None`` when it states
    none) and which server it is (``LONG_CONTEXT_SERVERS``: the test's held one unless said otherwise)."""

    served_context: int | None
    kind: str = LONG_CONTEXT_HELD


async def run_long_context(
    plan: LongContextPlan, prompts: Sequence[Prompt], host: PassHost, output_dir: Path, *, server: CheckServer
) -> OutputsFile:
    """Start one server, ask it every prompt, write ``outputs.json`` below ``output_dir`` and return what was written.

    ``server`` is the server ``host`` gives: a launch that serves less context than ``plan.needed_context`` starts no
    server.
    """
    served_context = server.served_context
    started = time.monotonic()
    stopped = _too_short(plan, served_context)
    if not stopped and host.should_stop():
        stopped = "the run was stopped"
    answered = _Answered([], stopped, 0.0)
    if not stopped:
        answered = await _answered(plan, prompts, host, started + plan.phase_cap_sec)
    entries = answered.entries or [_unanswered(prompt, PROMPT_NOT_RUN, answered.stopped) for prompt in prompts]
    spent = max(0.0, time.monotonic() - started - answered.boot_seconds)
    facts = RunFacts(served_context, answered.stopped, answered.boot_seconds, spent, server.kind)
    write_outputs(output_dir, plan, entries, facts)
    return read_outputs(output_dir)
