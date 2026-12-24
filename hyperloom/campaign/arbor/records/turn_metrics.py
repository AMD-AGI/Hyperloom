# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What an agent's turn spent, read from the messages its SDK yields: the registry's ``agent.*`` metrics
(arbor/metrics.py), one record of each for a turn, written when the turn ends.

The turn loop (arbor/policy/claude_loop/) tells a ``Meter`` two things: that a start began (``start``), and each
message of a start as it is read (``saw``). Nothing here changes what a turn does or how it ends: no option of the
turn is touched, and nothing here raises into one.

- **A turn is all its starts.** A start that cannot reach its model is started again inside the same turn; the
  turn's records are summed over its starts, and ``agent.turn.starts_count`` says how many there were.
- **What counts.** Tokens: every model call of the turn, a sub-agent's included, since they are spent. Context:
  the turn's own calls only, since a sub-agent's context is another's. The CLI's own account of a failed API call
  (a message from the model ``<synthetic>``) is not a call.
- **Where the totals come from.** The CLI's result says what each model used since the start began
  (``model_usage``) and the seconds its calls took: it is the fullest account, and the turn's tokens are its sum
  over the starts, one record a model. A result without it (an older SDK) gives its own ``usage``, under the turn's
  model. A start that ended without a result (a kill, an error) is counted from its assistant messages, the latest
  usage of each message id; on an SDK whose messages carry no usage such a start counts no tokens, which is not a
  free turn.
- **A start can send more than one result.** A start whose sub-agents run in the background stops, and goes on
  when one of them ends: the CLI sends a result at each stop. ``model_usage`` and the API seconds are then the
  start's totals so far, in every one of them, so the start's latest result is its account and an earlier one is
  dropped. Added up, they counted a real turn with eight sub-agents eight times over. A result's plain ``usage``
  is that stop's alone, and is summed.
- **Compactions** are the CLI's own ``compact_boundary`` messages, counted as they are read.
- **What is not here.** A model call made outside a turn's own agent session: the knowledge reader's
  (arbor/knowledge/ask.py) and the evolve policy's own orchestrator's, which call the SDK themselves.
- **Where they go.** ``into`` names the session and the iteration whose turns are running; a turn outside an
  iteration (a trigger skill's, a skill conflict's merge) runs under ``metered`` with its session and carries no
  iteration unless its caller knows one.
- **What the turn said** goes the same way: the meter hands every message to the turn's account
  (arbor/records/account.py), and the turn's end writes its line to ``account.jsonl`` beside the metrics.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
import sys
import time

from arbor import metrics
from arbor.records import account

log = logging.getLogger(__name__)

#: The usage field for a call's input tokens.
_INPUT_TOKENS = "input_tokens"

SYNTHETIC_MODEL = "<synthetic>"
#: A model id's suffix in brackets, as a pin may carry it (``[1m]``).
_SUFFIX = re.compile(r"\[[^\]]*\]$")
#: The model's name where a start's result says tokens and no message named a model.
UNKNOWN_MODEL = "unknown"
#: The subtype of the message the CLI writes when it compacts the context.
COMPACTED = "compact_boundary"
_USAGE = (
    (_INPUT_TOKENS, "inputTokens"),
    ("output_tokens", "outputTokens"),
    ("cache_read_tokens", "cacheReadInputTokens"),
    ("cache_creation_tokens", "cacheCreationInputTokens"),
)
#: An assistant message's usage keys, by the metric's part.
_MESSAGE = {
    "input_tokens": _INPUT_TOKENS,
    "output_tokens": "output_tokens",
    "cache_read_tokens": "cache_read_input_tokens",
    "cache_creation_tokens": "cache_creation_input_tokens",
}

#: Where the running turns' metrics go: ``{"session": <dir>, "iteration": <n or None>}``; None: nowhere.
_TO: dict | None = None
_METER: contextvars.ContextVar = contextvars.ContextVar("arbor_turn_meter", default=None)
#: The scalars this process has written, so one is written again only when it changes.
_SAID: dict[tuple, object] = {}
#: Why the harness is ending the running turn itself, its work done (``harness_ends``); None otherwise. A plain
#: value and no context variable: turns never overlap in a process, and the task that is cancelled copied its
#: context when it was made.
_HARNESS_ENDS: str | None = None


def harness_ends(why: str) -> None:
    """The harness is about to end the running turn itself because its work is done (a bench turn whose output is
    written): the turn's account then says it ended ``done``, by the harness, and not that it was cut."""
    global _HARNESS_ENDS
    _HARNESS_ENDS = str(why)


def into(session_dir, iteration: int | None) -> None:
    """Name the session and the iteration whose turns are running, from now on."""
    global _TO
    # A caller with no iteration to name may say so with a number below zero (a trigger's command line does): the
    # label is then absent, as for None.
    known = iteration if isinstance(iteration, int) and not isinstance(iteration, bool) and iteration >= 0 else None
    _TO = {"session": str(session_dir), "iteration": known} if session_dir else None


@contextlib.contextmanager
def metered(session_dir, iteration: int | None = None):
    """For a turn outside an iteration's own: its metrics go to ``session_dir`` while it runs, and what was named
    before is named again after."""
    global _TO
    before = _TO
    into(session_dir, iteration)
    try:
        yield
    finally:
        _TO = before


def _number(value) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


class Meter:
    """One turn's account."""

    def __init__(self, label: str):
        self.label, self.began, self.starts = str(label), time.monotonic(), 0
        self.calls: dict = {}  # this start's: message id -> (usage, own, model)
        self.all_calls = 0  # every start's model calls
        self.by_model: dict[str, dict[str, float]] = {}
        self.api_s, self.compactions = 0.0, 0
        self.peak, self.peak_model, self.final = 0.0, None, 0.0
        self.windows: dict[str, float] = {}
        self.model, self.cli = None, None
        self.seen: set[str] = set()  # every model a message of the turn named, its sub-agents' included
        # This start's account so far: its latest result's per-model totals and API milliseconds (each result says
        # the start's whole), and the sum of the plain usage of its results (each says its own stop's).
        self.start_models: dict[str, dict[str, float]] | None = None
        self.start_plain: dict[str, float] = {}
        self.start_api_ms = 0.0
        self.said = account.Said(self.label)  # what the turn says (arbor/records/account.py)
        # An exception a caller was already handling when the turn began is not what ends the turn (``end``).
        self.outer = sys.exc_info()[1]

    def start(self) -> None:
        try:
            self._close_start()
        except Exception:  # a start is never held up by the account of the one before
            log.debug("the account of the start before was not closed", exc_info=True)
        self.starts += 1

    def _model(self, key: str) -> str:
        """The label for a model the CLI's result names. A pin may carry a suffix in brackets (a window's size) that
        the model's own messages do not: the result's key and the messages' model are then one model, and one label.
        Any model a message of the turn named counts, a sub-agent's too; two models are never made one."""
        bare = _SUFFIX.sub("", key)
        return bare if bare != key and bare in self.seen else key

    def saw(self, message) -> None:
        try:
            self._saw(message)
        except Exception:  # a message this SDK shapes otherwise is not counted, and the turn goes on
            log.debug("a turn's message was not counted", exc_info=True)
        self.said.saw(message)

    def _saw(self, message) -> None:
        subtype = getattr(message, "subtype", None)
        if subtype == "init":
            data = getattr(message, "data", None) or {}
            if isinstance(data, dict) and data.get("claude_code_version"):
                self.cli = str(data["claude_code_version"])
            return
        if subtype == COMPACTED:
            self.compactions += 1
            return
        if hasattr(message, "num_turns") or hasattr(message, "duration_api_ms"):  # the start's result
            # The start's totals so far, which a later result of the same start says again, and larger: the
            # latest stands for the start (``_close_start`` folds it), and nothing is added here.
            self.start_api_ms = _number(getattr(message, "duration_api_ms", 0))
            used = getattr(message, "model_usage", None)
            if isinstance(used, dict) and used:
                latest: dict[str, dict[str, float]] = {}
                for model, row in used.items():
                    if isinstance(row, dict):
                        self._totals(latest, self._model(str(model)), row)
                self.start_models = latest
            elif isinstance(getattr(message, "usage", None), dict) and message.usage:
                for part, key in _MESSAGE.items():  # this stop's own, so summed over the start's
                    self.start_plain[part] = self.start_plain.get(part, 0.0) + _number(message.usage.get(key))
            return
        self._called(message)

    def _totals(self, latest: dict, name: str, row: dict) -> None:
        """One model's row of a result, added to the start's totals under the model's label; the model's context
        window is kept where the row says it."""
        into_ = latest.setdefault(name, {})
        for part, key in _USAGE:
            into_[part] = into_.get(part, 0.0) + _number(row.get(key))
        if _number(row.get("contextWindow")) > 0:
            self.windows[name] = _number(row["contextWindow"])

    def _called(self, message) -> None:
        """A message of a model: one call, and the context it carried when the message is the turn's own."""
        model, usage = getattr(message, "model", None), getattr(message, "usage", None)
        if not isinstance(model, str) or not model or model == SYNTHETIC_MODEL:
            return
        self.seen.add(model)
        own = not getattr(message, "parent_tool_use_id", None)
        if own:
            self.model = model
        # The call is counted whether or not this SDK's messages carry usage: without it the tokens come from the
        # result, and the context is not known. A message without an id is counted as a call of its own.
        usage = usage if isinstance(usage, dict) else {}
        key = getattr(message, "message_id", None) or f"#{len(self.calls)}"
        self.calls[key] = (usage, own, model)
        if own and usage:
            context = sum(
                _number(usage.get(k)) for k in (_INPUT_TOKENS, "cache_read_input_tokens", "cache_creation_input_tokens")
            )
            self.final = context
            if context > self.peak:
                self.peak, self.peak_model = context, model

    def _close_start(self) -> None:
        """Fold the start that just ended: its calls are counted, and its tokens are its latest result's per-model
        totals, else the sum of its results' plain usage, else, when it left no result, its messages'."""
        self.all_calls += len(self.calls)
        self.api_s += self.start_api_ms / 1000.0
        if self.start_models is not None:
            for name, used in self.start_models.items():
                into_ = self.by_model.setdefault(name, {})
                for part, value in used.items():
                    into_[part] = into_.get(part, 0.0) + value
        elif self.start_plain:
            into_ = self.by_model.setdefault(self.model or UNKNOWN_MODEL, {})
            for part, value in self.start_plain.items():
                into_[part] = into_.get(part, 0.0) + value
        else:
            for usage, _own, model in self.calls.values():
                into_ = self.by_model.setdefault(model, {})
                for part, key in _MESSAGE.items():
                    into_[part] = into_.get(part, 0.0) + _number(usage.get(key))
        self.calls, self.start_models, self.start_plain, self.start_api_ms = {}, None, {}, 0.0

    def rows(self, iteration: int | None) -> list[tuple]:
        """The turn's records, as ``metrics.emit_many`` takes them."""
        self._close_start()
        base = {"iteration": iteration, "role": self.label}
        main = self.model or next(iter(self.by_model), None)
        out: list[tuple] = []
        for model, used in self.by_model.items():
            labels = {**base, "model": model}
            out += [(f"agent.turn.{part}", int(used.get(part, 0.0)), labels) for part, _key in _USAGE]
        turn = {**base, "model": main}
        out += [
            ("agent.turn.calls_count", self.all_calls, turn),
            ("agent.turn.starts_count", self.starts, turn),
            ("agent.turn.wall_s", round(time.monotonic() - self.began, 1), turn),
            ("agent.turn.api_s", round(self.api_s, 1), turn),
            ("agent.context.compactions_count", self.compactions, turn),
        ]
        if self.peak:
            context = {**base, "model": self.peak_model or main}
            out += [
                ("agent.context.peak_tokens", int(self.peak), context),
                ("agent.context.final_tokens", int(self.final), context),
            ]
            window = self.windows.get(self.peak_model or "") or self.windows.get(main or "")
            if window:
                out.append(("agent.context.peak_pct", round(100.0 * self.peak / window, 1), context))
        return out

    def scalars(self) -> list[tuple]:
        out: list[tuple] = []
        try:
            import claude_agent_sdk

            sdk = getattr(claude_agent_sdk, "__version__", None)
        except Exception:  # another backend, or no SDK installed, or one that does not import
            log.debug("the agent SDK's version was not read", exc_info=True)
            sdk = None
        if sdk:
            out.append(("agent.sdk.version", str(sdk), {}))
        if self.cli:
            out.append(("agent.cli.version", self.cli, {}))
        if self.model:
            out.append(("agent.model", self.model, {"role": self.label}))
        out += [
            ("agent.context.window_tokens", int(window), {"model": model}) for model, window in self.windows.items()
        ]
        return out


def begin(label: str):
    """A turn begins: its meter, and the token that ends it (``end``)."""
    global _HARNESS_ENDS
    _HARNESS_ENDS = None
    meter = Meter(label)
    return meter, _METER.set(meter)


def current() -> Meter | None:
    """The meter of the turn this code runs in, or None outside one."""
    return _METER.get()


def end(meter: Meter, token) -> None:
    """The turn ended, however it did: its records are written, where a session is named. Never raises.

    Called from the turn's ``finally``: the exception that is ending the turn, if one is, says how it ended."""
    global _HARNESS_ENDS
    exc = sys.exc_info()[1]
    ended, error = account.how_it_ended(None if exc is meter.outer else exc)
    by, _HARNESS_ENDS = (account.HARNESS if _HARNESS_ENDS and ended == account.CUT else None), None
    if by:
        ended = account.DONE
    try:
        _METER.reset(token)
    except (ValueError, RuntimeError):  # a token of another context, or used already
        pass
    to = _TO
    if not to:
        return
    try:
        how = account.End(ended, error, by)
        account.write(to["session"], meter.said.record(to.get("iteration"), meter.starts, how))
    except Exception:  # a turn's account never fails the turn
        log.debug("a turn's account was not written", exc_info=True)
    try:
        session = to["session"]
        fresh = []
        for name, value, labels in meter.scalars():
            key = (session, name, json.dumps(labels, sort_keys=True))
            if _SAID.get(key) != value:
                _SAID[key] = value
                fresh.append((name, value, labels))
        metrics.emit_many(session, fresh + meter.rows(to.get("iteration")))
    except Exception:  # a turn's metrics never fail the turn
        log.debug("a turn's metrics were not written", exc_info=True)
