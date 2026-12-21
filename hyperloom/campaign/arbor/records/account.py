# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The account: what an agent said in a turn, kept as a record of the session.

A turn's text was parsed for its tagged lines and dropped. What the lines do not say stayed in the agent's own
transcript, outside the session, among megabytes of tool output: why a critic upheld a result, what a server turn
worked around, why this item was taken now. The agent's own words are small (half a megabyte for a day's campaign)
and they are where its judgement is, so the session keeps all of them, and nothing chooses among them.

``<session>/account.jsonl`` has one line a turn (``arbor.account/1``), written when the turn ends, however it ends:

- ``at`` and ``epoch`` (the turn's end), ``started`` and ``seconds``;
- ``turn`` (the turn's label: ``agent``, ``critic``, ``run:dossier:measure``) and ``iteration`` (None for a turn
  outside one);
- ``model`` (the turn's own), ``starts`` (a turn whose model could not be reached is started again: one line, all
  its starts), ``sessions`` (the agent's own session id of each start, which names its transcript);
- ``ended``: ``done``, ``cut`` (a time bound or a stop ended it) or ``error`` (with ``error``, its first line);
  ``by: "harness"`` beside ``done`` when the harness ended the turn itself, its work done (a bench turn whose
  output was written and that did not end in time): that is no cut;
- ``blocks``: every text block, in the order it was said, whole: ``{"at", "text"}``, and ``"sub": true`` for a
  block a sub-agent of the turn said. The main agent's blocks are all of them. A sub-agent's are those the SDK's
  stream showed: of one that runs in the background the stream does not show every message, and its transcript
  holds the rest;
- ``chars`` (the blocks' characters) and ``tool_calls`` (the turn's own calls: what it did is the trace's, not this
  record's);
- ``asked``: the kinds of choice the turn's prompt asked the agent to state (arbor/records/decisions.py), when it asked for
  any. It is read from the prompt that was sent, so it is the turn's, however often the turn was started;
- ``not_asked``: on an iteration's agent turn whose prompt asked for no pick, why (the loop's reason: the harness
  named the work, or there was nothing to choose among). Without it a turn that was not asked reads like a line
  an earlier Arbor wrote.

What it never holds: a tool's input or result, a prompt, or the model's reasoning. Where the agent's SDK shows a
thinking block, the block is passed over: it carries no ``text``, and the account is what the agent said, not what
it thought on the way.
A credential-shaped value is taken out of a block before it is written, and the line says so (``redacted``). A
turn that said more than ``MAX_CHARS`` keeps its first and last blocks whole and names how many characters the
others had. A character that cannot be written as UTF-8 (half of a surrogate pair, which a cut stream leaves) is
written as its escape, so one such character costs the turn nothing else. Nothing here changes what a turn does,
and nothing raises into one: a line that cannot be written is said once. A turn whose process is ended at once
(the watchdog's exit, a kill) writes no line: nothing of the process runs after that.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA = "arbor.account/1"
FILE = "account.jsonl"
#: What the model called ``<synthetic>`` says is the CLI's account of a failed call, not the agent's words.
SYNTHETIC_MODEL = "<synthetic>"
#: A turn's characters kept whole. A day's campaign says about half a million in all; one turn past this is a loop.
MAX_CHARS = 2_000_000
DONE, CUT, ERROR = "done", "cut", "error"
ENDS = (DONE, CUT, ERROR)
#: Who ended a turn that ended ``done`` without returning: the harness, once the turn's work was done.
HARNESS = "harness"
RECORD: dict[str, str] = {
    "schema": SCHEMA,
    "at": "when the turn ended, ISO 8601 UTC",
    "epoch": "the same, in seconds since the epoch",
    "started": "when the turn began, ISO 8601 UTC",
    "seconds": "how long it ran, all its starts",
    "turn": "the turn's label: agent, critic, server, bench, a run skill's (run:<skill>), a trigger skill's",
    "iteration": "the iteration the turn belongs to; null for a turn outside one",
    "model": "the model of the turn's own calls; null when no call was read",
    "starts": "how often the turn was started: more than 1 when its model could not be reached at first",
    "sessions": "the agent's own session id of each start, which names its transcript",
    "ended": "done, cut (a time bound or a stop ended it) or error",
    "by": "with ended done: harness, when the harness ended the turn itself once its work was done",
    "error": "with ended error: the error's first line",
    "blocks": "every text block the agent said, in order, whole: {at, text}, and sub: true for a sub-agent's",
    "chars": "the characters of the blocks' text",
    "tool_calls": "the turn's own tool calls, counted; what they were is the trace's",
    "asked": "the kinds of choice the turn's prompt asked the agent to state, when it asked for any",
    "not_asked": "on an iteration's agent turn that was asked for no pick: why (chapter, lane, revisit, bundle, "
    "no choice, no map, template, or not told)",
    "redacted": "the kinds of credential-shaped values taken out of the text, when any was",
    "left_out": "with a turn over the limit: the characters of the blocks whose text was left out",
}
_FAILED = {"said": False}


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


@dataclass(frozen=True)
class End:
    """How a turn ended: ``ended`` (one of ENDS; anything else is written as an error), an error's words with an
    end that is one, and who ended a turn that is done without returning (``by``: the harness, once the turn's
    work was done)."""

    ended: str
    error: str | None = None
    by: str | None = None


def _leave_out(blocks: list[dict], chars: int) -> int:
    """A turn over the limit: the text of every block but the first and the last is left out of ``blocks``, its
    length kept in its place; the characters left out, 0 for a turn within the limit."""
    left_out = 0
    if chars > MAX_CHARS and len(blocks) > 2:
        # The first block says what the turn set out to do and the last what it reports: those stay whole.
        for block in blocks[1:-1]:
            left_out += len(block["text"])
            block["chars"] = len(block.pop("text"))
    return left_out


class Said:
    """What one turn said, collected from the messages its SDK yields."""

    def __init__(self, label: str):
        self.label, self.began = str(label), time.time()
        self.blocks: list[dict] = []
        self.tool_calls, self.model = 0, None
        self.sessions: list[str] = []
        self.asked: list[str] = []  # the kinds of choice the turn's prompt asked for (arbor/records/decisions.py)
        self.not_asked: str | None = None  # why it asked for none, where it could have (the loop's reason)

    def saw(self, message) -> None:
        """One message of the turn, as it is read. Never raises."""
        try:
            self._saw(message)
        except Exception:  # a message this SDK shapes otherwise is passed over, and the turn goes on
            log.debug("a turn's message was not read into its account", exc_info=True)

    def _saw(self, message) -> None:
        session = getattr(message, "session_id", None)
        if not session and getattr(message, "subtype", None) == "init":
            data = getattr(message, "data", None)
            session = data.get("session_id") if isinstance(data, dict) else None
        if isinstance(session, str) and session and session not in self.sessions:
            self.sessions.append(session)
        content = getattr(message, "content", None)
        if not isinstance(content, (list, tuple)):
            return
        # Only a message that names its model is an agent's. The CLI puts words of its own into the stream as a
        # user's message with a text block ("Your response above was cut off mid-stream. Resume ..."), and its
        # account of a failed call comes from the model `<synthetic>`: neither is something the agent said.
        model = getattr(message, "model", None)
        if not isinstance(model, str) or not model or model == SYNTHETIC_MODEL:
            return
        sub = bool(getattr(message, "parent_tool_use_id", None))
        if not sub:
            self.model = model
        for block in content:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                if text.strip():
                    self.blocks.append({"at": _iso(time.time()), "text": text, **({"sub": True} if sub else {})})
            elif hasattr(block, "name") and hasattr(block, "input") and not sub:
                self.tool_calls += 1

    def record(self, iteration: int | None, starts: int, end: End, now: float | None = None) -> dict:
        """The turn's line, as it is written. ``end``: how the turn ended."""
        from arbor import checkpoints

        epoch = time.time() if now is None else now
        blocks, found = [], set()
        for block in self.blocks:
            text = block["text"]
            kinds = checkpoints.secrets_in(text)
            if kinds:
                found.update(kind.split(" on line ")[0] for kind in kinds)
                text = checkpoints.redact(text)
            blocks.append({**block, "text": text})
        chars = sum(len(b["text"]) for b in blocks)
        left_out = _leave_out(blocks, chars)
        out = {
            "schema": SCHEMA,
            "at": _iso(epoch),
            "epoch": round(epoch, 3),
            "started": _iso(self.began),
            "seconds": round(max(0.0, epoch - self.began), 1),
            "turn": self.label,
            "iteration": iteration,
            "model": self.model,
            "starts": int(starts),
            "sessions": list(self.sessions),
            "ended": end.ended if end.ended in ENDS else ERROR,
        }
        if out["ended"] == DONE and end.by:
            out["by"] = end.by
        if out["ended"] == ERROR and end.error:
            # An exception's words can hold what the call held (a token in a URL, a key in a header): cleaned as
            # a block is, and said the same way. The line is cleaned whole and cut after: cut first, a credential
            # that crossed the cut was left too short for its pattern, and its head stayed in the record.
            line = str(end.error).split("\n")[0] if str(end.error).strip() else ""
            said = str(checkpoints.redact(line))[:300]
            if said != line[:300]:
                found.update(kind.split(" on line ")[0] for kind in checkpoints.secrets_in(line))
            out["error"] = said
        out.update(blocks=blocks, chars=chars, tool_calls=self.tool_calls)
        if self.asked:
            out["asked"] = [str(kind) for kind in self.asked]
        elif self.not_asked:
            out["not_asked"] = str(self.not_asked)[:80]
        if found:
            out["redacted"] = sorted(found)
        if left_out:
            out["left_out"] = left_out
        return out


def how_it_ended(exc: BaseException | None) -> tuple[str, str | None]:
    """A turn's end, from the exception that ended it (None: it returned): ``done``; ``cut`` when it was cancelled
    or its process was told to end, which is how a phase's time bound and a stop end a turn (every exception that
    is no ``Exception``: a cancellation, an interrupt, an exit, a coroutine closed under it); ``error`` otherwise,
    with what the error says."""
    if exc is None:
        return DONE, None
    if not isinstance(exc, Exception):
        return CUT, None
    return ERROR, f"{type(exc).__name__}: {exc}"


def torn(path) -> bool:
    """Whether the file ends in half a line: it has bytes, and the last is no newline. A write that was killed, or
    met a full disk, leaves one; a line appended to it is glued to the fragment and reads as no record."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            if fh.tell() == 0:
                return False
            fh.seek(-1, 2)
            return fh.read(1) != b"\n"
    except OSError:
        return False


def write(session_dir, record: dict) -> bool:
    """Append a turn's line to the session's account, under the lock rule the journal has; whether it was written.
    Never raises: a line that cannot be written is said once in the process's life."""
    from arbor import lifecycle

    if not session_dir:
        return False
    try:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        # backslashreplace: half of a surrogate pair in a block cannot be encoded, and would lose the whole line.
        with (Path(session_dir) / FILE).open("a", encoding="utf-8", errors="backslashreplace") as fh:
            locked = lifecycle._lock(fh.fileno())
            try:
                if torn(fh.name):
                    fh.write("\n")  # the fragment stays a line of its own, and this one reads
                fh.write(line)
                fh.flush()
            finally:
                if locked:
                    lifecycle._unlock(fh.fileno())
        return True
    except (OSError, TypeError, ValueError) as exc:
        if not _FAILED["said"]:
            _FAILED["said"] = True
            print(
                f"[arbor] account: {FILE} could not be written: {exc}; a turn's account never fails a run, and "
                f"this is said once",
                file=sys.stderr,
                flush=True,
            )
        return False


def read(session_dir, iteration: int | None = None, turn: str | None = None) -> list[dict]:
    """The session's account, oldest first: every line, or an iteration's, or a turn label's. A line that is not a
    record is passed over."""
    path = Path(session_dir) / FILE
    out: list[dict] = []
    try:
        # A line is what ends at a newline. str.splitlines also breaks at U+2028, U+2029 and U+0085, which the
        # file holds raw inside a block's text (it is written with ensure_ascii=False): a turn that said one
        # was read as two halves, neither a record, and lost.
        lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    except OSError:
        return out
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
            continue
        if iteration is not None and rec.get("iteration") != iteration:
            continue
        if turn is not None and rec.get("turn") != turn:
            continue
        out.append(rec)
    return out
