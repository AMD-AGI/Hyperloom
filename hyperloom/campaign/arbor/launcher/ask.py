# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The launcher at a gate: a new campaign's review, and a skill conflict.

The command the launcher started waits at the gate itself, as it does under any host: its heartbeat says ``review``
(or ``conflicts``) and it reads the decision from its inbox. The launcher makes the wait visible and passes a
person's answer on, through the reference client alone:

- **The review.** When the review is pending (``Run.review``), it prints what a person is asked to read before the
  master goes on, the review document's first two sections: the campaign, and the plan of what happens before the
  first iteration. Then the path of the whole document, and the ways to decide: at this terminal, with ``arbor
  review`` from another shell, or with a ``review`` message. ``--full-review`` prints the whole document.
- **At a terminal** it reads ``approve [note]`` or ``reject [note]`` and sends the decision as the ``review``
  message, with the user's name. The message's answer decides what it says next: an approval Arbor refuses (the
  campaign has problems) is shown with the reason, and it asks again. A message sent is never taken as an approval.
  Not at a terminal, it shows the document and waits.
- **Decided elsewhere** (``arbor review`` from another shell), it says so, with the files that were edited during
  the review.
- **A skill conflict.** It names the command that decides it. Reading the conflicts themselves is not in the client
  yet.
"""

from __future__ import annotations

import getpass
import queue
import re
import threading
from pathlib import Path

from arbor import host

#: The review document's sections a person is asked to read before the master goes on, by how their titles begin.
SECTIONS = ("The campaign", "The plan")
#: What is typed at the terminal, and the decision it stands for.
WORDS = {"approve": "approve", "a": "approve", "reject": "reject", "r": "reject"}
SENDER = "arbor-launcher"


def brief(text: str) -> str:
    """The part of the review document the launcher prints: its ``SECTIONS``; the first lines when it has none."""
    parts = re.split(r"(?m)^## ", text)
    keep = [p.rstrip() for p in parts[1:] if p.startswith(SECTIONS)]
    if not keep:
        return "\n".join(text.splitlines()[:40]).rstrip() + "\n"
    return "\n\n".join("## " + p for p in keep) + "\n"


def parse(line: str) -> tuple[str, str] | None:
    """A typed line as (decision, note); None when it is neither ``approve`` nor ``reject``."""
    word, _, note = line.strip().partition(" ")
    decision = WORDS.get(word.lower())
    return (decision, note.strip()) if decision else None


class Typed:
    """The lines a person types at the terminal, read on a thread so the launcher never waits on them."""

    def __init__(self, stream):
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, args=(stream,), daemon=True).start()

    def _read(self, stream) -> None:
        try:
            for line in stream:
                self.lines.put(line)
        except (OSError, ValueError):
            return

    def get(self) -> str | None:
        try:
            return self.lines.get_nowait()
        except queue.Empty:
            return None


def _who() -> str:
    try:
        return getpass.getuser()
    except (ImportError, KeyError, OSError):  # no user name is no reason to stop a review
        return ""


class Gate:
    """One launch's gates. ``poll(run)`` is called while a command runs; it prints and sends, and never waits."""

    def __init__(self, say, out, *, typed=None, full: bool = False, who: str | None = None):
        self.say, self.out, self.typed, self.full = say, out, typed, full
        self.who = _who() if who is None else who
        self.shown = False  # the review was printed
        self.sent: str | None = None  # the id of a decision sent and not yet answered
        self.settled = False  # the review's end was said
        self.conflicts = False  # the conflict's command was named

    def poll(self, run) -> None:
        beat = run.heartbeat() or {}
        phase = beat.get("phase")
        if phase == "conflicts" and not self.conflicts:
            self.conflicts = True
            self.say(
                "the start waits for a skill conflict to be decided: "
                f"python3 -m arbor conflicts --session {run.session} show"
            )
        if phase == "review" or (self.shown and not self.settled):
            self._review(run)

    def _review(self, run) -> None:
        review = run.review()
        if review is None:
            return
        if not review.pending:
            self._settled(review)
            return
        if not self.shown:
            self.shown = True
            self._show(run, review)
        if self.sent is not None:
            self._answered(run)
            return
        self._decide(run)

    def _settled(self, review) -> None:
        """A review that is no longer pending: how it was settled, said once, when this gate had shown it."""
        if self.shown and not self.settled:
            self.settled = True
            self.say(
                f"the review is {review.status}"
                + (f" by {review.by}" if review.by else "")
                + (f" ({review.note})" if review.note else "")
                + (f"; edited during the review: {', '.join(review.changed)}" if review.changed else "")
            )

    def _answered(self, run) -> None:
        """Arbor's answer to the decision this gate sent, once it is final; one that did not apply is said, and the
        review is asked again."""
        answer = run.answer(self.sent)
        if answer is None or answer.get("status") not in host.FINAL:
            return
        self.sent = None
        if answer.get("status") != "applied":
            self.say(
                f"the decision was {answer.get('status')}: {answer.get('why') or 'no reason given'}. "
                "The review is still pending: `approve [note]` or `reject [note]`"
            )

    def _decide(self, run) -> None:
        """A line a person typed, sent as the review's decision."""
        line = self.typed.get() if self.typed is not None else None
        if line is None or not line.strip():
            return
        decided = parse(line)
        if decided is None:
            self.say("type `approve [note]` or `reject [note]`")
            return
        decision, note = decided
        body = {"decision": decision, **({"by": self.who} if self.who else {}), **({"note": note} if note else {})}
        self.sent = run.send("review", body, wait_s=0, sender=SENDER).id
        self.say(f"sent: {decision}" + (f" ({note})" if note else "") + "; waiting for Arbor's answer")

    def _show(self, run, review) -> None:
        self.say("a new campaign waits for a person's review before anything runs")
        text = ""
        if review.document:
            try:
                text = Path(review.document).read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
        if text:
            print("\n" + (text.rstrip() + "\n" if self.full else brief(text)), file=self.out, flush=True)
            if not self.full:
                self.say(f"the whole document, with what it runs and the program the agent reads: {review.document}")
        else:
            self.say(f"the review document is not there to show ({run.session / host.REVIEW_DOC})")
        if self.typed is not None:
            self.say("to decide: type `approve [note]` or `reject [note]` here")
        self.say(
            f"to decide from another shell: python3 -m arbor review --session {run.session} approve|reject "
            '--note "..."  (or send a `review` message)'
        )
