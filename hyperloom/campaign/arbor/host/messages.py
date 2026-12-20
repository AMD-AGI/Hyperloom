# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The journal by ``seq``, a message into the inbox and its answer, as the reference client reads and writes them.

A part of the reference client (``arbor.host``), which gives every name here back: import from there. Like the
rest of the client it needs the Python standard library alone and imports nothing of Arbor's outside this folder.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .names import FINAL, INBOX, JOURNAL, KINDS, MESSAGE_SCHEMA, _UTF8, _by_keyword


# ── the journal ───────────────────────────────────────────────────────────────

class _Journal:
    """A session's lifecycle.jsonl, read forward: each entry with its ``seq`` (its line number, as every entry from 2.6
    says), and the place read up to, so the next read starts there."""

    def __init__(self, session):
        self.path = Path(session) / JOURNAL
        self.offset = 0
        self.lines = 0

    def read(self, since_seq: int = 0) -> list[dict]:
        if since_seq < self.lines:
            self.offset = self.lines = 0
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self.offset:
            self.offset = self.lines = 0
        out = []
        with self.path.open("rb") as journal:
            journal.seek(self.offset)
            for raw in journal:
                if not raw.endswith(b"\n"):
                    break                       # a line still being written: read it next time
                self.offset += len(raw)
                self.lines += 1
                try:
                    entry = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                entry.setdefault("seq", self.lines)
                if entry["seq"] > since_seq:
                    out.append(entry)
        return out


def events(session, since_seq: int = 0) -> list[dict]:
    """The journal's entries after ``since_seq`` (0: all), oldest first, each with its ``seq``."""
    return _Journal(session).read(since_seq)


def last_seq(session) -> int:
    """The journal's last ``seq``: 0 without a journal."""
    journal = _Journal(session)
    found = journal.read(0)
    return found[-1]["seq"] if found else journal.lines


def _is_message(entry: dict, msg_id: str) -> bool:
    return entry.get("kind") == "event" and entry.get("name") == "message" and entry.get("id") == msg_id


def answer(session, msg_id: str, since_seq: int = 0) -> dict | None:
    """The last answer to the message ``msg_id`` (its ``message`` event), or None."""
    found = None
    for entry in events(session, since_seq):
        if _is_message(entry, msg_id):
            found = entry
    return found


def wait_answer(session, msg_id: str, timeout: float = 60.0, poll_s: float = 0.5, since_seq: int = 0) -> dict | None:
    """The answer that settles ``msg_id`` (``FINAL``), waited for up to ``timeout`` seconds; else the last answer seen
    (``pending``), or None."""
    journal, last = _Journal(session), None
    t_end = time.monotonic() + timeout
    while True:
        for entry in journal.read(since_seq):
            since_seq = entry["seq"]
            if _is_message(entry, msg_id):
                last = entry
        if (last is not None and last.get("status") in FINAL) or time.monotonic() >= t_end:
            return last
        time.sleep(poll_s)


# ── messages ──────────────────────────────────────────────────────────────────

def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(text))[:120] or "message"


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding=_UTF8)
    os.replace(tmp, path)


@dataclass(frozen=True)
class _Sending:
    """What ``send`` takes by keyword alone: the message's id (``msg_id``; one is made when none is given), who
    sends it (``sender``), and when it expires (``expires``: ISO 8601 UTC, or epoch seconds)."""
    msg_id: str | None = None
    sender: str | None = None
    expires: object = None


def send(session, kind: str, body: dict | None = None, **how) -> dict:
    """Write a message (arbor.message/1) into the session's inbox, atomically, as ``arbor send`` does; the message.
    Arbor answers it with a ``message`` event (``answer``): a body the kind does not take is answered ``refused``,
    saying why.

    By keyword alone: ``msg_id``, ``sender`` and ``expires`` (``_Sending``)."""
    how = _by_keyword("send", _Sending, how)
    msg_id, sender, expires = how.msg_id, how.sender, how.expires
    if kind not in KINDS:
        raise ValueError(f"no message kind {kind!r}: {', '.join(KINDS)}")
    if body is not None and not isinstance(body, dict):
        raise ValueError("a message's body is a JSON object")
    now = time.time()
    msg = {"schema": MESSAGE_SCHEMA, "id": msg_id or f"{kind}-{uuid.uuid4().hex[:12]}", "kind": kind, "ts": _iso(now)}
    if sender:
        msg["from"] = sender
    if expires is not None:
        msg["expires"] = expires if isinstance(expires, str) else _iso(float(expires))
    if body is not None:
        msg["body"] = body
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now)) + f"{int(now * 1e6) % 1_000_000:06d}"
    _write(Path(session) / INBOX / f"{stamp}-{_safe(msg['id'])}.json", msg)
    return msg


@dataclass
class Sent:
    """A message sent, and the answer read for it: None when none came in time."""

    message: dict
    answer: dict | None = None

    @property
    def id(self) -> str:
        return self.message["id"]

    @property
    def status(self) -> str | None:
        return (self.answer or {}).get("status")
