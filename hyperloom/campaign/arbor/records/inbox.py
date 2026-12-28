# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The inbox (``arbor.host`` 2.5): messages from a host or a person to a session, one file each, each answered by a
``message`` event.

- **Where:** ``<session>/inbox/*.json``, each ``arbor.message/1``: ``{schema, id, kind, ts, from?, expires?, body?}``
  (docs/schema/host/message.schema.json). A writer writes a temporary name and renames it; ``python3 -m arbor send``
  does both. An acknowledged message moves to ``inbox/done/<id>.json`` with its answer; a file that is not a message
  moves to ``inbox/bad/``, refused.
- **Kinds** (``KINDS``; ``EFFECTS`` says what each does and when it acts):
  - ``stop`` and ``pause`` act at the next pass boundary, as their aliases ``STOP`` and ``PAUSE`` do: the message
    writes the alias, and the boundary acts on it;
  - ``cancel`` ``{id}`` withdraws a stop or a pause still in the inbox;
  - ``note`` ``{text}`` goes into the agent's next prompt: the next iteration's, or, where the config bounds a turn
    (``agent_turn_minutes``), the next turn's of the iteration in flight (claude_loop ``_turns_within``);
  - ``verdict`` ``{keep, verdict, why?}``: the host's judgement of the session's KEEP number ``keep`` (``VERDICTS``),
    booked as a NOTE row the agent reads. Booking only: an ``invalid`` verdict starts no retraction yet;
  - ``deadline`` ``{epoch}`` moves a host's deadline; one already passed ends the run ``deadline``. A standalone run
    has none, and refuses it;
  - ``review`` ``{decision, by?, note?}`` and ``conflict`` ``{id, choice, keep?, by?, note?}`` act while the start
    waits for them, as ``arbor review`` and ``arbor conflicts`` do (their files are the aliases).
- **Answers** (``STATUSES``): ``applied``; ``refused``, with why; ``expired``, past ``expires`` before it acted; and
  ``pending``, read but waiting for its moment (a note until the next prompt, a pause while the start waits), said once
  per process.
- **Delivery:** at least once, idempotent by ``id``: a message whose id is in ``done/`` already is refused as a
  duplicate, with no second effect.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import logging
import os
import re
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

#: Two uses, both meant: the contract's schema name, and the stem `_safe` falls back to when an id cleans to nothing.
_KIND = "message"
_IN_WORDS = "in words"
_HINT_TEXT = "text"
_OR = " | "
_UTF8 = "utf-8"

SCHEMA = "arbor.message/1"
INBOX, DONE, BAD = "inbox", "done", "bad"
STOP, PAUSE, CANCEL, NOTE, VERDICT, DEADLINE, REVIEW, CONFLICT, CLEAR = (
    "stop",
    "pause",
    "cancel",
    "note",
    "verdict",
    "deadline",
    "review",
    "conflict",
    "clear",
)
KINDS = (STOP, PAUSE, CANCEL, NOTE, VERDICT, DEADLINE, REVIEW, CONFLICT, CLEAR)
APPLIED, REFUSED, EXPIRED, PENDING = "applied", "refused", "expired", "pending"
STATUSES = {
    APPLIED: "done: it acted, or for a stop or pause, it acts at this boundary",
    REFUSED: "not done, and never will be: `why` says so",
    EXPIRED: "its `expires` passed before it could act",
    PENDING: "read, and waiting for its moment (a note until the next prompt; a pause while the start waits)",
}
VERDICTS = ("confirmed", "merged", "refused", "invalid")
REVIEW_DECISIONS = ("approve", "reject")
CONFLICT_CHOICES = ("pick", "merge")
#: The event each message is answered by (arbor/lifecycle/__init__.py ``EVENTS``).
EVENT = "message"

#: Each kind: its body (key: (required, what)), what it does, and when it acts.
EFFECTS: dict[str, dict] = {
    STOP: {
        "body": {"reason": (False, _IN_WORDS)},
        "effect": "end the run after the iteration in flight, as STOP does (it writes STOP)",
        "acted_at": "each pass boundary, and while the start waits",
    },
    PAUSE: {
        "body": {"reason": (False, _IN_WORDS)},
        "effect": "pause after the iteration in flight, as `arbor pause` does: a checkpoint, exit 76 (it writes PAUSE)",
        "acted_at": "each pass boundary",
    },
    CANCEL: {
        "body": {"id": (True, "the stop or pause to withdraw")},
        "effect": "withdraw a stop or pause still in the inbox",
        "acted_at": "whenever the inbox is read",
    },
    NOTE: {
        "body": {"text": (True, "what the agent reads")},
        "effect": "a note in the agent's next prompt, applied once it is there",
        "acted_at": "the next iteration's prompt; in a run whose config bounds a turn (`agent_turn_minutes`), "
        "the prompt of the iteration's next turn when the harness ends one at that bound",
    },
    VERDICT: {
        "body": {
            "keep": (
                True,
                "the KEEP's number: its snapshot keeps/NNNN under a host, the session's Nth KEEP in both modes",
            ),
            "verdict": (True, _OR.join(VERDICTS)),
            "why": (False, _IN_WORDS),
        },
        "effect": "the host's judgement of a KEEP, booked as a NOTE row the agent reads; booking only (an "
        "invalid verdict starts no retraction yet)",
        "acted_at": "each pass boundary",
    },
    DEADLINE: {
        "body": {"epoch": (True, "the new deadline, epoch seconds")},
        "effect": "move a host's deadline, kept across a restart until the config's own deadline changes; one "
        "already passed ends the run `deadline`. A standalone run refuses it",
        "acted_at": "each pass boundary, and while the start waits",
    },
    REVIEW: {
        "body": {"decision": (True, _OR.join(REVIEW_DECISIONS)), "by": (False, "who"), "note": (False, _IN_WORDS)},
        "effect": "approve or reject a new session at the review gate, as `arbor review` does",
        "acted_at": "while the start waits for the review",
    },
    CONFLICT: {
        "body": {
            "id": (True, "the conflict's id or key"),
            "choice": (True, _OR.join(CONFLICT_CHOICES)),
            "keep": (False, "the skill that stays (pick), or the merge's name"),
            "by": (False, "who"),
            "note": (False, _IN_WORDS),
        },
        "effect": "decide a skill conflict, as `arbor conflicts` does",
        "acted_at": "while the start waits for a decision",
    },
    CLEAR: {
        "body": {"reason": (True, "what was put right, in words")},
        "effect": "go on after a stop that waits for a person: the file ABORTED.md is set aside, the streak "
        "that ended the run starts again, and a NOTE row says who cleared which cause and why. It "
        "takes four stops: one whose cause is the agent's, one whose cause is the harness's, one "
        "whose cause is the node's on the node it was written on (a start on another node sets that "
        "one aside by itself), and one that names no cause (an ABORTED.md a person wrote). It "
        "refuses, naming the way back: a run nothing ended; a moved validator (`arbor repin`); an "
        "unreachable model (the same command goes on once it answers); a stuck server (set aside at "
        "a start once that server is gone)",
        "acted_at": "the first pass boundary of a start: send it, then start the same command",
    },
}


def iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _epoch(value) -> float | None:
    """An ISO 8601 UTC time ("...Z") as epoch seconds; None when it is not one."""
    try:
        return float(calendar.timegm(time.strptime(str(value), "%Y-%m-%dT%H:%M:%SZ")))
    except (TypeError, ValueError):
        return None


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


#: What a body's value must be, by the message's kind and the body's key: (the test, what it must be in words). A
#: key a kind takes that is not here is text (``_TEXT_CHECK``).
_VALUE_CHECKS = {
    (CANCEL, "id"): (lambda v: isinstance(v, str) and v, "a message id"),
    (NOTE, "text"): (lambda v: isinstance(v, str) and v.strip(), _HINT_TEXT),
    (VERDICT, "keep"): (
        lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
        "a KEEP number, 1 or more",
    ),
    (VERDICT, "verdict"): (lambda v: v in VERDICTS, _OR.join(VERDICTS)),
    (VERDICT, "why"): (lambda v: isinstance(v, str), _HINT_TEXT),
    (DEADLINE, "epoch"): (_number, "epoch seconds"),
    (REVIEW, "decision"): (lambda v: v in REVIEW_DECISIONS, _OR.join(REVIEW_DECISIONS)),
    (CONFLICT, "id"): (lambda v: isinstance(v, str) and v, "a conflict's id or key"),
    (CONFLICT, "choice"): (lambda v: v in CONFLICT_CHOICES, _OR.join(CONFLICT_CHOICES)),
    (CLEAR, "reason"): (lambda v: isinstance(v, str) and v.strip(), "what was put right, in words"),
}
_TEXT_CHECK = (lambda v: isinstance(v, str), _HINT_TEXT)


def _body_errors(kind: str, body: dict) -> list[str]:
    """What is wrong with the body of a ``kind`` message (``EFFECTS``): a key it needs and lacks, the keys it does
    not take, then each value that is not what its key takes."""
    need = EFFECTS[kind]["body"]
    out = [
        f"a {kind} message's body needs `{key}`"
        for key, (required, _what) in need.items()
        if required and key not in body
    ]
    extra = sorted(set(body) - set(need))
    if extra:
        out.append(
            f"a {kind} message's body takes {', '.join(f'`{k}`' for k in need) or 'nothing'}, not "
            + ", ".join(f"`{k}`" for k in extra)
        )
    for key, value in body.items():
        check = _VALUE_CHECKS.get((kind, key)) or (_TEXT_CHECK if key in need else None)
        if check and not check[0](value):
            out.append(f"a {kind} message's `{key}` must be {check[1]}: {value!r}")
    return out


def errors(msg) -> list[str]:
    """What is wrong with a message: its schema, then its kind's body (``EFFECTS``); [] when nothing is."""
    from arbor import interface

    if not isinstance(msg, dict):
        return ["a message is a JSON object"]
    out = interface.validate(msg, interface.schema(_KIND))
    if isinstance(msg.get("id"), str) and not msg["id"].strip():
        out.append("a message's id is never empty")
    kind, body = msg.get("kind"), msg.get("body")
    if out or kind not in EFFECTS:
        return out
    if msg.get("expires") is not None and _epoch(msg["expires"]) is None:
        out.append(f"expires {msg['expires']!r} is not ISO 8601 UTC (YYYY-MM-DDTHH:MM:SSZ)")
    return out + _body_errors(kind, body if isinstance(body, dict) else {})


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(text))[:120] or _KIND


def _write(path: Path, doc: dict) -> None:
    """Atomically: a temporary name beside it, then a rename, so a reader never sees half a message."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding=_UTF8)
    os.replace(tmp, path)


@dataclass(frozen=True)
class Envelope:
    """What a message carries beside its kind and its body: its id (one is made for a message that names none), who
    sends it, when it expires (ISO 8601 UTC), and the time it is written at (epoch seconds; the clock's when None)."""

    msg_id: str | None = None
    sender: str | None = None
    expires: str | None = None
    now: float | None = None


def send(session_dir, kind: str, body: dict | None = None, envelope: Envelope | None = None) -> dict:
    """Write a message into the session's inbox, atomically; the message. ValueError, saying what is wrong, for one
    that is not a message."""
    envelope = envelope or Envelope()
    now = time.time() if envelope.now is None else envelope.now
    msg = {"schema": SCHEMA, "id": envelope.msg_id or f"{kind}-{uuid.uuid4().hex[:12]}", "kind": kind, "ts": iso(now)}
    if envelope.sender:
        msg["from"] = envelope.sender
    if envelope.expires:
        msg["expires"] = envelope.expires
    if body is not None:
        msg["body"] = body
    wrong = errors(msg)
    if wrong:
        raise ValueError("; ".join(wrong))
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now)) + f"{int(now * 1e6) % 1_000_000:06d}"
    _write(Path(session_dir) / INBOX / f"{stamp}-{_safe(msg['id'])}.json", msg)
    return msg


def read(session_dir) -> tuple[list[dict], list[dict]]:
    """The inbox's messages, oldest first, each with its file under ``_path``; and its files that are not messages,
    each ``{_path, id, why}``."""
    d = Path(session_dir) / INBOX
    good, bad = [], []
    for path in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            msg = json.loads(path.read_text(encoding=_UTF8))
        except (OSError, ValueError) as exc:
            bad.append({"_path": path, "id": path.stem, "why": f"not JSON: {exc}"[:300]})
            continue
        wrong = errors(msg)
        if wrong:
            bad.append(
                {
                    "_path": path,
                    "id": str((msg or {}).get("id") or path.stem) if isinstance(msg, dict) else path.stem,
                    "kind": (msg or {}).get("kind") if isinstance(msg, dict) else None,
                    "why": "; ".join(wrong)[:500],
                }
            )
            continue
        good.append({**msg, "_path": path})
    good.sort(key=lambda m: (m.get("ts", ""), m["_path"].name))
    return good, bad


def _done_names(msg_id) -> tuple[str, str]:
    """The two names ``msg_id``'s answer may have in ``done/``: its id cleaned to a file name (the id itself for most
    ids), and, for when another id already holds that name, the cleaned id with a short hash of the id. Two ids that
    clean to one name (``run/7:stop``, ``run_7_stop``) are two messages, not one."""
    safe = _safe(msg_id)
    return safe, f"{safe[:107]}.{hashlib.sha256(str(msg_id).encode(_UTF8)).hexdigest()[:12]}"


def _held(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def done(session_dir, msg_id: str) -> dict | None:
    """The answered message ``msg_id`` (``inbox/done/<id>.json``, with its ``answer``), or None. A record there of
    another id whose name cleans to the same is not this message's."""
    d = Path(session_dir) / INBOX / DONE
    for name in _done_names(msg_id):
        doc = _held(d / f"{name}.json")
        if doc is not None and doc.get("id") == msg_id:
            return doc
    return None


_SAID_PENDING: set[tuple[str, str]] = set()


def _journal(session_dir, msg: dict, status: str, why: str, fire) -> None:
    """An answer's ``message`` event: ``fire``, the session's events, else the journal alone. One that cannot be
    journaled is said on stderr."""
    from arbor import checkpoints, lifecycle

    fields = {"id": msg.get("id"), "message": msg.get("kind"), "status": status}
    if why:
        fields["why"] = why
    if msg.get("from"):
        fields["from"] = msg["from"]
    try:
        if fire is not None:
            fire(EVENT, None, **fields)
        else:
            lifecycle.record(session_dir, "event", EVENT, **fields)
    except Exception as exc:  # noqa: BLE001 - an answer is a notice
        # The event may start an agent's turn, whose error may hold a credential: the traceback is recorded hidden.
        log.debug("the answer could not be journaled:\n%s", checkpoints.redact(traceback.format_exc()))
        print(
            f"[arbor] inbox: could not journal the answer to {msg.get('id')}: {checkpoints.redact(str(exc))}",
            file=sys.stderr,
            flush=True,
        )


def _answered_at(d: Path, msg: dict) -> Path:
    """Where an answered message goes, under the inbox ``d``: a file that is not a message to ``bad/`` by its own
    name; a message to ``done/`` by the first free name of its id, and a duplicate of an answered id beside that
    answer."""
    path = msg.get("_path")
    if msg.get("_bad"):
        return d / BAD / (Path(path).name if path else f"{_safe(msg.get('id'))}.json")
    names = _done_names(msg.get("id"))
    name = next(
        (
            n
            for n in names
            if (d / DONE / f"{n}.json").exists() and (_held(d / DONE / f"{n}.json") or {}).get("id") == msg.get("id")
        ),
        None,
    )
    if name is not None:  # this id's answer is there: a duplicate's goes beside it
        return d / DONE / f"{name}.duplicate-{int(time.time() * 1000)}.json"
    # The first free name; the cleaned id's own is held by another id.
    name = next((n for n in names if not (d / DONE / f"{n}.json").exists()), names[-1])
    return d / DONE / f"{name}.json"


def answer(session_dir, msg: dict, status: str, why: str = "", fire=None) -> None:
    """Answer ``msg``: a ``message`` event (``fire``, the session's events, else the journal alone) and, unless it is
    pending, the message moved to ``done/`` with its answer (a duplicate, or a file that is not a message, beside it).
    Never fails the run: an answer that cannot be written is said on stderr."""
    if status == PENDING:
        key = (str(Path(session_dir).resolve()), str(msg.get("id")))
        if key in _SAID_PENDING:
            return
        _SAID_PENDING.add(key)
    _journal(session_dir, msg, status, why, fire)
    if status == PENDING:
        return
    path = msg.get("_path")
    record = {k: v for k, v in msg.items() if k != "_path"}
    record["answer"] = {"status": status, "why": why, "at": iso(time.time())}
    dest = _answered_at(Path(session_dir) / INBOX, msg)
    try:
        _write(dest, record)
        if path is not None:
            Path(path).unlink(missing_ok=True)
    except OSError as exc:
        print(f"[arbor] inbox: could not move {msg.get('id')} to {dest.parent}: {exc}", file=sys.stderr, flush=True)


def _duplicate(msg: dict, before: dict) -> str:
    return f"a duplicate: {msg['id']} was answered {((before.get('answer') or {}).get('status'))} already"


def _sifted(session_dir, msgs: list[dict], now: float, say) -> tuple[list[dict], list[dict]]:
    """The messages that may act now, and the second copies that wait behind a first. A duplicate of an answered
    message and an expired one are answered here (``say``)."""
    live: list[dict] = []
    again: list[dict] = []
    for msg in msgs:
        before = done(session_dir, msg["id"])
        if before is not None:
            say(msg, REFUSED, _duplicate(msg, before))
        elif msg.get("expires") and (_epoch(msg["expires"]) or 0) < now:
            say(msg, EXPIRED, f"it expired at {msg['expires']}")
        elif any(m["id"] == msg["id"] for m in live):
            # A second copy in this batch (delivered again before the first was read): the first acts, oldest first,
            # and this one waits until the first is answered, so it is refused as a duplicate of that answer.
            again.append(msg)
        else:
            live.append(msg)
    return live, again


def _withdrawals(session_dir, live: list[dict], say) -> set[str]:
    """``cancel``, acted on here always, and first: the ids of the stops and pauses it withdraws, each answered with
    the cancel that withdrew it (``say``)."""
    withdrawn: set[str] = set()
    for msg in [m for m in live if m["kind"] == CANCEL]:
        target = msg["body"]["id"]
        hit = next((m for m in live if m["id"] == target and m["id"] not in withdrawn), None)
        if hit is not None and hit["kind"] in (STOP, PAUSE):
            withdrawn.add(target)
            say(hit, REFUSED, f"withdrawn by {msg['id']}")
            say(msg, APPLIED, f"{target} is withdrawn")
        elif hit is not None:
            say(msg, REFUSED, f"{target} is a {hit['kind']}: only a stop or a pause is withdrawn")
        elif done(session_dir, target) is not None:
            say(msg, REFUSED, f"{target} was answered already")
        else:
            say(msg, REFUSED, f"no message {target} in the inbox")
    return withdrawn


def _handled(handler, msg: dict) -> tuple[str, str]:
    """What ``handler`` answers to ``msg``: ``(status, why)``. A handler that fails, or answers anything else,
    refuses the message."""
    from arbor import checkpoints

    try:
        status, why = handler(msg)
    except Exception as exc:  # noqa: BLE001 - a message that could not act is refused, never a crash
        # A handler may start an agent's turn (a conflict's merge), whose error may hold a credential.
        log.debug("a message's handler failed:\n%s", checkpoints.redact(traceback.format_exc()))
        return REFUSED, checkpoints.redact(f"{type(exc).__name__}: {exc}")[:300]
    return status, why


def process(session_dir, handlers: dict, fire=None, now: float | None = None) -> list[tuple[dict, str, str]]:
    """Act on the inbox: each message of a kind in ``handlers`` (a function of the message that answers ``(status,
    why)``) is answered and moved to ``done/``; ``cancel`` is acted on here always, first; an expired message, a
    duplicate and a file that is not a message are answered so. A kind with no handler here waits for its moment,
    answered ``pending`` once. What was answered, in order: ``(message, status, why)``."""
    now = time.time() if now is None else now
    msgs, bad = read(session_dir)
    out: list[tuple[dict, str, str]] = []

    def say(msg, status, why=""):
        answer(session_dir, msg, status, why, fire)
        out.append((msg, status, why))

    for b in bad:
        say({**b, "_bad": True}, REFUSED, f"not a message: {b['why']}")
    live, again = _sifted(session_dir, msgs, now, say)
    withdrawn = _withdrawals(session_dir, live, say)
    for msg in live:
        if msg["kind"] == CANCEL or msg["id"] in withdrawn:
            continue
        handler = handlers.get(msg["kind"])
        if handler is None:
            say(msg, PENDING)
        else:
            say(msg, *_handled(handler, msg))
    for msg in again:
        before = done(session_dir, msg["id"])
        if before is not None:  # else the first copy waits (pending), and this one with it
            say(msg, REFUSED, _duplicate(msg, before))
    return out


def notes(session_dir) -> list[dict]:
    """The inbox's notes, oldest first, for the agent's next prompt (``note_block``; then ``delivered``). A note
    delivered twice (two files of one id) is one note: the oldest copy; the other is refused as a duplicate once that
    one is answered (``process``)."""
    out, ids = [], set()
    for m in read(session_dir)[0]:
        if (
            m["kind"] == NOTE
            and m["id"] not in ids
            and done(session_dir, m["id"]) is None
            and not (m.get("expires") and (_epoch(m["expires"]) or 0) < time.time())
        ):
            out.append(m)
            ids.add(m["id"])
    return out


def note_block(msgs: list[dict]) -> str:
    """The notes as the prompt's block; "" without any."""
    if not msgs:
        return ""
    lines = [
        "## Notes from the host",
        "",
        (
            "Messages for this iteration, oldest first. Read them before you choose a "
            "change; they say what the host wants or has learned."
        ),
        "",
    ]
    for m in msgs:
        lines.append(f"- ({m.get('from') or 'the host'}, {m.get('ts')}) {m['body']['text'].strip()}")
    return "\n".join(lines) + "\n"


def delivered(session_dir, msgs: list[dict], fire=None) -> None:
    """Each note in a prompt now: answered ``applied``."""
    for m in msgs:
        answer(session_dir, m, APPLIED, "in the agent's prompt", fire)


def contract() -> dict:
    """The inbox as the host contract lists it (arbor/interface.py)."""
    return {
        "dir": f"{INBOX}/",
        "answered": f"{INBOX}/{DONE}/<id>.json",
        "not_messages": f"{INBOX}/{BAD}/",
        "schema": SCHEMA,
        "write": "a temporary name, then a rename; `python3 -m arbor send` does both",
        "kinds": {
            k: {
                "body": {key: ("required: " if req else "optional: ") + what for key, (req, what) in v["body"].items()},
                "effect": v["effect"],
                "acted_at": v["acted_at"],
            }
            for k, v in EFFECTS.items()
        },
        "answers": dict(STATUSES),
        "event": EVENT,
        "values": {"verdict": list(VERDICTS), "decision": list(REVIEW_DECISIONS), "choice": list(CONFLICT_CHOICES)},
        "delivery": "at least once, idempotent by id: a duplicate is refused, with no second effect",
    }


# ── arbor send ──────────────────────────────────────────────────────────────────


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m arbor send",
        description="Write a message into a session's inbox, atomically (arbor/records/inbox.py).",
    )
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--session", help="the session directory")
    where.add_argument("--config", help="the campaign config whose session it is")
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--body", help="the body, as JSON (the contract's messages say each kind's)")
    p.add_argument("--id", dest="msg_id", help="the message's id (default: <kind>-<random>)")
    p.add_argument("--from", dest="sender", help="who sends it")
    p.add_argument("--expires", help="ISO 8601 UTC, YYYY-MM-DDTHH:MM:SSZ: past it, the message is answered expired")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        body = json.loads(args.body) if args.body else None
    except ValueError as exc:
        print(f"[arbor] send: --body is not JSON: {exc}", file=sys.stderr)
        return 2
    session = args.session
    if session is None:
        from arbor.master import session_of

        try:
            session = session_of(args.config)
        except Exception as exc:  # a config that does not load names no session
            log.debug("the config's session could not be told", exc_info=True)
            print(f"[arbor] send: {exc}", file=sys.stderr)
            return 2
    try:
        msg = send(session, args.kind, body, Envelope(args.msg_id, args.sender, args.expires))
    except ValueError as exc:
        print(f"[arbor] send: not sent: {exc}", file=sys.stderr)
        return 2
    from arbor.cli import payload

    payload.steered(session, args, "send")
    print(json.dumps(msg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
