# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Decisions: the choices an agent declares, kept as a record of the session beside what then happened.

The account (arbor/records/account.py) keeps everything an agent said. Most of it is narration. A few sentences are
choices that an auditor asks about afterwards: what a server turn worked around, why a critic upheld a result, why
this item was taken now. This module keeps those, one line each, in ``<session>/decisions.jsonl``
(``arbor.decision/1``), written by the harness from the saved row after an iteration's pass.

- **How an agent declares one:** a line of its own in the turn's text, ``CHOICE:`` and one JSON object:
  ``CHOICE: {"kind": "workaround", "subject": "server", "chose": "...", "because": "..."}``. ``kind`` and ``chose``
  are required; ``subject``, ``over`` (``[{option, why_not}]``), ``because``, ``evidence`` and ``expects`` are
  taken when given. The lines are read from the account's blocks, the main agent's, so every turn is read the same
  way, also one that returned no text to the loop (a turn that was cut, a bench turn the harness ended).
- **A line that does not parse changes nothing.** It stays text in the account. No verdict reads a choice.
- **A turn owes what its prompt asked for.** A server turn and a bench turn are asked for a ``workaround`` (what
  they changed in how the server starts or is waited for, or how the bench runs, beyond what they were given; or
  ``"chose": "none"``). An iteration's agent turn that chose its own work is asked for a ``pick``: which item, over
  which others, why now, expecting what. It is not asked where the harness named the work (a lane, a revisit, a
  due bundle, a chapter's own turn) or where there was nothing to choose among (no map, fewer than two open
  directions), and the loop decides that, not this module (``_work_named``, arbor/policy/claude_loop/). What was
  asked is on the turn's account line (``asked``), read from the prompt that was sent (``asked_in``); a line
  without the key is read by the turn's label (``OWED``). A turn that owes a kind and declares none gets a line
  the harness writes, ``declared: false`` with ``why: "none given"``. That is noted, never refused.
- **A pick is held against the change.** The ids of the map that the row's change and findings cite are what the
  iteration worked. A declared pick whose ``subject`` is a map id and is none of them gets a ``deviate`` line the
  harness writes. A change may cite more than was picked; that is no departure. No verdict reads either line.
- **The critic's decision is the row's** (its ``critic`` key): the ``verdict`` line here points at it and copies
  nothing, so there is one source.
- **``outcome``** is the saved row's verdict, cause and metric, beside what the agent chose and expected.
- **Which rows, and once.** Only an iteration's verdict row (``VERDICTS``) has lines: a note, a map round's or a
  baseline's row carries the number of the iteration in progress and is not its outcome. A row is known by its
  iteration and its own time (``row_ts`` on the line), so an iteration run again after a restore in place is a
  new row and gets its own lines; its turns are those that ended inside the row's own window.

The kinds are a closed list at a contract version; a reader passes over a kind it does not know.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple

log = logging.getLogger(__name__)

_UTF8 = "utf-8"

SCHEMA = "arbor.decision/1"
FILE = "decisions.jsonl"
TAG = "CHOICE:"
WORKAROUND, VERDICT, PICK, DEVIATE = "workaround", "verdict", "pick", "deviate"
KINDS: dict[str, str] = {
    WORKAROUND: "what a measuring turn changed in how the server starts or is waited for, or how the bench runs, "
    "beyond what it was given; `chose` is `none` when it changed nothing",
    VERDICT: "the critic's decision on a result; the reason is the row's (`row` names the key), not copied here",
    PICK: "why this item was taken now, over which others, expecting what",
    DEVIATE: "where a turn departed from its instruction, its plan or the map's order",
}
#: The row decisions that are an iteration's verdict: only those have lines.
VERDICTS = ("KEEP", "REVERT", "PROBE", "INVALID")
#: The kind a turn owes by its label, where its account line does not say what it was asked (``asked``): a line
#: written before the key was. A turn with another label owes none.
OWED: dict[str, str] = {"server": WORKAROUND, "bench": WORKAROUND}
#: The kind each turn's prompt asks for, where it asks (``asks``).
ASKED_OF: dict[str, str] = {"server": WORKAROUND, "bench": WORKAROUND, "agent": PICK}
#: The line a prompt shows for a pick, with its places to fill. The places are in angle brackets, never an
#: example's words: an agent copies an example's wording. The gain's place stands outside quotes: shown inside
#: them, every agent of a campaign wrote the number as text ("20").
PICK_FORM = (
    TAG + ' {"kind": "pick", "subject": "<the id of the direction or item you take>", '
    '"chose": "<what you will do>", "over": [{"option": "<another id you could have taken>", '
    '"why_not": "<why not now>"}], "because": "<why this one now>", '
    '"expects": {"metric": "<the metric>", '
    '"gain_pct": <the gain you expect in percent: a number, no quotes>}}'
)
#: What a declared line may carry besides ``kind`` and ``chose``, and how much of each is kept.
OPTIONAL = ("subject", "over", "because", "evidence", "expects")
TEXT_CHARS, LIST_ITEMS = 1000, 12
NONE_GIVEN = "none given"
#: A place to fill, as a prompt's form shows one (``"chose": "<what you changed>"``). A turn that echoes the form
#: has chosen nothing.
PLACE = re.compile(r"<[^<>]*>")
#: Why a turn that owed a line has none, when it had no chance to say its last lines.
ENDED_BY_HARNESS, CUT = "the harness ended the turn", "the turn was cut"
#: Why a turn that owed a line has none, when it wrote one that could not be read: it did try.
UNPARSED = "a CHOICE line that did not parse"
#: What may stand before the tag on its line: a list's or a quote's mark, then the bold or code marks.
LEAD = re.compile(r"^\s*(?:(?:[-*+>]|\d+[.)])\s+)*[`*]*\s*")
RECORD: dict[str, str] = {
    "schema": SCHEMA,
    "at": "when the line was written, ISO 8601 UTC",
    "iteration": "the iteration the decision belongs to",
    "turn": "the label of the turn that made it: agent, server, bench, critic",
    "kind": "one of the kinds; a reader passes over one it does not know",
    "subject": "what it is about: a direction's id, a lane item, server, bench",
    "chose": "the choice, in the agent's words; `none` for a workaround that changed nothing",
    "over": "what else was considered: [{option, why_not}]",
    "because": "the reason, in the agent's words",
    "evidence": "what it rests on: ledger ids, session files, dossier parts, knowledge citations",
    "expects": "what the agent expected of it: {metric, gain_pct} or {shows}",
    "declared": "true: the agent's own line. false: the harness wrote it, and `why` says from what",
    "why": "with declared false: what the harness wrote the line from",
    "row": "with kind verdict: the row's key that holds the decision and its reason",
    "row_ts": "the saved row's own time, in seconds since the epoch: with iteration, which row the line belongs to",
    "outcome": "what the saved row says of the iteration: {verdict, cause, metric}",
}
_FAILED = {"said": False}


#: How deep a declared value is kept: a list of objects with a list inside is the deepest the line's own keys ask
#: for (``over``, ``expects``). What lies deeper is said to be there, and not kept.
DEPTH = 4
DEEPER = "(nested deeper than a line keeps)"


def _clip(value, depth: int = 0):
    """A declared value, kept small and shallow: a line is a record, not a second account."""
    if isinstance(value, str):
        return value[:TEXT_CHARS]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # NaN and the infinities are no JSON: a strict reader refuses the line
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, dict)) and depth >= DEPTH:
        return DEEPER
    if isinstance(value, list):
        return [_clip(v, depth + 1) for v in value[:LIST_ITEMS]]
    if isinstance(value, dict):
        return {str(k)[:60]: _clip(v, depth + 1) for k, v in list(value.items())[:LIST_ITEMS]}
    return str(value)[:TEXT_CHARS]


def _expects(value):
    """``expects`` as the record keeps it: a ``gain_pct`` written as text ("20", "+3.5 %") is the number it says,
    so a reader adds up numbers whatever the agent quoted. Text that is no number stays as it was written."""
    if isinstance(value, dict) and isinstance(value.get("gain_pct"), str):
        said = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*", value["gain_pct"])
        if said:
            number = float(said.group(1))
            return {**value, "gain_pct": int(number) if number.is_integer() else number}
    return value


def _as_text(value):
    """``subject`` and ``because``: a string; a number is its text; a list of strings is one string."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "; ".join(value)
    return None


def _as_options(value):
    """``over``: a list of objects; one that is a string is an option of that name."""
    items = value if isinstance(value, list) else [value]
    return [v if isinstance(v, dict) else {"option": v} for v in items if isinstance(v, (dict, str)) and v] or None


def _as_evidence(value):
    """``evidence``: a list of strings; one string is a list of one, a number is its text."""
    items = value if isinstance(value, list) else [value]
    return [
        v if isinstance(v, str) else str(v)
        for v in items
        if isinstance(v, (str, int, float)) and not isinstance(v, bool) and v != ""
    ] or None


def _as_expectation(value):
    """``expects``: an object; an expectation in words is what the change ``shows``."""
    if isinstance(value, dict):
        return value
    return {"shows": str(value)} if isinstance(value, (str, int, float)) else None


#: How each optional key's value is put into the type the record's schema gives it. Each turns to text only what
#: it has found to be a string or a number, and walks no value.
_SHAPES = {
    "subject": _as_text,
    "because": _as_text,
    "over": _as_options,
    "evidence": _as_evidence,
    "expects": _as_expectation,
}


def _typed(key: str, value):
    """An optional key's value in the type the record's schema gives it, or None where it cannot be put into it.

    An agent writes ``"evidence": "server.log line 40"`` where the schema takes a list, and a line that fails its
    own record's schema is no record. What can be read as the type is (one string is a list of one; a number is
    its text; an expectation in words is what the change ``shows``); what cannot is left out, and the line stands
    without it."""
    if value in (None, "", [], {}) or isinstance(value, bool):
        return None
    shape = _SHAPES.get(key)
    return shape(value) if shape else value


def _tagged(text: str):
    """Each line of ``text`` that carries the tag as a line of its own: what follows the tag. The tag may be set in
    bold or in a code span, as a verdict's line may, and may stand in a list or a quote."""
    for line in str(text or "").split("\n"):  # a line ends at a newline, and nowhere inside a value
        line = LEAD.sub("", line, count=1).strip().strip("`*").strip()
        if line.startswith(TAG):
            yield line[len(TAG) :].strip().strip("*").strip()


def _object(rest: str):
    """The JSON object after the tag, or None: also with a sentence's full stop after it."""
    for said in (rest, rest.rstrip(" .;,")):
        try:
            doc = json.loads(said)
        except (ValueError, RecursionError):  # no JSON, or JSON nested past what Python reads
            continue
        return doc if isinstance(doc, dict) else None
    return None


def unparsed(text: str) -> bool:
    """Whether ``text`` holds a line with the tag that declares nothing and is not the prompt's form echoed: the
    agent wrote a line, and it could not be read (JSON over several lines, a kind this version lacks)."""
    return any('"chose": "<' not in rest and not parse(TAG + " " + rest) for rest in _tagged(text))


def parse(text: str) -> list[dict]:
    """The choices a text declares: each line that starts with ``CHOICE:`` and holds one JSON object with a known
    ``kind`` and a ``chose``. A line that is anything else declares nothing, and never raises: one line an agent
    wrote badly must not cost the row its other lines."""
    found: list[dict] = []
    for rest in _tagged(text):
        doc = _object(rest)
        kind = doc.get("kind") if doc is not None else None
        if not isinstance(kind, str) or kind not in KINDS or kind == VERDICT:
            continue  # the critic's decision is the row's, never a declared line
        chose = doc.get("chose")
        if not isinstance(chose, str) or not chose.strip() or PLACE.fullmatch(chose.strip()):
            continue  # nothing chosen, or the prompt's own form echoed
        out = {"kind": doc["kind"], "chose": chose.strip()[:TEXT_CHARS]}
        for key in OPTIONAL:
            value = _typed(key, doc.get(key))
            if value is not None:
                out[key] = _clip(value)
        if "expects" in out:
            out["expects"] = _expects(out["expects"])
        found.append(out)
    return found


def declared(turn: dict) -> list[dict]:
    """The choices one turn of the account declared: its own blocks', not a sub-agent's. A choice the turn states
    again, word for word (an agent often repeats its closing lines in its last message), is one decision."""
    out: list[dict] = []
    for block in turn.get("blocks") or []:
        if isinstance(block, dict) and not block.get("sub"):
            out += [choice for choice in parse(block.get("text") or "") if choice not in out]
    return out


def unsaid(turn: dict) -> str:
    """Why a turn that owed a line declared none: it wrote one that could not be read, or it had no chance to
    (the account's ``ended``: the harness ended it once its work was done, or it was cut), or it said nothing of
    it."""
    if any(unparsed(b.get("text") or "") for b in turn.get("blocks") or [] if isinstance(b, dict) and not b.get("sub")):
        return UNPARSED
    if turn.get("by") == "harness":
        return ENDED_BY_HARNESS
    return CUT if turn.get("ended") == "cut" else NONE_GIVEN


def turns_of(row: dict, turns: list[dict]) -> list[dict]:
    """The account's lines that are this row's turns: its iteration's, and, where the row says when it began and
    was booked, only those that ended inside that window. After a restore in place an iteration's number is run
    again, and the account holds both runs' turns."""
    mine = [t for t in turns if isinstance(t, dict) and t.get("iteration") == row.get("iteration")]
    began, booked_at = row.get("started"), row.get("ts")
    if not isinstance(began, (int, float)) or not isinstance(booked_at, (int, float)):
        return mine
    return [t for t in mine if isinstance(t.get("epoch"), (int, float)) and began - 2 <= t["epoch"] <= booked_at + 2]


def outcome(row: dict) -> dict:
    """What the saved row says of the iteration, for the line's ``outcome``."""
    out = {"verdict": row.get("verdict") or row.get("decision"), "cause": row.get("cause"), "metric": row.get("metric")}
    return {k: v for k, v in out.items() if v is not None}


def owes(turn: dict) -> list[str]:
    """The kinds a turn owes: what its prompt asked for (the account line's ``asked``), or, for a line without the
    key, what its label owes (``OWED``)."""
    asked = turn.get("asked")
    if isinstance(asked, list):
        return [kind for kind in asked if kind in KINDS and kind != VERDICT]
    owed = OWED.get(str(turn.get("turn") or ""))
    return [owed] if owed else []


def worked(row: dict, ids) -> list[str]:
    """The ids of the map that the row's change and findings cite: what the iteration worked, as the map counts
    it (arbor/directions/)."""
    from arbor import directions

    text = " ".join([str(row.get("change") or "")] + [str(f) for f in (row.get("findings") or [])])
    return directions.cited(text, list(ids or ()))[0]


class _Booked(NamedTuple):
    """What every line of a row carries of it: when the lines are written, the row's iteration and outcome, and
    the row itself, whose own time a line says where it has one."""

    at: str
    iteration: object
    result: dict
    row: dict


def _line(of: _Booked, turn_label: str, kind: str, **more) -> dict:
    """One decision line of the row ``of`` holds: what every line says, around what this one says (``more``)."""
    row = of.row
    return {
        "schema": SCHEMA,
        "at": of.at,
        "iteration": of.iteration,
        "turn": turn_label,
        "kind": kind,
        **more,
        "outcome": of.result,
        **({"row_ts": row["ts"]} if isinstance(row.get("ts"), (int, float)) else {}),
    }


def _unsaid_kinds(owed: list[str], said: list[dict], pick_said: bool, last_asked: bool) -> list[str]:
    """Of the kinds a turn owes, those the harness writes a line for: the ones the turn declared none of, and a
    pick only where no turn of the iteration declared one and this turn is the last that was asked."""
    return [
        kind
        for kind in owed
        if not any(c["kind"] == kind for c in said) and not (kind == PICK and (pick_said or not last_asked))
    ]


def _unsaid_subject(owed: str, label: str, did: list[str]) -> dict:
    """What a line nobody declared was about: a pick's is what the change then named (nothing, where it named
    none); a workaround's is its turn."""
    if owed != PICK:
        return {"subject": label}
    return {"subject": ", ".join(did)} if did else {}


def _strayed(picked: list[str], did: list[str]) -> bool:
    """Whether a pick named directions of the map and the change names none of them."""
    return bool(picked and did and not set(picked) & set(did))


def lines(row: dict, turns: list[dict], now: float | None = None, ids=()) -> list[dict]:
    """An iteration's decision lines, from its saved ``row`` and its turns' account lines (arbor/records/account.py), in
    the order the turns ended: each declared choice; a line of the harness's for a turn that owed a kind and
    declared none of it; a ``deviate`` for a pick the change names none of (``ids``: the map's); and the pointer
    to the critic's decision when the row has one.

    What reads a turn's text or the row's (``declared``, ``unsaid``, ``worked``, the critic's decision) is called
    from here, as it was: the functions beside this one decide and word what is already read."""
    from arbor import directions

    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if now is None else now))
    of = _Booked(at, row.get("iteration"), outcome(row), row)
    did = worked(row, ids)
    out: list[dict] = []

    # An iteration owes one pick, however many turns it took: a turn that the turn's bound ended is followed by
    # another with the whole prompt, so each of them is asked. A turn that declared none owes none where another
    # of the iteration's turns declared it; where none did, the last turn that was asked carries the harness's line.
    pick_owed = [t for t in turns if PICK in owes(t)]
    pick_said = any(c["kind"] == PICK for t in turns for c in declared(t))
    for turn in turns:
        label = str(turn.get("turn") or "")
        said = declared(turn)
        out += [_line(of, label, c["kind"], **{k: v for k, v in c.items() if k != "kind"}, declared=True) for c in said]
        last_asked = bool(pick_owed) and turn is pick_owed[-1]
        for owed in _unsaid_kinds(owes(turn), said, pick_said, last_asked):
            out.append(
                _line(
                    of,
                    label,
                    owed,
                    **_unsaid_subject(owed, label, did),
                    chose=NONE_GIVEN,
                    declared=False,
                    why=unsaid(turn),
                )
            )
        for choice in said:
            picked = (
                directions.cited(str(choice.get("subject") or ""), list(ids or ()))[0] if choice["kind"] == PICK else []
            )
            if _strayed(picked, did):
                out.append(
                    _line(
                        of,
                        label,
                        DEVIATE,
                        subject=", ".join(did),
                        chose=f"worked {', '.join(did)}",
                        declared=False,
                        why=f"the pick named {', '.join(picked)}, and the change names none of it",
                    )
                )
    critic = row.get("critic")
    if isinstance(critic, dict) and critic.get("decision"):
        out.append(
            _line(
                of,
                "critic",
                VERDICT,
                chose=str(critic["decision"]),
                declared=False,
                row="critic",
                why="the critic's decision, on the row",
            )
        )
    return out


def asks(turn_label: str) -> str:
    """What a turn's prompt says of the choice the turn owes (``OWED``), to be added at the prompt's end; empty for
    a turn that owes none. Two lines and the two forms of the line: a prompt is read whole, every turn."""
    if ASKED_OF.get(turn_label) == PICK:
        # The line's form alone: the sentences around it are the iteration's prompt's own (the loop's template),
        # and whether to ask at all is the loop's to decide (it knows when the harness named the work).
        return f"```\n{PICK_FORM}\n```\n"
    if ASKED_OF.get(turn_label) != WORKAROUND:
        return ""
    what = (
        "how the server is started or how you waited for it"
        if turn_label == "server"
        else "how the bench is run or how you waited for it"
    )
    return (
        f"\n## One more line, for the record\n\n"
        f"If you changed {what}, beyond what this prompt gives you (a flag, an environment value, a check you "
        f"relaxed, a script of your own), say what and why on a line of its own. If you "
        f"changed nothing, say so the same way. The line is kept for a later reader and changes no verdict.\n"
        f"```\n"
        f'{TAG} {{"kind": "{WORKAROUND}", "subject": "{turn_label}", "chose": "<what you changed>", '
        f'"because": "<why>"}}\n'
        f'{TAG} {{"kind": "{WORKAROUND}", "subject": "{turn_label}", "chose": "none"}}\n'
        f"```\n"
    )


def asked_in(prompt: str) -> list[str]:
    """The kinds of choice a prompt asks its turn to state: each kind the prompt shows the line's form for, with a
    place to fill (``"chose": "<...>"``). A line an earlier turn declared, quoted in a prompt, has a choice in that
    place and asks nothing."""
    found: list[str] = []
    for line in str(prompt or "").splitlines():
        line = line.strip().strip("`").strip()
        if not line.startswith(TAG) or '"chose": "<' not in line:
            continue
        for kind in KINDS:
            if f'"kind": "{kind}"' in line and kind != VERDICT and kind not in found:
                found.append(kind)
    return found


def map_ids(session_dir) -> list[str]:
    """The ids of the session's map, for what a row worked; none when there is no map to read."""
    from arbor import directions

    try:
        doc = json.loads((Path(session_dir) / directions.FILE).read_text(encoding=_UTF8))
        return [str(d["id"]) for d in doc.get("directions") or [] if isinstance(d, dict) and d.get("id")]
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def book_saved(session_dir) -> int:
    """Write the decision lines of every verdict row the session has saved and that has none yet: how many lines.
    Called where a pass's rows are saved and final, and at a command's end. Never raises."""
    try:
        state = json.loads((Path(session_dir) / "session.json").read_text(encoding=_UTF8))
        rows = [
            r
            for r in (state.get("lessons") or [])
            if isinstance(r, dict) and isinstance(r.get("iteration"), int) and r.get("decision") in VERDICTS
        ]
    except (OSError, ValueError, TypeError, AttributeError):
        return 0
    # A row that takes back an earlier KEEP (state.record_retraction) is a KEEP row under the running iteration's
    # number, and no verdict on that iteration: it has no lines. Nor has any row with no start of its own beside a
    # row of its iteration that has one: it can be given no turns of its own, and the timed row has them. Booked,
    # such a row wrote the iteration's lines a second time, beside an outcome that was not the iteration's.
    timed = {r["iteration"] for r in rows if isinstance(r.get("started"), (int, float))}
    rows = [
        r
        for r in rows
        if not r.get("retracts") and (isinstance(r.get("started"), (int, float)) or r["iteration"] not in timed)
    ]
    # A row with no time of its own cannot be told from another of its iteration: of such rows the last one counts.
    last = {r["iteration"]: i for i, r in enumerate(rows)}
    done, written, turns, ids = booked(session_dir), 0, None, None
    for i, row in enumerate(rows):
        key = key_of(row)
        if key in done or (key[1] is None and last[row["iteration"]] != i):
            continue
        if turns is None:
            # Once a pass, and only when a row is to be booked. A row that has no lines (a probe with no measuring
            # turn, a row from before the account) is looked at again every pass: read for each such row, a long
            # campaign's account cost seconds a pass.
            from arbor.records import account

            turns = account.read(session_dir)
            ids = map_ids(session_dir)  # the map's, for what a row worked: once a pass too
        written += book(session_dir, row, done, turns, ids)
        done.add(key)
    return written


def key_of(row: dict) -> tuple:
    """What tells a saved row from every other: its iteration and its own time (None for a row without one)."""
    ts = row.get("ts")
    return row.get("iteration"), (ts if isinstance(ts, (int, float)) else None)


def booked(session_dir) -> set:
    """The rows whose decisions are already written, each as ``key_of`` names it."""
    return {(rec.get("iteration"), rec.get("row_ts")) for rec in read(session_dir)}


def book(
    session_dir, row: dict, done: set | None = None, turns: list[dict] | None = None, ids: list[str] | None = None
) -> int:
    """Write the decision lines of a saved ``row``, once: how many were written. A row already written is left as
    it is. ``turns`` is the session's account when the caller has read it. Never raises: lines that cannot be
    written are said once in the process's life."""
    from arbor import lifecycle
    from arbor.records import account

    try:
        iteration = row.get("iteration")
        if not session_dir or not isinstance(iteration, int):
            return 0
        if key_of(row) in (booked(session_dir) if done is None else done):
            return 0
        if turns is None:
            turns = account.read(session_dir, iteration=iteration)
        found = lines(row, turns_of(row, turns), ids=map_ids(session_dir) if ids is None else ids)
        if not found:
            return 0
        text = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in found)
        # backslashreplace: half of a surrogate pair in a declared value cannot be encoded, and would lose the row.
        with (Path(session_dir) / FILE).open("a", encoding=_UTF8, errors="backslashreplace") as fh:
            locked = lifecycle._lock(fh.fileno())
            try:
                if account.torn(fh.name):
                    fh.write("\n")  # after half a line (arbor/records/account.py): these stay readable
                fh.write(text)
                fh.flush()
            finally:
                if locked:
                    lifecycle._unlock(fh.fileno())
        return len(found)
    except Exception as exc:  # a decision that cannot be written never fails a run
        log.debug("a session's decisions could not be written", exc_info=True)
        if not _FAILED["said"]:
            _FAILED["said"] = True
            print(
                f"[arbor] decisions: {FILE} could not be written: {exc}; this never fails a run, and is said once",
                file=sys.stderr,
                flush=True,
            )
        return 0


def read(session_dir, iteration: int | None = None, kind: str | None = None) -> list[dict]:
    """The session's decisions, oldest first: all of them, or an iteration's, or a kind's."""
    out: list[dict] = []
    try:
        text = (Path(session_dir) / FILE).read_text(encoding=_UTF8, errors="replace")
    except (OSError, TypeError):
        return out
    for raw in text.split("\n"):  # not splitlines: a value may hold U+2028 raw (arbor/records/account.py)
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
            continue
        if iteration is not None and rec.get("iteration") != iteration:
            continue
        if kind is not None and rec.get("kind") != kind:
            continue
        out.append(rec)
    return out
