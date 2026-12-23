# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A ``use`` skill that is owed: when the agent of its chapters must use it.

A ``use`` skill is know-how on the shelf: the agent of its chapters may pick it by its description, and left to
itself it hardly picks anything up. So a ``use`` skill may say when it is owed, in its ``metadata.arbor``::

    owed:
      - first                 # the first agent turn of each of its chapters, in each round
      - after: revert         # the turn after iterations that ended this way ...
        streak: 2             # ... this many times in a row (1 when absent)
      - every: 5              # every fifth agent turn of its chapters
      - before: read          # whenever a turn of its chapters is about to read the campaign's code
    unpaid: refuse            # what an owed turn that did not use it costs: refuse (the default) or note

Any one condition makes it owed for a turn. The first three are known when the turn starts; ``before: read`` is
owed at the moment the turn first reads code under the campaign's workspace, and a turn that reads none owes
nothing. This module reads the conditions (``errors``, ``conditions``), says whether a turn owes the skill and why
(``due``, ``owes``), which of its tool calls wait for the skill (``blocks``) and which pay it (``pays``), and lists
what a campaign's skills owe (``listing``), which ``arbor check`` shows before a start. The config's
``"skills_owed": false`` turns every one off for a run.

The knowledge lookups a kernel lane owes (arbor/knowledge/owed.py) are the same idea, held to a stage's declaration
and a citation; they keep their own conditions for now, and can become conditions of this kind.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The attribute of a skill that holds what its SKILL.md says under arbor.
_META_ATTR = "arbor"

#: The keys in a skill's ``metadata.arbor``.
KEY, UNPAID_KEY = "owed", "unpaid"
FIRST, AFTER, EVERY, STREAK = "first", "after", "every", "streak"
#: Owed in the first turn of a kernel lane only: each stretch a campaign gives a planned rewrite
#: (arbor/stretch/), and a lane's own session. ``first`` fires there too, and at every other round's start.
LANE = "lane"
#: The condition that is owed inside a turn: before it reads the campaign's code. ``read`` is its only word.
BEFORE, READ = "before", "read"
#: The outcomes an ``after`` condition names: how an iteration that had a change to judge ended. ``keep``, ``probe``
#: and ``revert`` are its decision; ``invalid`` is one that was not measured (the row's verdict NOT_MEASURED; INVALID
#: is the older word for it); ``barren`` is any of them but ``keep``. A turn that proposed nothing is no outcome.
BARREN = "barren"
OUTCOMES: tuple[str, ...] = ("keep", "revert", "probe", "invalid", BARREN)
#: What an owed turn that did not use the skill costs: its change is not taken, or the row only says so.
REFUSE, NOTE = "refuse", "note"
UNPAID: tuple[str, ...] = (REFUSE, NOTE)
#: Why a turn owes a skill, as a record says it: the condition that fired.
WHYS: tuple[str, ...] = (FIRST, *(f"{AFTER}_{name}" for name in OUTCOMES), EVERY, f"{BEFORE}_{READ}", LANE)
#: When in the turn an owed skill is due: from its start, or at its first read of the code.
AT_START, AT_READ = "start", "read"
#: The config key that turns every owed skill off for a run; ``false`` is its only value.
SWITCH = "skills_owed"


_SHAPES = f"{FIRST}, {LANE}, {{{AFTER}: <outcome>, {STREAK}: N}}, {{{EVERY}: N}}, {{{BEFORE}: {READ}}}"


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _after_wrong(item: dict, where: str) -> list[str]:
    """What is wrong with a condition that names an outcome to come after."""
    found: list[str] = []
    extra = sorted(set(item) - {AFTER, STREAK})
    if extra:
        found.append(f"{where}: an {AFTER} condition takes {AFTER} and {STREAK} only, not {', '.join(map(str, extra))}")
    if item[AFTER] not in OUTCOMES:
        found.append(f"{where}: {AFTER}: unknown outcome {item[AFTER]!r} (outcomes: {', '.join(OUTCOMES)})")
    if STREAK in item and not _count(item[STREAK]):
        found.append(f"{where}: {STREAK} must be a whole number of 1 or more: {item[STREAK]!r}")
    return found


def _every_wrong(item: dict, where: str) -> list[str]:
    """What is wrong with a condition that names how many turns apart."""
    found: list[str] = []
    if set(item) != {EVERY}:
        found.append(
            f"{where}: an {EVERY} condition takes {EVERY} only, not {', '.join(sorted(map(str, set(item) - {EVERY})))}"
        )
    if not _count(item[EVERY]):
        found.append(f"{where}: {EVERY} must be a whole number of 1 or more: {item[EVERY]!r}")
    return found


def _before_wrong(item: dict, where: str) -> list[str]:
    """What is wrong with a condition that names what the skill is owed before."""
    found: list[str] = []
    if set(item) != {BEFORE}:
        found.append(
            f"{where}: a {BEFORE} condition takes {BEFORE} only, not "
            f"{', '.join(sorted(map(str, set(item) - {BEFORE})))}"
        )
    if item[BEFORE] != READ:
        found.append(f"{where}: {BEFORE}: {item[BEFORE]!r} is not {READ}, the one thing a skill can be owed before")
    return found


def errors(value, where: str = KEY) -> list[str]:
    """What is wrong with a skill's ``owed``, by its shape alone; ``[]`` when it reads."""
    if not isinstance(value, list) or not value:
        return [f"{where} must be a list of conditions ({_SHAPES}): {value!r}"]
    found: list[str] = []
    for item in value:
        if item in (FIRST, LANE):
            continue
        if not isinstance(item, dict) or not item:
            found.append(f"{where}: {item!r} is not a condition ({_SHAPES})")
        elif AFTER in item:
            found += _after_wrong(item, where)
        elif EVERY in item:
            found += _every_wrong(item, where)
        elif BEFORE in item:
            found += _before_wrong(item, where)
        else:
            found.append(f"{where}: {item!r} names none of {AFTER}, {EVERY} and {BEFORE}")
    return found


def conditions(value) -> list[dict]:
    """A skill's ``owed`` as conditions: ``{"when": "first"}``, ``{"when": "after", "outcome": o, "streak": n}``,
    ``{"when": "every", "n": n}``, ``{"when": "before", "what": "read"}``, ``{"when": "lane"}``. ``[]`` for a
    skill that owes nothing, or whose ``owed`` does not read."""
    if not value or errors(value):
        return []
    out: list[dict] = []
    for item in value:
        if item in (FIRST, LANE):
            out.append({"when": item})
        elif AFTER in item:
            out.append({"when": AFTER, "outcome": item[AFTER], "streak": item.get(STREAK, 1)})
        elif BEFORE in item:
            out.append({"when": BEFORE, "what": item[BEFORE]})
        else:
            out.append({"when": EVERY, "n": item[EVERY]})
    return out


def said(condition: dict) -> str:
    """A condition in a person's words."""
    if condition["when"] == FIRST:
        return "the first turn"
    if condition["when"] == LANE:
        return "the first turn of a kernel lane"
    if condition["when"] == AFTER:
        times, outcome = condition["streak"], condition["outcome"]
        if outcome == BARREN:
            return (
                f"after {times} iterations in a row that did not KEEP"
                if times > 1
                else "after an iteration that did not KEEP"
            )
        return f"after {times} {outcome.upper()}s in a row" if times > 1 else f"after one {outcome.upper()}"
    if condition["when"] == BEFORE:
        return "before a turn reads the code"
    return f"every {condition['n']} turns" if condition["n"] > 1 else "every turn"


def why(condition: dict) -> str:
    """The record's word for a condition (one of ``WHYS``)."""
    if condition["when"] == BEFORE:
        return f"{BEFORE}_{condition['what']}"
    return f"{AFTER}_{condition['outcome']}" if condition["when"] == AFTER else condition["when"]


def _streak(outcomes: list[str], name: str) -> int:
    """How many of the last ``outcomes`` in a row are ``name`` (``barren``: any but ``keep``)."""
    n = 0
    for outcome in reversed(outcomes):
        hit = outcome != "keep" if name == BARREN else outcome == name
        if not hit:
            break
        n += 1
    return n


def due(value, outcomes: list[str], turn: int, lane: bool = False) -> str | None:
    """Why this turn owes the skill from its start (one of ``WHYS``), or None when it does not. A ``before: read``
    condition is not known at the start: ``owes`` gives it as an entry due at the turn's first read.

    ``value``: the skill's ``owed``. ``outcomes``: how the round's iterations before this turn ended, oldest
    first (``history``: ``keep``, ``revert``, ``probe``, ``invalid``). ``turn``: this agent turn's number in its
    chapter in this round, from 1. ``lane``: the session's map is a kernel lane's (a stretch's, or a lane's own
    session), whose round begins at its first iteration. The first condition that fires names the reason."""
    said_outcomes = [str(o).lower() for o in outcomes]
    for condition in conditions(value):
        when = condition["when"]
        if when == FIRST and turn == 1:
            return FIRST
        if when == LANE and lane and turn == 1:
            return LANE
        if when == AFTER:
            run = _streak(said_outcomes, condition["outcome"])
            # Owed at the streak's length and at each of its multiples after: a skill owed after two REVERTs is
            # owed again after four in a row, never at every turn of a long streak.
            if run and run % condition["streak"] == 0:
                return why(condition)
        if when == EVERY and turn >= 1 and turn % condition["n"] == 0:
            return EVERY
    return None


def unpaid(arbor: dict) -> str:
    """What an owed turn that did not use the skill costs: the skill's ``unpaid``, ``refuse`` when it says none."""
    value = (arbor or {}).get(UNPAID_KEY)
    return value if value in UNPAID else REFUSE


def listing(names, found: dict) -> list[dict]:
    """What the loaded skills owe: ``[{skill, chapters, when, unpaid}]``, ``when`` the conditions as written, in the
    order loaded. ``found``: ``skillcheck.find``'s skills by name. A skill that owes nothing is not listed."""
    out: list[dict] = []
    for name in names or ():
        skill = found.get(name)
        meta = getattr(skill, _META_ATTR, None) or {}
        if skill is None or "use" not in getattr(skill, "modes", ()) or not conditions(meta.get(KEY)):
            continue
        out.append(
            {
                "skill": name,
                "chapters": list(meta.get("chapters") or []),
                "when": list(meta[KEY]),
                "unpaid": unpaid(meta),
            }
        )
    return out


def never_paid(names, found: dict) -> list[dict]:
    """The owed skills of ``names`` that no turn can pay, as ``listing`` gives them: each is used only in chapters
    where no agent takes a turn. A chapter has an agent's turn when it is the iteration's, or when a loaded ``run``
    skill runs in it (arbor/lifecycle/__init__.py ``place``). A skill used in every chapter (no ``chapters``) is always
    payable: every campaign iterates."""
    from arbor import lifecycle

    names = [n for n in names or () if isinstance(n, str)]
    plan, _ = lifecycle.place(names, found)
    turns = {lifecycle.ITERATE} | {chapter for chapter, skills in plan.run.items() if skills}
    return [entry for entry in listing(names, found) if entry["chapters"] and not turns & set(entry["chapters"])]


def off(config: dict | None) -> bool:
    """Whether the config turns every owed skill off for this run (``"skills_owed": false``)."""
    return (config or {}).get(SWITCH) is False


def config_errors(config: dict | None) -> list[str]:
    """Why the config's ``skills_owed`` is refused (``false`` is its only value), and its ``knowledge.lookups``
    (``"owed"`` or ``"off"``: whether a kernel lane owes its knowledge lookups, arbor/knowledge/owed.py). A
    misspelt value was read as off, in silence."""
    if not isinstance(config, dict):
        return []
    errors = []
    if SWITCH in config and config[SWITCH] is not False:
        errors.append(
            f"config: {SWITCH} takes only false (every owed skill is off for this run); a skill's own "
            f"metadata says when it is owed: {config[SWITCH]!r}"
        )
    block = config.get("knowledge")
    if isinstance(block, dict) and "lookups" in block and block["lookups"] not in ("owed", "off"):
        errors.append(
            f'config: knowledge.lookups takes "owed" or "off" (whether a kernel lane owes its '
            f"knowledge lookups): {block['lookups']!r}"
        )
    return errors


# ── a turn ───────────────────────────────────────────────────────────────────────────────────

#: What a row says of a skill a turn owed: it was used, it was not, or this agent's turns cannot be checked.
USED, UNPAID_STATE, UNCHECKED = "used", "unpaid", "unchecked"
STATES: tuple[str, ...] = (USED, UNPAID_STATE, UNCHECKED)
#: The tools whose calls can pay: the skill invoked, or one of its files read.
SKILL_TOOL, READ_TOOL = "Skill", "Read"


def _round(rows, since: int) -> list[dict]:
    return [row for row in rows or () if isinstance(row, dict) and int(row.get("iteration") or 0) >= since]


def outcome(row: dict) -> str | None:
    """How a row's iteration ended, in an ``after`` condition's words; None for one that is no outcome of a change:
    a turn that proposed nothing (the verdict NO_CANDIDATE, which a turn that left an owed skill unpaid is booked
    as), or a row not judged yet. A row written before verdicts says it with its decision."""
    verdict, decision = str(row.get("verdict") or "").upper(), str(row.get("decision") or "").lower()
    if verdict == "NO_CANDIDATE":
        return None
    if verdict == "NOT_MEASURED":
        return "invalid"
    return decision or None


def history(rows, since: int = 0) -> tuple[list[str], int]:
    """What ``due`` reads for the proposing turn of the next iteration: how the round's iterations ended, oldest
    first (``outcome``), and the turn's number in the round. ``rows``: the session's rows; ``since``: the round's
    first iteration (rows before it are another round's). A turn that proposed nothing does not count, so the turn
    after it has the same number and owes what that one owed; nor does an annotation, and an iteration counts
    once."""
    outcomes = [said for said in (outcome(row) for row in _verdict_rows(rows, since)) if said]
    return outcomes, len(outcomes) + 1


def _verdict_rows(rows, since: int) -> list[dict]:
    """One row for each of the round's iterations, in order: its last row that is not an annotation, as the rest
    of Arbor reads an iteration's verdict (``directions.verdict_row``). A session's rows also hold annotations (a
    note, a map round, a round's end), and an iteration may have more than one row (an attempt booked again)."""
    from arbor.directions import ANNOTATIONS

    last: dict[int, dict] = {}
    for row in _round(rows, since):
        number = row.get("iteration")
        if (
            isinstance(number, int)
            and not isinstance(number, bool)
            and str(row.get("decision") or "") not in ANNOTATIONS
        ):
            last[number] = row
    return [last[number] for number in sorted(last)]


def carried(rows, since: int = 0) -> dict[str, str]:
    """The skills a turn of this round owed and did not use, each with why it was owed: they stay owed until a
    turn uses them. Read from the rows' own record of it (``skills_owed``: ``[{skill, why, state}]``): the last
    word on a skill decides, and ``unchecked`` carries nothing."""
    debt: dict[str, str] = {}
    for row in _round(rows, since):
        for entry in row.get("skills_owed") or ():
            if not isinstance(entry, dict) or not entry.get("skill"):
                continue
            if entry.get("state") == UNPAID_STATE:
                debt[str(entry["skill"])] = str(entry.get("why") or FIRST)
            else:
                debt.pop(str(entry["skill"]), None)
    return debt


def code_roots(config: dict | None) -> list[str]:
    """Where the campaign's code is, for a ``before: read`` condition: its workspace (``workspace_root``), as the
    turn names it. ``[]`` for a campaign without one: nothing there counts as reading code."""
    root = str((config or {}).get("workspace_root") or "").strip().rstrip("/")
    return [root] if root else []


@dataclass(frozen=True)
class Round:
    """The round as the turn that owes finds it: how its iterations ended, oldest first, and the turn's number
    in it (``history``'s two); ``debt``, what an earlier turn of it left unpaid (``carried``'s); and ``lane``, as
    ``due`` takes it."""

    outcomes: list[str]
    turn: int
    debt: dict[str, str] | None = None
    lane: bool = False


def owes(names, found: dict, so_far: Round, config: dict | None = None) -> list[dict]:
    """What this turn owes: ``[{skill, why, unpaid, folders, at}]`` for each of ``names`` (the chapter's ``use``
    skills) whose conditions fire, or that an earlier turn of the round left unpaid (``so_far.debt``).
    ``folders``: where the skill's files are in the repository; a caller that gives the turn another copy (a
    family's plugin, built for the session) adds that one. ``[]`` when the config turns owed skills off.

    ``at`` says when in the turn it is due. ``start``: from the turn's first moment, and the turn does not end
    without it. ``read``: a skill with ``before: read`` that nothing else makes due; it carries ``roots`` (where the
    campaign's code is, ``code_roots``), the turn's calls that read there wait for it (``blocks``), and a turn that
    reads none owes nothing. Once a read has waited, it is owed as any other."""
    outcomes, turn, debt, lane = so_far.outcomes, so_far.turn, so_far.debt, so_far.lane
    if off(config):
        return []
    debt = debt or {}
    roots = code_roots(config)
    out: list[dict] = []
    for name in names or ():
        skill = found.get(name)
        meta = getattr(skill, _META_ATTR, None) or {}
        if skill is None or "use" not in getattr(skill, "modes", ()):
            continue
        said_conditions = conditions(meta.get(KEY))
        reason = due(meta.get(KEY), outcomes, turn, lane) or (debt.get(name) if said_conditions else None)
        entry = {"skill": name, "why": reason, "unpaid": unpaid(meta), "folders": [str(skill.path)], "at": AT_START}
        if reason:
            out.append(entry)
        elif roots and any(c["when"] == BEFORE for c in said_conditions):
            out.append({**entry, "why": f"{BEFORE}_{READ}", "at": AT_READ, "roots": list(roots)})
    return out


#: The tools that read files by path, and the one that runs a command.
PATH_TOOLS, SHELL_TOOL = ("Read", "Grep", "Glob"), "Bash"
#: Arbor's own folder in a workspace (its config for the served tree): reading it is not reading the code.
OWN_DIR = "arbor"


def _under(path: str, root: str) -> bool:
    """Whether ``path`` is ``root`` or in it, Arbor's own folder there aside."""
    if not path.startswith(root) or path[len(root) : len(root) + 1] not in ("", "/"):
        return False
    rest = path[len(root) :].strip("/")
    return rest != OWN_DIR and not rest.startswith(OWN_DIR + "/")


def _names_root(command: str, root: str) -> bool:
    """Whether a shell command names ``root`` or a path in it, Arbor's own folder there aside. A command that
    changes into the workspace and reads by relative paths names it once, which is enough."""
    start = command.find(root)
    while start != -1:
        end = start + len(root)
        before, after = command[start - 1 : start] if start else "", command[end : end + 1]
        if after in ("", "/", " ", "'", '"', ";", ")", "&", "|", NEWLINE) and not (before.isalnum() or before in "_-."):
            rest = command[end:].lstrip("/")
            own = rest.startswith(OWN_DIR) and rest[len(OWN_DIR) : len(OWN_DIR) + 1] in ("", "/", " ", "'", '"', ";")
            if not own:
                return True
        start = command.find(root, end)
    return False


NEWLINE = chr(10)


def blocks(entry: dict, tool: str, given: dict | None) -> bool:
    """Whether this tool call waits for the skill ``entry`` owes at the turn's first read (``at: read``): a ``Read``,
    ``Grep`` or ``Glob`` of a path under one of its ``roots``, or a ``Bash`` command that names one. In a container
    campaign the code is read through the shell (``docker exec ... cat``), so the command's text is what there is
    to go by: a read by a path the command does not spell out is not seen. False for an entry due from the start,
    and once the caller knows the skill was used (``pays``) it need not ask."""
    if entry.get("at") != AT_READ:
        return False
    given = given if isinstance(given, dict) else {}
    roots = [str(r).rstrip("/") for r in entry.get("roots") or () if r]
    if tool in PATH_TOOLS:
        named = [str(given.get(key) or "") for key in ("file_path", "path", "pattern")]
        return any(_under(path, root) for path in named for root in roots)
    if tool == SHELL_TOOL:
        return any(_names_root(str(given.get("command") or ""), root) for root in roots)
    return False


def denial(entry: dict) -> str:
    """What a call that waits for the skill is told."""
    where = ", ".join(entry.get("roots") or ()) or "the workspace"
    return (
        f"This call reads the campaign's code ({where}), and the skill `/{entry['skill']}` is owed before a "
        f"turn reads it. Use the skill first (invoke it with the Skill tool and follow what it says about "
        f"reading the code), then make this call again."
    )


def _named(value) -> str:
    """The skill a ``Skill`` call's input names: its first word, without the slash."""
    words = str(value or "").strip().split()
    return words[0].lstrip("/") if words else ""


def pays(entry: dict, calls) -> bool:
    """Whether the turn's tool calls used the skill ``entry`` owes: a ``Skill`` call that names it, or a ``Read``
    of a file in one of its folders. ``calls``: ``[{"tool": name, "input": {...}}]``, the main agent's own."""
    from pathlib import PurePath

    name = entry["skill"]
    folders = [PurePath(str(f)) for f in entry.get("folders") or () if f]
    for call in calls or ():
        tool, given = call.get("tool"), call.get("input") if isinstance(call.get("input"), dict) else {}
        if tool == SKILL_TOOL and name in (_named(given.get("skill")), _named(given.get("command"))):
            return True
        if tool == READ_TOOL:
            path = PurePath(str(given.get("file_path") or given.get("path") or ""))
            if any(folder == path or folder in path.parents for folder in folders):
                return True
    return False


_WHY_SAID = {
    FIRST: "this is the first turn of the round",
    EVERY: "it is owed at regular turns",
    LANE: "this is the first turn of a kernel lane's stretch",
}


def section(entries: list[dict]) -> str:
    """The prompt's section for a turn that owes skills; ``""`` when it owes none."""
    if not entries:
        return ""
    lines = ["## Skills owed this turn", ""]
    if any(entry.get("at") != AT_READ for entry in entries):
        lines += [
            (
                "Before you design your change, use each of these skills: invoke it with the Skill tool, read what "
                "it says, and let it shape what you do. The harness checks this turn's tool calls, and the turn is "
                "not taken as finished until each has been used."
            ),
            "",
        ]
    for entry in entries:
        if entry.get("at") == AT_READ:
            where = ", ".join(entry.get("roots") or ()) or "the workspace"
            lines.append(
                f"- `/{entry['skill']}`: owed before you read the campaign's code ({where}). Invoke it "
                f"with the Skill tool first; a call that reads the code is refused until you have."
            )
            continue
        why_said = _WHY_SAID.get(entry["why"]) or (
            "the iterations before did not KEEP"
            if entry["why"] == f"{AFTER}_{BARREN}"
            else f"the iterations before ended {entry['why'].split('_', 1)[1].upper()}"
        )
        lines.append(
            f"- `/{entry['skill']}`: owed because {why_said}."
            + ("" if entry.get("unpaid") == NOTE else " A turn that ends without it is not taken.")
        )
    return "\n".join(lines) + "\n"


def line(entry: dict) -> str:
    """One listed skill for a person: ``name (iterate): the first turn; after 2 REVERTs in a row``."""
    where = ", ".join(entry.get("chapters") or []) or "every chapter"
    return f"{entry['skill']} ({where}): " + "; ".join(said(c) for c in conditions(entry["when"]))
