# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's lifecycle: its chapters, its events, and where a campaign's skills take part.

A session runs through ordered **chapters** (``CHAPTERS``) and fires **events** (``EVENTS``).

A skill is one of three **types** (``TYPES``), declared as ``metadata.arbor.type`` in its ``SKILL.md``:

- **runtime** (the default): a campaign loads it;
- **development**: for people working on Arbor itself, and their coding agents;
- **launcher**: for programs and people that launch or host Arbor (a scheduler, a cluster job, a host that runs Arbor
  as one of its components), and their coding agents. Its text cites only what the host contract has
  (arbor/interface.py; ``skillcheck`` holds it to that).

A development or launcher skill takes no part in a campaign: it lives in a family of its own type, a pack that loads
it is refused, and the agent's SDK never gets its family (``plugin_paths``).

A runtime skill's own metadata says how it takes part (``MODES``) and where:

- ``run``: Arbor runs it in its ``chapter``, in an agent turn of its own, after the skills it names in ``after`` and
  before those in ``before``, else in the order the pack loads them;
- ``use``: the agent of each of its ``chapters`` (every chapter when it names none) may use it whenever it chooses;
- ``trigger``: Arbor runs it when one of its ``triggers`` (events) fires, without holding the session up.

A pack only says which skills it loads, in ``pack.yaml``: ``lifecycle: {load: [...]}`` (``place`` turns that list into
each chapter's and each event's skills). A pack without ``lifecycle:`` reads as before chapters, its ``skills:`` used
in every chapter (``from_pack``).

"Chapter", because "stage" (kernel-plan items, ``arbor/stages/``) and "phase" (map, controller and component phases)
are taken. "Trigger", because YAML reads a bare ``on`` as the boolean true. Design: docs/skills.md and
docs/skill-integration.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The chapter of a round's end.
_ROUND_END = "round_end"
#: The chapter of the session's end.
_END = "end"
_UTF8 = "utf-8"

#: The chapters in order, each with what happens in it. A dot marks a sub-chapter.
CHAPTERS: tuple[tuple[str, str], ...] = (
    ("review", "a person reviews the campaign before anything runs (arbor/cli/review.py); a fresh session only"),
    ("init", "the validators are pinned, the workspace seeded and a recorded baseline taken"),
    ("benchmark", "the benchmark is studied: its rules, its reference and what to measure (benchmarks/<name>/)"),
    ("accuracy", "the root's accuracy is measured once (component mode's full GSM8K)"),
    ("map.discover", "the dossier's reading parts, no GPU: model, system, code, workload, earlier optimizations"),
    ("map.measure", "the dossier's measured parts, on a node: baseline, profile, kernels, fast bench"),
    ("map.directions", "the directions and kernel plans, ending in the map"),
    ("iterate", "each iteration: the agent's change, then server, bench, correctness, gate and record"),
    (_ROUND_END, "a round ends: its A/B, a rebaseline, and the dossier's update round"),
    (_END, "the session ends: its exit, report and archive"),
)
CHAPTER_NAMES: tuple[str, ...] = tuple(name for name, _ in CHAPTERS)

#: The events a ``trigger`` skill or a callback can be registered for, each with when Arbor fires it. Every one fires.
EVENTS: tuple[tuple[str, str], ...] = (
    ("session_start", "a command's start is set up: once for each command (each command of a split run)"),
    (
        "review_decided",
        "the review gate's decision is read, approved or rejected: a new session's start, before session_start",
    ),
    (
        "map_set",
        "the map turns active (a dossier pass exits mapped); a set map waits first for a profile of the served "
        "config, which a host's component.profile stands for at the root (`profile_before_map`)",
    ),
    ("map_exhausted", "a map round closes every direction: its round-end A/B, or the dossier update round, follows"),
    ("iteration_start", "an iteration begins"),
    ("keep", "a KEEP decision"),
    ("revert", "a REVERT decision"),
    ("probe", "a PROBE decision"),
    ("invalid", "an INVALID decision"),
    ("agent_failed", "the agent's own turn raised (one that timed out is booked INVALID instead)"),
    ("round_end", "a round's end is booked: its A/B's outcome"),
    ("deadline_near", "the last iteration that fits a host's deadline begins: the estimate says the next would not"),
    ("stretch_end", "a worker's stretch ends: its report is written (arbor/launcher/worker.py)"),
    ("message", "a message in the inbox answered: applied, refused, expired or pending (arbor/records/inbox.py)"),
    ("repin", "a person pinned the session's moved validators again, between two commands (arbor/cli/repin.py)"),
    (
        "end",
        "a command's end, after its exit record: once for every start that fired session_start, its outcome "
        "saying whether the campaign ended",
    ),
)
EVENT_NAMES: tuple[str, ...] = tuple(name for name, _ in EVENTS)
#: Events named before arbor.host 2.11 that never fired, and why each went. For one release a callback or a trigger
#: skill on one is a warning, not a refusal; then it is an unknown event.
RETIRED_EVENTS: dict[str, str] = {
    "baseline_set": "removed in arbor.host 2.11 (it never fired; session_start comes after the baseline is set)",
    "escalate": "removed in arbor.host 2.11 (it never fired; nothing escalates a tier any more)",
    "rebaseline": "removed in arbor.host 2.11 (it never fired; round_end carries a rebaselined round's outcome)",
}

_DECIDED = {"change": "the iteration's change, in the agent's words", "metric": "the metric the gate read, or null"}
#: What each event that fires carries in its journal entry, beside ``schema``, ``seq``, ``at``, ``kind``, ``name`` and
#: ``iteration`` (the contract's ``events``); a callback gets the same entry. A key marked "when ..." is there only
#: then.
EVENT_FIELDS: dict[str, dict[str, str]] = {
    "session_start": {
        "mode": "standalone or component",
        "arbor": "the Arbor that started: {version, commit}",
        "interface": "the host contract this Arbor speaks, arbor.host/2.N",
        "host_interface": "when a host declared one (component.interface): the contract it said it speaks",
        "interface_warning": "when this Arbor does not serve that contract: why (a warning, never a refusal)",
    },
    "review_decided": {
        "decision": "approved or rejected",
        "by": "who decided, as review.json says",
        "decided_at": "when, ISO 8601: one event per decision",
        "note": "when the reviewer wrote one",
    },
    "map_exhausted": {
        "map_round": "the round whose every direction closed",
        "phase": "the map's phase now: verifying (its round-end A/B runs) or updating (the dossier "
        "update round begins)",
    },
    "iteration_start": {},
    "keep": dict(_DECIDED),
    "revert": dict(_DECIDED),
    "probe": dict(_DECIDED),
    "invalid": dict(_DECIDED),
    "agent_failed": {"reason": "why the agent's turn failed"},
    "map_set": {"map_round": "the map's round", "open": "the ids of its open directions"},
    "round_end": {
        "outcome": "next (the A/B confirmed the round: the next starts), stop (STOP written for a person), "
        "handoff or exit (too little time left for the A/B)"
    },
    "deadline_near": {
        "deadline": "the host's deadline, ISO 8601",
        "estimate_s": "the iteration's estimated seconds",
        "ends": "when the iteration is estimated to end, ISO 8601",
    },
    "stretch_end": {
        "order": "the work order's id",
        "ended": "why the worker's stretch ended",
        "report": "the worker report's path",
        "first": "the stretch's first iteration",
    },
    "message": {
        "id": "the message's id",
        "message": "its kind",
        "status": "applied, refused, expired or pending",
        "why": "when it says: why it was refused, or what applying it did",
        "from": "when the message said who",
    },
    "repin": {
        "files": "each file pinned again: [its pinned digest, its digest now]",
        "reason": "why, as given",
        "by": "who",
        "left": "the pinned files still moved (the run stays stopped)",
        "set_aside": "the name a moved validator's ABORTED.md was given, or null",
    },
    "end": {
        "reason": "the exit record's reason",
        "detail": 'the record\'s detail, or ""',
        "code": "the code the command exits with",
        "outcome": "the end's outcome (the contract's `outcomes`)",
        "resumable": "whether the same command, started again, continues",
    },
}

#: A skill's three types: a campaign loads runtime skills; development skills are for people working on Arbor;
#: launcher skills for whoever launches or hosts it. A campaign loads only the first (``OUTSIDE``: the others).
RUNTIME, DEVELOPMENT, LAUNCHER = "runtime", "development", "launcher"
TYPES: tuple[str, ...] = (RUNTIME, DEVELOPMENT, LAUNCHER)
#: Each type a campaign never loads, and who its skills are for.
OUTSIDE: dict[str, str] = {DEVELOPMENT: "developing Arbor", LAUNCHER: "launching or hosting Arbor"}
#: The three ways a runtime skill takes part.
MODES: tuple[str, ...] = ("run", "trigger", "use")
#: The one key of a pack's ``lifecycle:`` (and of its ``component.lifecycle``): the skills it loads.
LOAD = "load"


@dataclass(frozen=True)
class Lifecycle:
    """Which skills take part where: the skills loaded, each chapter's ``run`` and ``use`` lists, each event's skills."""

    load: tuple[str, ...] = ()
    run: dict[str, tuple[str, ...]] = field(default_factory=dict)
    use: dict[str, tuple[str, ...]] = field(default_factory=dict)
    triggers: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def runs(self, chapter: str) -> tuple[str, ...]:
        return self.run.get(chapter, ())

    def uses(self, chapter: str) -> tuple[str, ...]:
        return self.use.get(chapter, ())

    def triggered(self, event: str) -> tuple[str, ...]:
        return self.triggers.get(event, ())

    def named(self) -> tuple[str, ...]:
        """Every skill loaded, or named anywhere, once each, in order."""

        found: list[str] = list(self.load)
        for lists in (self.run, self.use, self.triggers):
            for names in lists.values():
                found += [name for name in names if name not in found]
        return tuple(found)


def _names(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(s, str) and s and s.strip() == s for s in value)


def errors(lifecycle: object) -> list[str]:
    """What is wrong with a pack's ``lifecycle:`` section (or its ``component.lifecycle``), by its shape alone."""

    if lifecycle is None:
        return []
    if not isinstance(lifecycle, dict):
        return [f"lifecycle must be {{{LOAD}: [skill, ...]}}: {lifecycle!r}"]
    if set(lifecycle) & set(CHAPTER_NAMES):
        return [
            f"lifecycle: chapters with run and use lists are gone; list the skills to load, "
            f"lifecycle: {{{LOAD}: [skill, ...]}}, and each skill's metadata places it"
        ]
    found = [f"lifecycle: unknown key {key!r}; it takes only {LOAD}" for key in lifecycle if key != LOAD]
    names = lifecycle.get(LOAD)
    if LOAD not in lifecycle:
        found.append(f"lifecycle: no {LOAD} list")
    elif not _names(names):
        found.append(f"lifecycle: {LOAD} must be a list of skill names: {names!r}")
    else:
        found += [f"lifecycle: {LOAD} lists {name} twice" for name in dict.fromkeys(names) if names.count(name) > 1]
    return found


def place(load: list[str] | tuple[str, ...], found: dict) -> tuple[Lifecycle, list[str]]:
    """Where the skills ``load`` names take part, by their metadata (``found`` is ``skillcheck.find``'s), and what is
    wrong with that: a skill that is not there or is not a runtime skill, an order that ``after`` and ``before`` make
    a cycle. A run chapter's skills follow ``after`` and ``before``; ties, and everything else, follow ``load``. A run
    skill without a chapter it can run in is left out of every chapter; its own check reports it (skillcheck)."""

    run: dict[str, list[str]] = {}
    use: dict[str, list[str]] = {}
    triggers: dict[str, list[str]] = {}
    problems: list[str] = []
    for name in load:
        skill = found.get(name)
        if skill is None:
            problems.append(f"skill not found: {name}")
            continue
        if skill.type in OUTSIDE:
            problems.append(f"skill {name} is for {OUTSIDE[skill.type]}, not for a campaign (its type is {skill.type})")
            continue
        meta = skill.arbor
        if "run" in skill.modes and meta.get("chapter") in CHAPTER_NAMES:
            run.setdefault(meta["chapter"], []).append(name)
        if "use" in skill.modes:
            for chapter in meta.get("chapters") or CHAPTER_NAMES:
                use.setdefault(chapter, []).append(name)
        if "trigger" in skill.modes:
            for event in meta.get("triggers") or ():
                triggers.setdefault(event, []).append(name)
    ordered = {}
    for chapter, names in run.items():
        ordered[chapter], cycle = _ordered(names, found)
        if cycle:
            problems.append(
                f"lifecycle: {chapter}'s run skills {', '.join(cycle)} must each come before another of "
                f"them (after and before make a cycle)"
            )
    plan = Lifecycle(load=tuple(load), run=ordered, use=_tuples(use), triggers=_tuples(triggers))
    return plan, problems


def _ordered(names: list[str], found: dict) -> tuple[tuple[str, ...], list[str]]:
    """``names`` in the order their ``after`` and ``before`` ask, ties in the order given; and the names left in a
    cycle, in the order given (``[]`` when there is none)."""

    first = {name: set() for name in names}  # name -> the names that must come before it
    for name in names:
        meta = found[name].arbor
        first[name] |= {other for other in meta.get("after") or [] if other in first and other != name}
        for other in meta.get("before") or []:
            if other in first and other != name:
                first[other].add(name)
    done: list[str] = []
    while len(done) < len(names):
        ready = [name for name in names if name not in done and first[name] <= set(done)]
        if not ready:
            return (*done, *(n for n in names if n not in done)), [n for n in names if n not in done]
        done.append(ready[0])
    return tuple(done), []


def from_pack(lifecycle: dict | None, skills: list[str] | None, found: dict | None = None) -> Lifecycle:
    """The lifecycle a pack declares. A pack without ``lifecycle:`` gets its agent ``skills`` (``agent_skills``) to
    ``use`` in every chapter, as before chapters. Call it on a pack ``errors`` and ``place`` found nothing in."""

    if lifecycle is None:
        everywhere = tuple(skills or ())
        use = dict.fromkeys(CHAPTER_NAMES, everywhere) if everywhere else {}
        return Lifecycle(load=everywhere, use=use)
    return place(lifecycle.get(LOAD) or [], found or {})[0]


def _tuples(mapping: dict) -> dict[str, tuple[str, ...]]:
    return {key: tuple(names) for key, names in mapping.items()}


#: The keys of a pack's ``component:`` section that Arbor reads; the others once proposed
#: (``knowledge``, ``void``, ``checks``, ``objective``) are refused until they are built.
COMPONENT_KEYS = ("lifecycle",)


def arbor_root(campaign):
    """The Arbor checkout the campaign's pack lives in (``<root>/packs/<name>``)."""

    from pathlib import Path

    return Path(campaign.pack.pack_dir).resolve().parent.parent


def loaded(campaign) -> list[str] | None:
    """The skills the campaign's pack loads, ``None`` when it declares no ``lifecycle:``. Under a host (component mode),
    the pack's ``component.lifecycle`` load list replaces it, so a pack can say what changes when a host owns the node,
    its client and its gate: no ``benchmark:study`` when the host's rules apply, say."""

    pack = campaign.pack
    if getattr(pack, "lifecycle", None) is None:
        return None
    names = list(pack.lifecycle.get(LOAD) or [])
    if getattr(campaign, "mode", "standalone") == "component":
        hosted = ((getattr(pack, "component", None) or {}).get("lifecycle")) or {}
        if LOAD in hosted:
            names = list(hosted[LOAD] or [])
    return names


def declared(campaign, root=None) -> Lifecycle | None:
    """Where the campaign's skills take part (``place`` on ``loaded``), ``None`` when its pack declares no
    ``lifecycle:``. ``root`` is the Arbor checkout whose skills it reads, the pack's by default. The session's
    conflict decisions apply (``arbor/lifecycle/conflicts.py``): a dropped skill is out, a merged one in place of the one it
    keeps."""

    from pathlib import Path

    from arbor import skillcheck
    from arbor.lifecycle import conflicts

    names = loaded(campaign)
    if names is None:
        return None
    found = skillcheck.find(Path(root) if root is not None else arbor_root(campaign))
    session = getattr(campaign, "session_root", None)
    if session and (Path(session) / conflicts.CONFLICTS_FILE).is_file():
        names, found = conflicts.applied(session, names, found)
    return place(names, found)[0]


def session_of(campaign):
    """The campaign's session directory, ``None`` when it has none (``session_root``)."""

    session = getattr(campaign, "session_root", None)
    return session if session else None


# ── the chapter of an agent's turn ────────────────────────────────────────────

#: The map's three sub-chapters. Until Arbor runs each as turns of its own, a dossier round is one agent turn in all
#: three, the chapter ``map``.
MAP = "map"
MAP_CHAPTERS: tuple[str, ...] = ("map.discover", "map.measure", "map.directions")
#: The map's phases (arbor/directions/) in which the agent writes the dossier and its map, by chapter: a first map
#: (``bootstrap``, and ``unmapped`` once it is late) is ``map``; an update round or a fresh start is ``round_end``.
#: Every other phase, and a campaign without map rounds, is ``iterate``.
PHASE_CHAPTERS = {"bootstrap": MAP, "unmapped": MAP, "updating": _ROUND_END, "fresh": _ROUND_END}
ITERATE = "iterate"


def chapter_of(campaign, state=None) -> str:
    """The chapter of the main agent's turn: ``map`` in a dossier round or a document campaign (whose work is the
    dossier's), ``round_end`` in the dossier's update round, else ``iterate``."""

    if (getattr(campaign.pack, "workload", None) or {}).get("kind") == "document":
        return MAP
    from arbor import directions

    doc = directions.current(campaign, state)
    return PHASE_CHAPTERS.get(str((doc or {}).get("phase")), ITERATE)


def sub_chapters(chapter: str) -> tuple[str, ...]:
    """The chapters a turn in ``chapter`` is in: the map's three for ``map``."""

    return MAP_CHAPTERS if chapter == MAP else (chapter,)


# ── the master and its workers ────────────────────────────────────────────────

#: Which side of a session runs each chapter (``arbor/roles.py``). The master
#: sets the campaign up, writes the map, ends each round and ends the campaign; a worker runs the rounds. Under a host,
#: the host is the master that owns the session, and calls Arbor's master, then its workers.
MASTER, WORKER = "master", "worker"
ROLES: dict[str, tuple[str, ...]] = {
    MASTER: ("review", "init", "benchmark", "accuracy", *MAP_CHAPTERS, _ROUND_END, _END),
    WORKER: (ITERATE,),
}


def role_of_chapter(chapter: str) -> str:
    """The side that runs ``chapter`` (``map``, the map's three together, is the master's)."""

    return WORKER if all(each in ROLES[WORKER] for each in sub_chapters(chapter)) else MASTER


def turn_skills(campaign, state=None) -> tuple[str, list[str] | None]:
    """The chapter of the main agent's turn, and the skills it gets.

    A pack with ``lifecycle:`` gives the chapter's ``use`` list (for ``map``, its three sub-chapters' in order). A pack
    without one gives ``agent_skills``, the same in every chapter, as before chapters; ``None`` when it declares no
    skills at all. ``run`` skills are not the agent's: Arbor runs them in turns of their own."""

    from arbor.lifecycle import conflicts
    from arbor.pack.loader import agent_skills

    chapter = chapter_of(campaign, state)
    plan = declared(campaign)
    if plan is None:
        return chapter, agent_skills(campaign.pack)
    names: list[str] = []
    for each in sub_chapters(chapter):
        names += [name for name in plan.uses(each) if name not in names]
    return chapter, [conflicts.dispatch(session_of(campaign), name) for name in names]


def plugin_paths(campaign, arbor_root, session_dir) -> list[str]:
    """The families of the skills the pack loads, each built as a Claude Code plugin for the session
    (``arbor/skills.py``), for the SDK's ``plugins``, with the session's merged skills in them
    (``arbor/lifecycle/conflicts.py``). A family for developing Arbor or for launching it is never one of them, whatever the pack
    says (validate_pack refuses such a pack first); a pack without ``lifecycle:`` loads flat skills only."""

    from pathlib import Path

    from arbor import skillcheck
    from arbor.lifecycle import conflicts

    outside = skillcheck.outside_families(Path(arbor_root))
    plan = declared(campaign, arbor_root)  # the load list as the session's decisions leave it
    families = [name.split(":", 1)[0] for name in (plan.load if plan else ()) if ":" in name]
    return conflicts.plugins(arbor_root, session_dir, [f for f in families if f not in outside])


@dataclass(frozen=True)
class Scene:
    """Where a campaign runs, as an event or a work order needs it: the loaded campaign, its session's directory,
    the checkout, and the campaign's config file. Four names that travel together, frozen: never a session, and
    never its state."""

    campaign: object
    session_dir: object
    arbor_root: object
    config_path: object


# ── the journal a host reads ──────────────────────────────────────────────────

#: Where a session records its lifecycle, one JSON object a line: each chapter it enters (``kind`` ``chapter``), and,
#: as they are wired, the events it fires. It is the feed a host follows (docs/hosts.md); callbacks build on it.
JOURNAL = "lifecycle.jsonl"
#: The kinds that are written by name, here and in arbor/triggers.py.
KIND_CHAPTER, KIND_EVENT, KIND_TRIGGER = "chapter", "event", "trigger"
#: The journal's kinds of entry: a chapter entered, a skill run in it, a skill conflict decided, an event fired, an
#: event's error, a trigger skill started or finished, a host's callback called, a launcher's command run to its end
#: (arbor/measure/commands.py), a plugin's listener told of an event (arbor/plugins.py). Each entry carries ``schema``
#: (``arbor.event/1``, arbor/interface.py).
KINDS: tuple[str, ...] = (
    KIND_CHAPTER,
    "run",
    "conflict",
    KIND_EVENT,
    "event_error",
    KIND_TRIGGER,
    "callback",
    "command",
    "plugin",
)
#: Beside the journal: the last entry's ``seq`` and the journal's size after it, so the next number needs no count of
#: the journal's lines. A journal of another size (cut back by a fork, written by an Arbor before ``seq``) is counted.
SEQ_FILE = "lifecycle.seq"


def record(session_dir, kind: str, name: str, **detail) -> dict:
    """Append one entry to the session's journal; the entry written.

    Each entry has ``seq`` (``arbor.host`` 2.6): its line number in the journal, from 1, so an entry written before
    ``seq`` has its number too. The number is taken under an exclusive lock on the journal, so the processes that write
    it (the driver, a trigger skill's turn) never share one; a host keeps the last it read as its watermark."""

    import json
    import os
    import time
    from pathlib import Path

    from arbor.interface import EVENT_SCHEMA

    path = Path(session_dir) / JOURNAL
    with path.open("a", encoding=_UTF8) as journal:
        locked = _lock(journal.fileno())
        try:
            seq = _next_seq(path, os.fstat(journal.fileno()).st_size)
            entry = {
                "schema": EVENT_SCHEMA,
                "seq": seq,
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "kind": kind,
                "name": name,
                **detail,
            }
            journal.write(json.dumps(entry) + "\n")
            journal.flush()
            _save_seq(path, seq, os.fstat(journal.fileno()).st_size)
        finally:
            if locked:
                _unlock(journal.fileno())
    return entry


def last_seq(session_dir) -> int:
    """The journal's last ``seq``: its line count; 0 for a session with no journal (``arbor status``)."""
    from pathlib import Path

    path = Path(session_dir) / JOURNAL
    try:
        size = path.stat().st_size
    except OSError:
        return 0
    return _next_seq(path, size) - 1


def _lock(fd: int) -> bool:
    """An exclusive lock on the journal; False where there is no flock (not a POSIX host), as before locks."""
    try:
        import fcntl
    except ImportError:
        return False
    fcntl.flock(fd, fcntl.LOCK_EX)
    return True


def _unlock(fd: int) -> None:
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


def _next_seq(path, size: int) -> int:
    """The next entry's ``seq``: one past the last, from ``SEQ_FILE`` when it was written at this size, else counted."""
    import json

    side = path.with_name(SEQ_FILE)
    try:
        rec = json.loads(side.read_text(encoding=_UTF8))
        if rec.get("size") == size and isinstance(rec.get("seq"), int):
            return rec["seq"] + 1
    except (OSError, ValueError, AttributeError):  # no number to go by: the entries are counted below
        pass
    try:
        with path.open("rb") as journal:
            return sum(1 for _ in journal) + 1
    except OSError:
        return 1


def _save_seq(path, seq: int, size: int) -> None:
    import json
    import os

    side = path.with_name(SEQ_FILE)
    tmp = side.with_name(f".{SEQ_FILE}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps({"seq": seq, "size": size}) + "\n", encoding=_UTF8)
        os.replace(tmp, side)
    except OSError:
        pass  # the next entry counts the journal instead


def last(session_dir, kind: str, name: str | None = None) -> dict | None:
    """The journal's last entry of ``kind`` (and ``name``, when given); ``None`` when it has none or cannot be read."""

    import json
    from pathlib import Path

    try:
        lines = (Path(session_dir) / JOURNAL).read_text(encoding=_UTF8).splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("kind") == kind and name in (None, entry.get("name")):
            return entry
    return None


def enter(session_dir, chapter: str, iteration: int, skills: list[str] | None) -> bool:
    """Record that the session is in ``chapter`` at ``iteration``, with the skills its agent gets, unless it was
    already; whether it entered it now."""

    previous = last(session_dir, KIND_CHAPTER)
    if previous is not None and previous.get("name") == chapter:
        return False
    record(session_dir, KIND_CHAPTER, chapter, iteration=iteration, skills=list(skills or []))
    return True
