# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The pack's definition: its keys, its schema version, and what a check of a pack can find.

A pack is the contract every campaign of one kind shares, and people write packs by copying one. This module is the
one place that says what a pack is, so that a copy can be checked instead of trusted:

- ``KEYS``: every key ``pack.yaml`` may carry: its type, whether Arbor cannot load the pack without it (required),
  runs worse without it (critical) or reads it when present (optional), and what it is. The policy's keys come from
  ``arbor.state.Policy``, so there is no second list of them.
- ``NAME``/``CURRENT``: the schema a pack states as its first key, ``schema: arbor.pack/3``. 1 and 2 are the two
  formats packs were written in before any stated one (``python3 -m arbor version --json``, ``interfaces.pack``); a
  pack that states nothing is read as 2.
- ``KINDS``: every finding the check can make, each of one type (``TYPES``). The type says what Arbor answers: a pack
  it cannot read or run on is refused, one that is stale, incomplete or carries what Arbor does not know gets a
  warning. ``python3 -m arbor.pack table`` prints them beside what Arbor does today.
- ``check``: a pack's findings, with no GPU and no session: ``python3 -m arbor pack check <pack>``.
- ``resolve``: a pack that extends another (``extends: <base>``, a pack beside it) holds only what differs. Its
  ``pack.yaml`` is merged over the base's, key by key (``merged``): a mapping merges, a list or a value replaces, and
  null takes a key out. A base's list can also be edited instead of replaced: ``{add: [...], prepend: [...],
  drop: [...], replace: {<item>: <new item>}}``, where an item is named whole or by its beginning. Its files are
  found in it first, then in the base. One level: a base extends nothing. The resolved pack is what is loaded,
  checked and recorded.
- Scripts run where they are: Arbor finds a file through the base, and a script that calls a file beside it does
  not. So a pack keeps a directory of scripts that call each other whole (``CODE_DIRS``), and only a note or a
  top-level file that repeats the base's is a finding.

The check decides what a start does (``start``, which ``arbor.master.start_refusals`` asks): a finding whose type
refuses in the start's mode refuses it, and every other finding is a warning. The loader's own problems are findings
here (``loader.pack_problems`` names each), so the two cannot disagree.
"""

from __future__ import annotations

import dataclasses
import difflib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

#: The kinds a key's value may be.
_BOOL = "bool"
_NUMBER = "number"
_STR = "str"
_MAP = "map"
_LIST = "list"
_ANY = "any"
#: The key that names the skills a pack loads.
_LIFECYCLE_LOAD = "lifecycle.load"
#: The list edit that adds items.
_ADD = "add"
#: The pack's scripts that judge a change: the key, and the folder.
_VALIDATOR = "validator"
#: What a finding on the pack a pack extends is reported as.
_EXTENDS_BASE = "extends.base"
_EXTENDS_SAME = "extends.same"

NAME = "arbor.pack"
#: The schema this Arbor writes and checks against; the one a pack that states none is read as; the oldest it reads.
CURRENT, UNSTATED, OLDEST = 3, 2, 1
SCHEMA_KEY = "schema"
#: The key that names a pack's base. The keys a derived pack states itself, whatever its base says.
EXTENDS = "extends"
OWN_KEYS = ("name", SCHEMA_KEY)
ID = f"{NAME}/{CURRENT}"
STATED = re.compile(r"arbor\.pack/(\d+)")
MANIFEST = "pack.yaml"

# ── keys ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

REQUIRED, CRITICAL, OPTIONAL, RETIRED, UNREAD_KEY = "required", "critical", "optional", "retired", "unread"


@dataclass(frozen=True)
class Key:
    """One key of ``pack.yaml``: ``path`` with dots, the YAML ``kind`` it holds, and its ``level``."""

    path: str
    kind: str  # str | map | list | bool | number | any
    level: str = OPTIONAL
    says: str = ""
    without: str = ""  # a critical key: what Arbor does without it
    instead: str = ""  # a retired key: what replaces it
    only: str = ""  # a critical key that matters for one workload kind only


def _policy_keys() -> list[Key]:
    from arbor import state

    kinds = {bool: _BOOL, int: _NUMBER, float: _NUMBER, str: _STR}
    return [
        Key(
            f"policy.{f.name}",
            kinds.get(type(f.default), _ANY),
            says="a pace threshold or a harness rule (arbor/state.py Policy)",
        )
        for f in dataclasses.fields(state.Policy)
    ]


def _objective_keys() -> list[Key]:
    """The pack's identity and what it optimizes."""
    return [
        Key(SCHEMA_KEY, _STR, says=f"the schema the pack is written for, its first key: {ID}"),
        Key(EXTENDS, _STR, says="the pack this one extends, a pack beside it: this pack holds only what differs"),
        Key("name", _STR, REQUIRED, "the pack's name"),
        Key(
            "description",
            _STR,
            CRITICAL,
            "what the campaign is and its method, near the top of the agent's program",
            without="the agent's program has no statement of the method",
        ),
        Key("objective", _MAP, REQUIRED, "what the campaign optimizes"),
        Key("objective.kind", _STR, REQUIRED, "maximize_perf or find_witness"),
        Key("objective.metric", _STR, REQUIRED, "the metric the bench reports and the gate reads"),
        Key("objective.direction", _STR, REQUIRED, "max or min"),
        Key("objective.unit", _STR, CRITICAL, "the metric's unit", without="records and reports carry a bare number"),
        Key("objective.measurement", _MAP, says="the gate's bands, read again every iteration"),
    ]


def _measurement_keys() -> list[Key]:
    """The gate's bands and what a measurement is."""
    m = "objective.measurement."
    return [
        Key(
            m + "threshold_rel",
            _NUMBER,
            CRITICAL,
            "the bar: a win beats the best by this ratio",
            without="the gate uses its built-in bar, not this workload's measured floor",
        ),
        Key(
            m + "noise_band_pct",
            _NUMBER,
            CRITICAL,
            "inside this band a change is neutral",
            without="the gate uses its built-in band, not this workload's measured noise",
        ),
        Key(
            m + "inconclusive_bands",
            _NUMBER,
            says="a WIN reverted on a reading within this many noise bands under "
            "its bar is measured once more (2; 0 turns it off)",
        ),
        Key(m + "secondary_metric", _STR, says="a second axis"),
        Key(m + "secondary_direction", _STR, says="the second axis's direction"),
        Key(m + "secondary_noise_band_pct", _NUMBER, says="the second axis's neutral band"),
        Key(m + "secondary_threshold_rel", _NUMBER, says="the second axis's bar"),
        Key(m + "secondary_regression_cap_pct", _NUMBER, says="how much the second axis may lose"),
        Key(m + "secondary_exchange_rate", _NUMBER, says="what a loss on the second axis costs on the first"),
        Key(m + "matched_requests", _BOOL, says="judge a per-request axis on the requests both runs completed"),
        Key(m + "correctness_regression_cap_pct", _NUMBER, says="what a correctness fix may cost"),
        Key(m + "stability_regression_cap_pct", _NUMBER, says="what a stability fix may cost"),
        Key(m + "stability_collapse_pct", _NUMBER, says="how far below the best counts as the failure"),
        Key(m + "stability_signals", _LIST, says="patterns of a failure in a server log"),
        Key(
            m + "bar",
            _ANY,
            says="a bar measured on the node, in place of threshold_rel and noise_band_pct: "
            "{from: spread, screens, factor, min_pct}, or true for the defaults",
        ),
        Key(m + "bench_repeats", _NUMBER, says="replays per measurement"),
        Key(m + "bench_minutes", _NUMBER, says="how long one bench runs, in minutes"),
        Key(m + "count", _NUMBER, says="replays per measurement: an alias of bench_repeats, which wins"),
        Key(m + "noise_floor", _ANY, UNREAD_KEY, "a measured floor, as a note"),
    ]


def _campaign_keys() -> list[Key]:
    """The scripts that judge a change, the workload, the rules, the skills, and what changes under a host."""
    return [
        Key(_VALIDATOR, _MAP, REQUIRED, "the scripts that judge a change"),
        Key("validator.bench", _STR, says="the bench script, a path in the pack"),
        Key("validator.correctness", _STR, says="the correctness script, a path in the pack"),
        Key(
            "validator.protected",
            _LIST,
            CRITICAL,
            "the paths pinned at the start: the agent may not change them",
            without="nothing is pinned: the agent can edit the bench it is judged by",
        ),
        Key("workload", _MAP, REQUIRED, "what kind of thing is optimized"),
        Key("workload.kind", _STR, REQUIRED, "serving, kernel, repro or document"),
        Key(
            "constraints",
            _LIST,
            CRITICAL,
            "the rules of this kind of campaign, one bullet each in the program",
            without="the agent reads no rules for this kind of campaign",
        ),
        Key("skills", _LIST, says="the skills the agent may use, in every chapter"),
        Key("opt-out-skills", _LIST, says="default skills the pack drops"),
        Key("lifecycle", _MAP, says="the skills the pack loads, each placed by its own metadata"),
        Key(_LIFECYCLE_LOAD, _LIST, says="the loaded skills' names"),
        Key("component", _MAP, says="what changes under a host"),
        Key("component.lifecycle", _MAP, says="the skills loaded under a host, in place of lifecycle.load"),
        Key("component.lifecycle.load", _LIST, says="their names"),
        Key("profile_before_map", _BOOL, says="false: a set map starts without a profile of the served config"),
        Key("profile_before_map_reason", _STR, says="why, required with profile_before_map false"),
    ]


def _policy_and_tool_keys() -> list[Key]:
    """The policy with each of its keys, the graphs and tools, and the two keys that are retired."""
    return [
        Key("policy", _MAP, says="pace thresholds and harness rules; the config's policy wins"),
        *_policy_keys(),
        Key(
            "graphs",
            _MAP,
            says="pre-built code knowledge graphs kept current by `graphify update` after each "
            "commit: {name: path_to_graph.json} inside the container",
        ),
        Key(
            "tools",
            _MAP,
            says="helper scripts and commands by name: a value of one word is a path in the pack, "
            "which must be there; one of several words is a command",
        ),
        Key("plugins", _LIST, RETIRED, instead="load a family's skills by name in lifecycle.load"),
        Key("triggers", _MAP, RETIRED, instead="a trigger skill names its events in its own metadata"),
    ]


def _keys() -> list[Key]:
    """Every key of pack.yaml, in the order the schema lists them."""
    return [*_objective_keys(), *_measurement_keys(), *_campaign_keys(), *_policy_and_tool_keys()]


#: Every key of pack.yaml, by its path.
KEYS: dict[str, Key] = {}


def keys() -> dict[str, Key]:
    """``KEYS``, built once (the policy's keys import ``arbor.state``)."""
    if not KEYS:
        KEYS.update({key.path: key for key in _keys()})
        KEYS["policy.accuracy_gate"] = dataclasses.replace(
            KEYS["policy.accuracy_gate"],
            level=CRITICAL,
            only="serving",
            says="true or false: whether a change to a numerics knob is held to the accuracy check",
            without="a change to a numerics knob is kept without an accuracy check",
        )
    return KEYS


#: The critical "key" that is one of two: a pack names its skills with ``lifecycle.load`` or with ``skills``.
SKILLS = (_LIFECYCLE_LOAD, "skills")
SKILLS_WITHOUT = "the agent gets no skill: no dossier and no profiler"
#: Replays per measurement: the key, and its alias.
REPEATS = ("bench_repeats", "count")
#: A file some packs carry that nothing reads.
UNREAD_FILES = {"roadmap.yaml": "a seed for the map, as a note for people"}

# ── findings ─────────────────────────────────────────────────────────────────────────────────────────────────────────

REFUSED, WARNING, SILENT, ERROR = "refused", "warning", "silent", "error"
COMPONENT, STANDALONE = "component", "standalone"
MODES = (COMPONENT, STANDALONE)

UNREADABLE, UNRUNNABLE, MODE, RETIRED_T, UNSAFE = "unreadable", "unrunnable", "mode", "retired", "unsafe"
UNDECIDED = "undecided"
INCOMPLETE, UNKNOWN, UNREAD, STALE = "incomplete", "unknown", "unread", "stale"

#: Each type of finding: what it is, and what a start answers under a host and standalone.
TYPES: dict[str, tuple[str, str, str]] = {
    UNREADABLE: ("Arbor cannot load the pack at all", REFUSED, REFUSED),
    UNRUNNABLE: ("loaded, and a campaign on it cannot run right in any mode", REFUSED, REFUSED),
    UNDECIDED: ("the pack loads, and what it lacks was never decided by anyone", REFUSED, REFUSED),
    MODE: ("needed in one mode only: refused where it applies", REFUSED, SILENT),
    RETIRED_T: ("a key this schema no longer has", REFUSED, REFUSED),
    UNSAFE: ("it runs, and its results cannot be trusted or reach where they should not", WARNING, WARNING),
    INCOMPLETE: ("critical information is missing", WARNING, WARNING),
    UNKNOWN: ("a key or a directory Arbor does not know", WARNING, WARNING),
    UNREAD: ("a key or a file nothing reads", WARNING, WARNING),
    STALE: ("no stated schema, or an older one", WARNING, WARNING),
}

#: What a finding got before the types decided (``Kind.today``, kept as the record of what changed): a problem the
#: loader found refused a host's start and was a warning standalone; the rest was not looked for.
LOADER_TODAY = (REFUSED, WARNING)
NOTHING_TODAY = (SILENT, SILENT)


@dataclass(frozen=True)
class Kind:
    """One finding the check can make: its ``type``, what it says, and what a start did about it before the types
    decided (``today``), under a host and standalone. ``answer`` overrides its type's answer, for the few that keep
    the earlier one."""

    type: str
    says: str
    today: tuple[str, str] = NOTHING_TODAY
    answer: tuple[str, str] | None = None

    def answers(self) -> tuple[str, str]:
        return self.answer or TYPES[self.type][1:]


KINDS: dict[str, Kind] = {
    # the file itself
    "yaml.missing": Kind(UNREADABLE, "the pack has no pack.yaml", (REFUSED, REFUSED)),
    "yaml.broken": Kind(UNREADABLE, "pack.yaml is not YAML, or not a mapping", (REFUSED, REFUSED)),
    "key.required": Kind(UNREADABLE, "a required key is missing", (REFUSED, REFUSED)),
    # the stated schema
    "schema.missing": Kind(STALE, "the pack does not state its schema"),
    "schema.older": Kind(STALE, "the pack states an older schema"),
    "schema.not_first": Kind(STALE, "schema is not the pack's first key"),
    "schema.future": Kind(UNREADABLE, "the pack states a schema this Arbor does not know yet"),
    "schema.malformed": Kind(UNREADABLE, f"schema is not {NAME}/<number>"),
    # keys
    "key.unknown": Kind(UNKNOWN, "a key Arbor does not know"),
    "key.type": Kind(UNKNOWN, "a key holds another kind of value than Arbor reads"),
    "key.critical": Kind(INCOMPLETE, "a critical key is missing or empty"),
    "skills.not_provided": Kind(UNDECIDED, "a pack that states its schema says nothing about its skills"),
    "skills.empty": Kind(INCOMPLETE, "the pack states that it loads no skills"),
    "key.unread": Kind(UNREAD, "a key nothing reads"),
    "extends.base": Kind(UNREADABLE, "the pack extends a pack that is not there, cannot be read, or is itself"),
    "extends.chain": Kind(UNREADABLE, "the pack extends a pack that extends another: one level only"),
    "extends.schema": Kind(STALE, "the pack and its base state different schemas"),
    "extends.same": Kind(
        UNKNOWN,
        "a derived pack repeats its base: a key with the base's value, a note or a "
        "top-level file with its content, or a list item it adds that the base has",
    ),
    "extends.item": Kind(
        UNKNOWN,
        "a derived pack drops or replaces a list item its base does not have (or that "
        "several of its items begin with), or edits a list in a form that is not add, "
        "prepend, drop and replace: the base's list stays as it is there",
    ),
    "key.alias": Kind(UNKNOWN, "a key and its alias say different things"),
    "tools.missing": Kind(UNKNOWN, "a tool the pack names is not there"),
    "skills.pages_unsearched": Kind(
        UNKNOWN,
        "the pack states `lifecycle:` and loads a skill whose pages are a "
        "knowledge package behind `knowledge:search` (`kernels`, `hardware`), "
        "and not the search: its agent reads those pages whole, uncited",
    ),
    "skills.lane_without_kernels": Kind(
        UNKNOWN,
        "the pack's policy asks for a kernel lane (`kernel_lane: "
        "turns`) and it does not load `kernels`, the skill owed in a "
        "stretch's first turn: its agent carries kernel plans out "
        "without the know-how for them",
    ),
    "skills.owed_nowhere": Kind(
        UNKNOWN,
        "the pack loads a skill the agent must use (`owed` in its metadata) only in "
        "chapters where no agent takes a turn in this pack: it could never be "
        "used, so its debt could never be paid",
    ),
    "file.unread": Kind(UNREAD, "a file nothing reads"),
    # what the loader finds today (arbor/pack/loader.py pack_problems)
    "knowledge.dir": Kind(UNRUNNABLE, "knowledge/ is missing", LOADER_TODAY),
    "validator.dir": Kind(UNRUNNABLE, "validator/ is missing", LOADER_TODAY),
    "validator.bench": Kind(UNRUNNABLE, "the bench script the pack names is not there", LOADER_TODAY),
    "validator.correctness": Kind(UNRUNNABLE, "the correctness script the pack names is not there", LOADER_TODAY),
    "objective.kind": Kind(UNRUNNABLE, "an objective kind Arbor does not have", LOADER_TODAY),
    "objective.metric": Kind(UNRUNNABLE, "no objective.metric", LOADER_TODAY),
    "objective.direction": Kind(UNRUNNABLE, "no objective.direction", LOADER_TODAY),
    "workload.kind": Kind(UNRUNNABLE, "a workload kind Arbor does not have", LOADER_TODAY),
    "dir.results": Kind(
        UNSAFE, "results/ inside the pack reach every campaign that uses it", LOADER_TODAY, answer=LOADER_TODAY
    ),
    "dir.unknown": Kind(UNKNOWN, "a directory Arbor does not know", LOADER_TODAY),
    "skills.shape": Kind(UNRUNNABLE, "skills or opt-out-skills is not a list of names", LOADER_TODAY),
    "skills.opt_out": Kind(
        UNKNOWN, "an opt-out of a skill that is not on by default, or one also opted in", LOADER_TODAY
    ),
    "skills.missing": Kind(UNRUNNABLE, "a skill the pack names does not exist", LOADER_TODAY),
    "retired.on": Kind(RETIRED_T, "an `on:` key, which YAML reads as true", LOADER_TODAY),
    "retired.plugins": Kind(RETIRED_T, "plugins:, replaced by lifecycle.load", LOADER_TODAY),
    "retired.triggers": Kind(RETIRED_T, "triggers:, replaced by the skill's own metadata", LOADER_TODAY),
    "lifecycle.both": Kind(UNRUNNABLE, "skills: and lifecycle: together", LOADER_TODAY),
    "lifecycle.shape": Kind(UNRUNNABLE, "lifecycle: is not {load: [names]}", LOADER_TODAY),
    "lifecycle.skill": Kind(
        UNRUNNABLE,
        "a loaded skill is missing, is for developing Arbor, cannot be placed by its "
        "metadata, or has errors of its own",
        LOADER_TODAY,
    ),
    "component.shape": Kind(
        UNRUNNABLE, "component: is not a mapping, or its lifecycle has no pack lifecycle to replace", LOADER_TODAY
    ),
    "component.unknown": Kind(UNKNOWN, "a component key that is not built", LOADER_TODAY),
    "profile_before_map": Kind(
        UNRUNNABLE, "profile_before_map is not true or false, or false without its reason", (REFUSED, REFUSED)
    ),
}


@dataclass(frozen=True)
class Finding:
    """One thing a check found: its ``kind`` (a name in ``KINDS``), the ``key`` it is about, and what to do."""

    kind: str
    message: str
    key: str = ""
    fix: str = ""

    @property
    def type(self) -> str:
        return KINDS[self.kind].type

    def answer(self, mode: str) -> str:
        return KINDS[self.kind].answers()[MODES.index(mode)]

    def today(self, mode: str) -> str:
        return KINDS[self.kind].today[MODES.index(mode)]

    def doc(self) -> dict:
        out = {
            "kind": self.kind,
            "type": self.type,
            "message": self.message,
            "answer": {mode: self.answer(mode) for mode in MODES},
            "today": {mode: self.today(mode) for mode in MODES},
        }
        if self.key:
            out["key"] = self.key
        if self.fix:
            out["fix"] = self.fix
        return out


@dataclass
class Report:
    """A pack's check: what it states, what it is read as, the pack it extends, and the findings."""

    pack: str
    dir: str
    stated: str | None = None
    read_as: int = UNSTATED
    findings: list[Finding] = field(default_factory=list)
    base: str = ""

    def refused(self, mode: str) -> list[Finding]:
        return [f for f in self.findings if f.answer(mode) == REFUSED]

    def doc(self) -> dict:
        return {
            "schema": "arbor.pack_check/1",
            "pack": self.pack,
            "dir": self.dir,
            "stated": self.stated,
            "extends": self.base or None,
            "read_as": f"{NAME}/{self.read_as}",
            "current": ID,
            "ok": {mode: not self.refused(mode) for mode in MODES},
            "findings": [f.doc() for f in self.findings],
        }


# ── the check ────────────────────────────────────────────────────────────────────────────────────────────────────────

_KINDS_OF = {"str": str, "map": dict, "list": list, "bool": bool, "number": (int, float)}


def _holds(value, kind: str) -> bool:
    if kind == _ANY or value is None:
        return True
    if kind == _NUMBER:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _KINDS_OF[kind])


def _at(doc: dict, path: str):
    """The value at a dotted path, and whether the path is there."""
    here = doc
    for part in path.split("."):
        if not isinstance(here, dict) or part not in here:
            return None, False
        here = here[part]
    return here, True


def _empty(value) -> bool:
    return value is None or (isinstance(value, (str, list, dict)) and not value)


def _maps() -> set[str]:
    """The paths whose keys the definition names: the top level and every map with a named child."""
    return {""} | {path.rsplit(".", 1)[0] for path in keys() if "." in path}


def version_findings(doc: dict) -> tuple[list[Finding], str | None, int]:
    """What the pack's ``schema`` says: the findings, the string it stated, and the number it is read as."""
    add = f"add `{SCHEMA_KEY}: {ID}` as the pack's first line"
    if SCHEMA_KEY not in doc:
        return (
            [
                Finding(
                    "schema.missing",
                    f"this pack does not state its schema; it is read as {NAME}/{UNSTATED}",
                    SCHEMA_KEY,
                    add,
                )
            ],
            None,
            UNSTATED,
        )
    stated = doc[SCHEMA_KEY]
    found = STATED.fullmatch(stated) if isinstance(stated, str) else None
    if not found:
        return (
            [
                Finding(
                    "schema.malformed",
                    f"schema is {stated!r}; it must read {NAME}/<number>, as {ID}",
                    SCHEMA_KEY,
                    f"write `{SCHEMA_KEY}: {ID}`",
                )
            ],
            str(stated),
            UNSTATED,
        )
    number, out = int(found.group(1)), []
    if number > CURRENT:
        out.append(
            Finding(
                "schema.future",
                f"written for {stated}, which this Arbor ({ID}) does not know",
                SCHEMA_KEY,
                f"use an Arbor that reads {stated}, or the pack as it was at {ID}",
            )
        )
    elif number < CURRENT:
        out.append(
            Finding(
                "schema.older",
                f"written for {stated}; this Arbor reads {ID}",
                SCHEMA_KEY,
                f"bring it to {ID}: fix what this check finds, then state {ID}",
            )
        )
    if next(iter(doc)) != SCHEMA_KEY:
        out.append(
            Finding(
                "schema.not_first",
                "schema is not the pack's first key",
                SCHEMA_KEY,
                "move it to the first line, above name",
            )
        )
    return out, stated, min(number, CURRENT) if number >= OLDEST else UNSTATED


def _walk_keys(here: dict, prefix: str, known: dict, out: list) -> None:
    """Findings on the keys of ``here``, the mapping at ``prefix``, into ``out``: a key Arbor does not know, one
    nothing reads, one of another kind than Arbor reads; and the same for each mapping below it."""
    names = [path[len(prefix) :] for path in known if path.startswith(prefix) and "." not in path[len(prefix) :]]
    for name, value in here.items():
        path = f"{prefix}{name}"
        if not isinstance(name, str):
            continue  # YAML's `on:` (true), which the loader reports as retired
        key = known.get(path)
        if key is None:
            near = difflib.get_close_matches(name, names, n=1, cutoff=0.7)
            out.append(
                Finding(
                    "key.unknown",
                    f"`{path}` is not a key Arbor reads" + (f"; did you mean `{prefix}{near[0]}`?" if near else ""),
                    path,
                    "remove it, or correct its name: a key Arbor does not know does nothing",
                )
            )
            continue
        if key.level == UNREAD_KEY:
            out.append(
                Finding(
                    "key.unread",
                    f"nothing reads `{path}` ({key.says})",
                    path,
                    "keep it as a note for now: a later schema defines or retires it",
                )
            )
        if key.level == RETIRED:
            continue  # the loader reports it, with what replaces it
        if not _holds(value, key.kind):
            out.append(Finding("key.type", f"`{path}` holds {type(value).__name__}; Arbor reads a {key.kind}", path))
        elif isinstance(value, dict) and path in _maps():
            _walk_keys(value, f"{path}.", known, out)


def _critical_findings(doc: dict, known: dict) -> list[Finding]:
    """A critical key that is missing or empty, and the alias of the replays that disagrees with them."""
    out = []
    kind = (doc.get("workload") or {}).get("kind") if isinstance(doc.get("workload"), dict) else None
    for key in known.values():
        if key.level != CRITICAL or (key.only and key.only != kind):
            continue
        value, there = _at(doc, key.path)
        if not there or (_empty(value) and not isinstance(value, bool)):
            out.append(
                Finding(
                    "key.critical",
                    f"`{key.path}` is {'empty' if there else 'missing'}: {key.without}",
                    key.path,
                    f"state `{key.path}` ({key.says})",
                )
            )
    repeats, alias = (_at(doc, f"objective.measurement.{name}")[0] for name in REPEATS)
    if repeats is not None and alias is not None and repeats != alias:
        out.append(
            Finding(
                "key.alias",
                f"`objective.measurement.{REPEATS[1]}` ({alias}) is an alias of `{REPEATS[0]}` ({repeats}), which wins",
                f"objective.measurement.{REPEATS[1]}",
                f"remove `{REPEATS[1]}`, or make the two agree",
            )
        )
    return out


def _skills_findings(doc: dict) -> list[Finding]:
    """A pack that states it loads no skills, or says nothing about them."""
    stated = skills_stated(doc)
    load = "load the skills the campaign needs in `lifecycle: {load: [...]}`"
    if stated == EMPTY:
        return [
            Finding(
                "skills.empty",
                f"the pack states that it loads no skills: {SKILLS_WITHOUT}, by its own statement",
                SKILLS[0],
            )
        ]
    if stated == NOT_PROVIDED and _states_current(doc):
        return [
            Finding(
                "skills.not_provided",
                f"the pack says nothing about its skills ({SKILLS_WITHOUT}), and nobody decided that",
                SKILLS[0],
                f"{load}, or state that it loads none: `lifecycle: {{load: []}}`",
            )
        ]
    if stated == NOT_PROVIDED:
        return [
            Finding(
                "key.critical",
                f"the pack names no skills: {SKILLS_WITHOUT}. A pack that states its "
                "schema and says nothing about its skills is refused",
                SKILLS[0],
                f"{load}, or state that it loads none: `lifecycle: {{load: []}}`",
            )
        ]
    return []


def key_findings(doc: dict) -> list[Finding]:
    """Keys Arbor does not know, keys of another kind than it reads, critical keys missing, and keys nothing reads."""
    known, out = keys(), []
    _walk_keys(doc, "", known, out)
    return out + _critical_findings(doc, known) + _skills_findings(doc)


def _states_current(doc: dict) -> bool:
    """The pack states this schema or a later one: the rules that came with a stated schema apply to it."""
    found = STATED.fullmatch(str(doc.get(SCHEMA_KEY) or ""))
    return bool(found) and int(found.group(1)) >= CURRENT


#: What a pack says about its skills.
LOADED, EMPTY, NOT_PROVIDED = "loaded", "empty", "not_provided"


def skills_stated(doc: dict) -> str:
    """Whether the pack names skills (``loaded``), states that it has none (``empty``: `lifecycle: {load: []}` or
    `skills: []`), or says nothing about them (``not_provided``)."""
    if not all(_empty(_at(doc, path)[0]) for path in SKILLS):
        return LOADED
    return EMPTY if any(_at(doc, path)[1] for path in SKILLS) else NOT_PROVIDED


#: The skills whose pages are a knowledge package behind search (knowledge/kernelforge/): a pack that loads one
#: loads the search too. By name until a skill's metadata says which sources it points at.
PAGES_BEHIND_SEARCH: tuple[str, ...] = ("kernels", "hardware")
SEARCH_SKILL = "knowledge:search"


def search_findings(doc: dict) -> list[Finding]:
    """A pack that states ``lifecycle:`` and loads ``kernels`` or ``hardware`` without ``knowledge:search``: its
    agent would read the pages whole, with no citation and no correction attached. A pack in the older ``skills:``
    form cannot load the search (nothing syncs for it), so it is not found: it reads the files where they are."""
    stated = doc.get("lifecycle")
    load = stated.get("load") if isinstance(stated, dict) else None
    if not isinstance(load, list) or SEARCH_SKILL in load:
        return []
    return [
        Finding(
            "skills.pages_unsearched",
            f"`{name}` points at pages that are behind `{SEARCH_SKILL}`, which this pack does not load",
            _LIFECYCLE_LOAD,
            f"load `{SEARCH_SKILL}` too, as packs/serving-knowledge does",
        )
        for name in load
        if name in PAGES_BEHIND_SEARCH
    ]


#: The skill owed in a kernel lane's first turn (its metadata's ``owed: [lane]``).
LANE_SKILL = "kernels"


def lane_findings(doc: dict) -> list[Finding]:
    """A pack whose policy asks for a kernel lane (arbor/stretch/) and whose ``lifecycle.load`` has no
    ``kernels``: a pack that extends one with the lane and states a load list of its own gets the lane without the
    skill. A pack in the older ``skills:`` form, or one that names no skills, is not found, as ``search_findings``
    leaves it: only a load list says what a chapter's agent is given."""
    from arbor import stretch

    policy = doc.get("policy")
    if not isinstance(policy, dict) or str(policy.get(stretch.KNOB) or "").strip().lower() != stretch.TURNS:
        return []
    stated = doc.get("lifecycle")
    load = stated.get("load") if isinstance(stated, dict) else None
    where = _LIFECYCLE_LOAD
    if not isinstance(load, list) or LANE_SKILL in load:
        return []
    return [
        Finding(
            "skills.lane_without_kernels",
            f"`policy.{stretch.KNOB}: {stretch.TURNS}` and `{LANE_SKILL}` is not in `{where}`: a stretch's "
            f"first turn owes nothing, and the agent picks the kernel know-how up by its description alone",
            where,
            f"load `{LANE_SKILL}` too (with `hardware` and `{SEARCH_SKILL}`), as packs/agentx does; "
            f"or state `{stretch.KNOB}: {stretch.OFF}`",
        )
    ]


def owed_findings(pack_dir, doc: dict) -> list[Finding]:
    """A skill the pack loads that the agent must use (arbor/lifecycle/owed.py) only in chapters where no agent takes a turn in
    this pack. The skills are the checkout's the pack is in (``<root>/packs/<name>``); a pack elsewhere, or skills
    that do not read, give nothing: the start reports those."""
    stated = doc.get("lifecycle")
    load = stated.get("load") if isinstance(stated, dict) else None
    if not isinstance(load, list) or not load:
        return []
    from arbor import skillcheck
    from arbor.lifecycle import owed

    try:
        lost = owed.never_paid(load, skillcheck.find(Path(pack_dir).resolve().parent.parent))
    except Exception:  # skills that do not resolve are the start's to refuse, not this finding's
        log.debug("the skills a pack owes were not resolved", exc_info=True)
        return []
    return [
        Finding(
            "skills.owed_nowhere",
            f"`{entry['skill']}` must be used by the agent of {', '.join(entry['chapters'])}, and no agent "
            "takes a turn there in this pack",
            _LIFECYCLE_LOAD,
            "load a skill that runs in one of those chapters, or correct the skill's `chapters`",
        )
        for entry in lost
    ]


def _manifest(path: Path) -> tuple[dict | None, str]:
    """The manifest at ``path`` as a mapping; or None, and why it cannot be read."""
    try:
        doc = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        return None, str(exc).splitlines()[0]
    return (doc, "") if isinstance(doc, dict) else (None, "it is not a mapping")


def _file_findings(doc: dict, dirs: list) -> list[Finding]:
    """Files of the pack (and of its base) that nothing reads, and tools that name a path neither has."""
    found = [
        Finding("file.unread", f"nothing reads {name} ({says})", name)
        for name, says in UNREAD_FILES.items()
        if any((d / name).is_file() for d in dirs)
    ]
    tools = doc.get("tools")
    if isinstance(tools, dict):
        found += [
            Finding(
                "tools.missing",
                f"`tools.{name}` names {path}, which is not in the pack",
                f"tools.{name}",
                "correct the path, or remove the tool",
            )
            for name, path in tools.items()
            if isinstance(path, str) and not path.split()[1:] and not any((d / path).exists() for d in dirs)
        ]
    return found


def check(pack_dir, allow_results: bool = False) -> Report:
    """A pack's findings. Nothing is written and nothing is started."""
    from arbor.pack import loader

    pack_dir = Path(pack_dir)
    report = Report(pack=pack_dir.name, dir=str(pack_dir))
    path = pack_dir / MANIFEST
    if not path.is_file():
        report.findings.append(Finding("yaml.missing", f"{pack_dir} has no {MANIFEST}"))
        return report
    doc, why = _manifest(path)
    if doc is None:
        report.findings.append(Finding("yaml.broken", f"{path} cannot be read: {why}"))
        return report
    found, report.stated, report.read_as = version_findings(doc)
    report.findings += found
    resolved = resolve(pack_dir, doc)
    report.base = resolved.base
    report.findings += resolved.findings
    own, doc = doc, resolved.doc
    missing = [
        key.path
        for key in keys().values()
        if key.level == REQUIRED and "." not in key.path and key.path not in (own if key.path in OWN_KEYS else doc)
    ]
    report.findings += [
        Finding("key.required", f"`{name}` is missing: Arbor cannot load the pack", name) for name in missing
    ]
    report.findings += key_findings(doc)
    dirs = [pack_dir, *([resolved.base_dir] if resolved.base_dir else [])]
    report.findings += _file_findings(doc, dirs)
    report.findings += owed_findings(pack_dir, doc)
    report.findings += search_findings(doc)
    report.findings += lane_findings(doc)
    unusable = any(f.type == UNREADABLE for f in resolved.findings)
    if (
        not missing
        and not unusable
        and all(isinstance(doc[name], dict) for name in ("objective", _VALIDATOR, "workload"))
    ):
        pack = loader.load_pack(pack_dir)
        report.findings += [
            Finding(kind, message) for kind, message in loader.pack_problems(pack, allow_results=allow_results)
        ]
    return report


def packs(root) -> list[Path]:
    """The packs of a checkout: every directory under ``packs/`` with a ``pack.yaml``, each once. A link to a pack
    is that pack's second name, not a second pack; where a checkout cannot hold links it is a plain file, and so
    was never counted there."""
    found: dict[Path, Path] = {}
    entries = sorted((Path(root) / "packs").iterdir(), key=lambda p: (p.is_symlink(), p.name))
    for p in entries:  # the directories first, so a link never takes a pack's place
        if (p / MANIFEST).is_file():
            found.setdefault(p.resolve(), p)
    return sorted(found.values())


# ── a pack that extends a base ───────────────────────────────────────────────────────────────────────────────────────

#: How a derived pack edits a list of its base's instead of replacing it: ``<key>: {add: [...], prepend: [...],
#: drop: [...], replace: {<item>: <new item>}}``. ``drop`` and ``replace`` name an item whole, or by its beginning
#: when one item alone begins with it; ``replace`` keeps the item's place, ``add`` appends, and ``prepend`` puts its
#: items before the base's, in the order written.
LIST_EDITS = (_ADD, "prepend", "drop", "replace")
#: A pack's directories of scripts. Their files may call each other by their own directory, so a derived pack may
#: hold one that is the same as its base's: it is not reported as repeating the base.
CODE_DIRS = (_VALIDATOR, "eval", "tools")


def _is_edit(value) -> bool:
    return isinstance(value, dict) and bool(value) and set(value) <= set(LIST_EDITS)


def _item(items: list, text) -> int | None:
    """Where ``text`` is in ``items``: the item equal to it, else the only one that begins with it."""
    if text in items:
        return items.index(text)
    begins = [
        i for i, item in enumerate(items) if isinstance(item, str) and isinstance(text, str) and item.startswith(text)
    ]
    return begins[0] if len(begins) == 1 else None


def _edited(items: list, edit: dict, path: str, misses: list) -> list:
    """``items`` with ``edit`` applied. What could not be applied goes to ``misses`` as (path, edit, item)."""
    replace, drop, add = edit.get("replace") or {}, edit.get("drop") or [], edit.get("add") or []
    prepend = edit.get("prepend") or []
    if not isinstance(replace, dict) or not all(isinstance(part, list) for part in (drop, add, prepend)):
        misses.append((path, "shape", None))
        return list(items)
    out = list(items)
    for text, new in replace.items():
        at = _item(out, text)
        if at is None:
            misses.append((path, "replace", text))
        else:
            out[at] = new
    for text in drop:
        at = _item(out, text)
        if at is None:
            misses.append((path, "drop", text))
        else:
            del out[at]
    first: list = []
    for item in prepend:
        if item in out or item in first:
            misses.append((path, _ADD, item))
        else:
            first.append(item)
    for item in add:
        if item in out or item in first:
            misses.append((path, _ADD, item))
        else:
            out.append(item)
    return first + out


def merged(base: dict, over: dict, misses: list | None = None, prefix: str = "") -> dict:
    """``over`` laid on ``base``, key by key: a mapping merges, a list or a value replaces, and null takes the key
    out. A list of the base's is edited by ``{add, drop, replace}`` (``LIST_EDITS``); an edit that names an item
    the base does not have is left out and reported in ``misses`` as (path, edit, item)."""
    misses = [] if misses is None else misses
    out = dict(base)
    for key, value in over.items():
        path = f"{prefix}{key}"
        if value is None:
            out.pop(key, None)
        elif _is_edit(value) and isinstance(out.get(key, []), list):
            out[key] = _edited(out.get(key, []), value, path, misses)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merged(out[key], value, misses, f"{path}.")
        else:
            out[key] = value
    return out


@dataclass
class Resolved:
    """A pack as it is loaded: ``doc``, its own ``pack.yaml`` (``own``) merged over its base's when it extends one;
    the base's name and directory; and what is wrong with the extension."""

    doc: dict
    own: dict
    base: str = ""
    base_dir: Path | None = None
    findings: list[Finding] = field(default_factory=list)


def _leaves(doc: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in doc.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out.update(_leaves(value, f"{path}."))
        else:
            out[path] = value
    return out


def _pack_files(pack_dir: Path) -> dict[str, Path]:
    """Every file of a pack but its ``pack.yaml``, by its path in the pack."""
    return {
        p.relative_to(pack_dir).as_posix(): p
        for p in sorted(pack_dir.rglob("*"))
        if p.is_file() and p.name != MANIFEST and "__pycache__" not in p.parts
    }


def _refused(own: dict, kind: str, message: str, fix: str = "") -> Resolved:
    """The pack as its own file says, with the finding that refuses its extension."""
    return Resolved(doc=own, own=own, base=str(own[EXTENDS] or ""), findings=[Finding(kind, message, EXTENDS, fix)])


def _base_of(pack_dir: Path, own: dict) -> dict | Resolved:
    """The manifest of the pack that ``own`` extends; or the refusal, when the extension cannot be used: the base
    is named wrongly, is the pack itself, cannot be read, is no mapping, or extends another."""
    name = own[EXTENDS]
    if not isinstance(name, str) or not name.strip() or "/" in name or "\\" in name or name in (".", ".."):
        return _refused(
            own,
            _EXTENDS_BASE,
            f"`{EXTENDS}` is {name!r}: it names a pack beside this one, by its directory",
            f"write `{EXTENDS}: <the base pack's name>`",
        )
    base_dir = pack_dir.parent / name
    if base_dir.resolve() == pack_dir.resolve():
        return _refused(own, _EXTENDS_BASE, f"the pack extends itself (`{EXTENDS}: {name}`)")
    try:
        base = yaml.safe_load((base_dir / MANIFEST).read_text())
    except (OSError, yaml.YAMLError) as exc:
        return _refused(
            own,
            _EXTENDS_BASE,
            f"the pack extends `{name}`, which cannot be read ({type(exc).__name__}: {base_dir / MANIFEST})",
            "name a pack that is beside this one",
        )
    if not isinstance(base, dict):
        return _refused(own, _EXTENDS_BASE, f"the pack extends `{name}`, whose {MANIFEST} is not a mapping")
    if EXTENDS in base:
        return _refused(
            own,
            "extends.chain",
            f"the pack extends `{name}`, which extends `{base[EXTENDS]}`: one level only",
            f"extend `{base[EXTENDS]}` and state what `{name}` adds, or make `{name}` whole",
        )
    return base


def _same_as_base(own: dict, base: dict, over: dict) -> list[Finding]:
    """A pack whose schema is not its base's, and each value of ``over`` that the base gives already."""
    name = own[EXTENDS]
    findings: list[Finding] = []
    if own.get(SCHEMA_KEY) != base.get(SCHEMA_KEY):
        findings.append(
            Finding(
                "extends.schema",
                f"the pack states {own.get(SCHEMA_KEY) or 'no schema'}, and its "
                f"base `{name}` {base.get(SCHEMA_KEY) or 'none'}",
                EXTENDS,
                "bring both to the same schema",
            )
        )
    theirs = _leaves(base)
    same = sorted(
        path
        for path, value in _leaves(over).items()
        if path not in OWN_KEYS and value is not None and path in theirs and theirs[path] == value
    )
    findings += [
        Finding(
            _EXTENDS_SAME,
            f"`{path}` has the value its base `{name}` gives it",
            path,
            "leave it out: the base's value is the pack's",
        )
        for path in same
    ]
    return findings


def _miss_findings(misses: list, name: str) -> list[Finding]:
    """An edit of the base's list that did nothing: an item added that the base has, an edit of the wrong shape,
    an item the base does not have."""
    findings: list[Finding] = []
    for path, edit, item in misses:
        said = " ".join(str(item).split())
        said = said if len(said) <= 80 else said[:77] + "..."
        if edit == _ADD:
            findings.append(
                Finding(_EXTENDS_SAME, f"`{path}` adds an item its base `{name}` has: {said}", path, "leave it out")
            )
        elif edit == "shape":
            findings.append(
                Finding(
                    "extends.item",
                    f"`{path}` edits its base's list in a form that is not "
                    "`add: [...]`, `prepend: [...]`, `drop: [...]`, "
                    "`replace: {item: new item}`",
                    path,
                    "write `replace` as a mapping and the others as lists",
                )
            )
        else:
            findings.append(
                Finding(
                    "extends.item",
                    f"`{path}` would {edit} an item its base `{name}` does not have, "
                    f"or that several of its items begin with: {said}",
                    path,
                    "name the item whole, or by a beginning only it has",
                )
            )
    return findings


def _same_files(pack_dir: Path, base_dir: Path, name: str) -> list[Finding]:
    """A file of the pack that is its base's, byte for byte. Only where Arbor reads the file through the base: a
    script beside scripts that call it stays (CODE_DIRS)."""
    mine, base_files = _pack_files(pack_dir), _pack_files(base_dir)
    return [
        Finding(
            _EXTENDS_SAME,
            f"{rel} is the same file as its base `{name}`'s",
            rel,
            "remove it: the base's file is the pack's",
        )
        for rel, path in mine.items()
        if rel.split("/")[0] not in CODE_DIRS
        and rel in base_files
        and path.read_bytes() == base_files[rel].read_bytes()
    ]


def resolve(pack_dir, own: dict | None = None) -> Resolved:
    """The pack at ``pack_dir`` as it is loaded. ``own``: its ``pack.yaml`` when the caller has read it. A pack that
    extends nothing resolves to itself. An extension that cannot be used (the base is missing, unreadable, the pack
    itself, or extends another) leaves the pack as its own file says, with the finding that refuses it."""
    pack_dir = Path(pack_dir)
    if own is None:
        own = yaml.safe_load((pack_dir / MANIFEST).read_text())
    if not isinstance(own, dict):
        raise ValueError(f"{pack_dir / MANIFEST} is not a mapping")
    if EXTENDS not in own:
        return Resolved(doc=own, own=own)
    base = _base_of(pack_dir, own)
    if isinstance(base, Resolved):
        return base
    name = own[EXTENDS]
    base_dir = pack_dir.parent / name
    over = {key: value for key, value in own.items() if key != EXTENDS}
    findings = _same_as_base(own, base, over)
    misses: list = []
    doc = merged(base, over, misses)
    findings += _miss_findings(misses, name)
    findings += _same_files(pack_dir, base_dir, name)
    return Resolved(doc=doc, own=own, base=name, base_dir=base_dir, findings=findings)


def origins(pack_dir) -> dict:
    """Where each part of a resolved pack comes from: its keys (``pack``, or its base's name) and its files."""
    pack_dir = Path(pack_dir)
    resolved = resolve(pack_dir)
    own = _leaves({k: v for k, v in resolved.own.items() if k != EXTENDS})

    def origin(path: str) -> str:
        if path in own or not resolved.base:
            return pack_dir.name
        if any(mine.startswith(f"{path}.") for mine in own):  # a list of the base's, edited by the pack
            return f"{resolved.base}, edited by {pack_dir.name}"
        return resolved.base

    keys_from = {path: origin(path) for path in _leaves(resolved.doc)}
    files = dict.fromkeys(_pack_files(pack_dir), pack_dir.name)
    if resolved.base_dir:
        for rel in _pack_files(resolved.base_dir):
            files.setdefault(rel, resolved.base)
    return {
        "pack": pack_dir.name,
        "extends": resolved.base or None,
        "manifest": resolved.doc,
        "keys": keys_from,
        "files": dict(sorted(files.items())),
        "removed": sorted(p for p, v in own.items() if v is None),
    }


# ── what the code reads through the definition ───────────────────────────────────────────────────────────────────────


def bench_repeats(measurement: dict | None, config: dict | None = None) -> int:
    """Replays per measurement: the pack's ``bench_repeats``, else the config's, else the pack's ``count`` (the alias
    older packs wrote), else 1."""
    measurement, config = measurement or {}, config or {}
    for value in (measurement.get(REPEATS[0]), config.get(REPEATS[0]), measurement.get(REPEATS[1])):
        if value:
            try:
                return max(1, int(value))
            except (TypeError, ValueError):
                continue
    return 1


def start(pack_dir, mode: str, allow_results: bool = False) -> tuple[list[str], list[str]]:
    """What a start on this pack meets: (why it is refused, the warnings it gives), by each finding's type in
    ``mode`` (``component`` or ``standalone``)."""
    report = check(pack_dir, allow_results=allow_results)
    refused = [f.message for f in report.findings if f.answer(mode) == REFUSED]
    warnings = [
        f"pack {report.pack}: {f.message}" + (f" ({f.fix})" if f.fix else "")
        for f in report.findings
        if f.answer(mode) == WARNING
    ]
    return list(dict.fromkeys(refused)), list(dict.fromkeys(warnings))


def stamp(pack_dir) -> bool:
    """State the current schema as the pack's first key, above everything but its leading comments; False when the
    pack already states one. The file's other lines are left as they are."""
    path = Path(pack_dir) / MANIFEST
    lines = path.read_text().splitlines(keepends=True)
    doc = yaml.safe_load("".join(lines))
    if not isinstance(doc, dict):
        raise ValueError(f"{path} is not a mapping")
    if SCHEMA_KEY in doc:
        return False
    first = next(i for i, line in enumerate(lines) if line.strip() and not line.lstrip().startswith("#"))
    lines.insert(first, f"{SCHEMA_KEY}: {ID}\n")
    path.write_text("".join(lines))
    return True
