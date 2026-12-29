# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's skills and skill families as Arbor finds them, and what is wrong with them.

- **A flat skill** is ``<root>/.claude/skills/<name>/SKILL.md``, named ``<name>``.
- **A family** is ``<root>/.claude/skills/<family>/``, marked by its ``family.json`` (``name``, ``description``,
  ``version``, ``author``). Its skills are ``<family>/<name>/SKILL.md``, named ``<family>:<name>``; a folder of it
  without a ``SKILL.md`` (``shared/``) holds files its skills share, which they link as ``../shared/<file>``.
  Contributed skills come as families.
- **A name resolves** to its ``SKILL.md`` by its colon (``resolve``): ``dossier:discover`` is
  ``.claude/skills/dossier/discover/SKILL.md``, ``profiler`` is ``.claude/skills/profiler/SKILL.md``.

Claude Code finds a skill one directory deep only, so it finds the flat skills itself and none of a family's: Arbor
hands a family to the agent as a Claude Code plugin it builds for the session (``arbor/skills.py``). Claude Code reads
a skill's front matter; a missing or unparseable one loads the skill with no fields, so Arbor refuses it.

Arbor's own key is ``metadata.arbor`` (``arbor/lifecycle/__init__.py``):

- **``type``:** ``runtime`` (the default), ``development`` or ``launcher``;
- **how a runtime skill takes part:** ``modes`` (``use`` alone when it names none), and where: ``chapter`` for ``run``,
  ``chapters`` for ``use`` (every chapter when it names none), ``triggers`` and ``blocking`` for ``trigger``;
  ``owed`` and ``unpaid`` for a ``use`` skill the agent must use at set turns (arbor/lifecycle/owed.py);
- **its order in a chapter:** ``after`` and ``before``;
- **what it writes and needs:** ``produces``, ``reuse_key`` and ``gpu``.

A skill for developing Arbor (``type: development``) or for launching or hosting it (``type: launcher``) declares
nothing that places a skill in a campaign. It lives in a family that holds only skills of its type
(``development_families``, ``launcher_families``), which a campaign never loads.

A launcher skill cites only what the host contract has (arbor/interface.py), checked by ``check`` (``Citations``):

- **a name in code** (`` `phase_deadline` ``, `` `exit.json` ``, `` `component.interface` ``): one of the contract's
  names (``interface.vocabulary``), each part of a dotted name or a path one of them; or a file of the tree, a skill, a
  placeholder (``C``, ``NNNN``, ``<id>``), a number or a JSON literal;
- **a command in code** (`` `python3 -m arbor send --session S --kind stop` ``): a contract command, and each flag one
  that command takes; ``python3 -m arbor.<module>`` a module of the tree.

So a skill never sends a launcher to an event, a record or a flag the Arbor it runs does not have.

``python3 -m arbor.skillcheck [ROOT]`` prints every error and warning, and exits 1 on an error. The tests run it over
the repository.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from arbor import lifecycle

_MODE_RUN = "run"
_MODE_USE = "use"
_UTF8 = "utf-8"

SKILLS_DIR = Path(".claude") / "skills"
#: What marks a folder of ``SKILLS_DIR`` as a family, and what it says about it.
FAMILY_FILE = "family.json"
SKILL_FILE = "SKILL.md"
#: Claude Code truncates a skill's description and ``when_to_use`` together past this, in the listing every agent reads.
DESCRIPTION_CHARS = 1536
#: Claude Code's guidance for a ``SKILL.md``; what is longer goes to files it links.
SKILL_LINES = 500
#: The keys of ``metadata.arbor`` that hold lists of names or paths.
LIST_KEYS = ("modes", "chapters", "triggers", "after", "before", "produces", "reuse_key", "overlaps")
ARBOR_KEYS = ("type", *LIST_KEYS, "chapter", "gpu", "blocking", "owed", "unpaid", "lookups")
#: Each mode's placement keys: a skill naming one without its mode is refused.
PLACEMENT = {
    "chapter": _MODE_RUN,
    "chapters": _MODE_USE,
    "triggers": "trigger",
    "blocking": "trigger",
    "owed": _MODE_USE,
    "unpaid": _MODE_USE,
    "lookups": _MODE_RUN,
}
FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*(\n|\Z)", re.DOTALL)


@dataclass(frozen=True)
class Skill:
    """A skill as found: its name (``family:name`` in a family), its directory, its front matter and length."""

    name: str
    path: Path
    front: dict
    lines: int
    family: str | None = None

    @property
    def arbor(self) -> dict:
        """Its ``metadata.arbor``, ``{}`` when it has none."""

        metadata = self.front.get("metadata")
        found = metadata.get("arbor") if isinstance(metadata, dict) else None
        return found if isinstance(found, dict) else {}

    @property
    def type(self) -> str:
        """Its type (``lifecycle.TYPES``): ``runtime`` when it declares none."""

        kind = self.arbor.get("type")
        return kind if isinstance(kind, str) and kind else lifecycle.RUNTIME

    @property
    def development(self) -> bool:
        """Whether it is for developing Arbor, never a campaign's (``type: development``)."""

        return self.type == lifecycle.DEVELOPMENT

    @property
    def outside(self) -> bool:
        """Whether a campaign never loads it: a development or a launcher skill (``lifecycle.OUTSIDE``)."""

        return self.type in lifecycle.OUTSIDE

    @property
    def modes(self) -> tuple[str, ...]:
        """The ways it takes part in a campaign: ``use`` alone when it declares none, as every skill was used before
        chapters; none for a development or a launcher skill."""

        if self.outside:
            return ()
        modes = self.arbor.get("modes")
        return tuple(modes) if isinstance(modes, list) and modes else (_MODE_USE,)


def front_matter(text: str) -> tuple[dict | None, str]:
    """A ``SKILL.md``'s front matter, and why it could not be read (``""`` when it could)."""

    found = FRONT.match(text)
    if found is None:
        return None, "no front matter (a --- block at the top)"
    try:
        front = yaml.safe_load(found.group(1))
    except yaml.YAMLError as exc:
        return None, f"front matter is not YAML: {str(exc).splitlines()[0]}"
    if not isinstance(front, dict):
        return None, "front matter is not a mapping"
    return front, ""


def description(path: Path) -> str:
    """A skill's description on one line, read as YAML (a folded ``>-`` included); ``""`` without one."""

    try:
        front, _ = front_matter((path / SKILL_FILE).read_text(encoding=_UTF8))
    except OSError:
        return ""
    text = (front or {}).get("description")
    return " ".join(text.split()) if isinstance(text, str) else ""


def _skill(path: Path, name: str, family: str | None = None) -> Skill:
    text = (path / SKILL_FILE).read_text(encoding=_UTF8)
    front, _ = front_matter(text)
    return Skill(name, path, front or {}, len(text.splitlines()), family)


def families(root: Path) -> dict[str, Path]:
    """The families under ``root``, by name: each folder of ``.claude/skills/`` with a ``family.json``."""

    base = root / SKILLS_DIR
    if not base.is_dir():
        return {}
    return {path.name: path for path in sorted(base.iterdir()) if (path / FAMILY_FILE).is_file()}


def family_skills(path: Path) -> list[Path]:
    """A family's skill folders: each folder of it with a ``SKILL.md``."""

    return [skill for skill in sorted(path.iterdir()) if (skill / SKILL_FILE).is_file()]


def resolve(root: Path, name: str) -> Path:
    """The ``SKILL.md`` a skill's name stands for, whether or not it exists: a family's skill for ``family:name``, a
    flat skill otherwise."""

    family, _, skill = name.partition(":")
    folder = Path(family, skill) if skill else Path(family)
    return Path(root) / SKILLS_DIR / folder / SKILL_FILE


def find(root: Path) -> dict[str, Skill]:
    """Every skill under ``root``, by name: the flat ones and each family's."""

    found: dict[str, Skill] = {}
    flat = root / SKILLS_DIR
    if flat.is_dir():
        for path in sorted(flat.iterdir()):
            if (path / SKILL_FILE).is_file():
                found[path.name] = _skill(path, path.name)
    for family, path in families(root).items():
        for skill in family_skills(path):
            found[f"{family}:{skill.name}"] = _skill(skill, f"{family}:{skill.name}", family)
    return found


def skill_problems(skill: Skill) -> tuple[list[str], list[str]]:
    """A skill's errors and warnings."""

    where = skill.name
    front, why = front_matter((skill.path / SKILL_FILE).read_text(encoding=_UTF8))
    if front is None:
        return [f"{where}: {why}"], []
    errors, warnings = [], []
    if "name" in front and front["name"] != skill.path.name:
        errors.append(f"{where}: name {front['name']!r} is not its directory's, {skill.path.name!r}")
    text = front.get("description")
    if not isinstance(text, str) or not text.strip():
        errors.append(f"{where}: no description, which is what an agent chooses it by")
    elif len(text) + len(str(front.get("when_to_use") or "")) > DESCRIPTION_CHARS:
        warnings.append(f"{where}: description and when_to_use pass {DESCRIPTION_CHARS} characters; the rest is cut")
    if skill.lines > SKILL_LINES:
        warnings.append(f"{where}: SKILL.md has {skill.lines} lines, over {SKILL_LINES}; move detail to linked files")
    errors += _arbor_errors(skill, front)
    if "run" in skill.modes and front.get("disable-model-invocation") is not True:
        warnings.append(f"{where}: a run skill without disable-model-invocation: true, so agents may pick it")
    triggers = skill.arbor.get("triggers") if isinstance(skill.arbor.get("triggers"), list) else []
    warnings += [
        f"{where}: metadata.arbor.triggers: {event} is a retired event, {lifecycle.RETIRED_EVENTS[event]}: "
        f"the skill never runs on it (refused as unknown after this release)"
        for event in triggers
        if event in lifecycle.RETIRED_EVENTS
    ]
    return errors, warnings


def _arbor_errors(skill: Skill, front: dict) -> list[str]:
    metadata = front.get("metadata")
    if metadata is None or not isinstance(metadata, dict) or "arbor" not in metadata:
        return []
    arbor = metadata["arbor"]
    where = f"{skill.name}: metadata.arbor"
    if not isinstance(arbor, dict):
        return [f"{where} must be a mapping"]
    errors = _shape_errors(arbor, where)
    if skill.outside:
        return errors + _outside_errors(skill, arbor, where)
    return errors + _placed_errors(skill, arbor, where) + _flag_errors(arbor, where) + _owed_errors(arbor, where)


def _shape_errors(arbor: dict, where: str) -> list[str]:
    """What is wrong with ``metadata.arbor`` whatever the skill is: a key it does not know, a list that is none,
    an unknown type, an unknown mode."""
    errors = [f"{where}: unknown key {key!r}" for key in arbor if key not in ARBOR_KEYS]
    for key in LIST_KEYS:
        value = arbor.get(key)
        if value is not None and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
            errors.append(f"{where}.{key} must be a list of strings: {value!r}")
    kind = arbor.get("type", lifecycle.RUNTIME)
    if kind not in lifecycle.TYPES:
        errors.append(f"{where}.type: unknown type {kind!r} (types: {', '.join(lifecycle.TYPES)})")
    errors += [
        f"{where}.modes: unknown mode {mode!r} (modes: {', '.join(lifecycle.MODES)})"
        + ("; a skill for developing Arbor declares type: development" if mode == "develop" else "")
        for mode in arbor.get("modes") or []
        if mode not in lifecycle.MODES
    ]
    return errors


def _outside_errors(skill: Skill, arbor: dict, where: str) -> list[str]:
    """A skill that takes no part in a campaign: every key that would place it, and a flat one."""
    errors = [
        f"{where}.{key}: a {skill.type} skill takes no part in a campaign"
        for key in ARBOR_KEYS
        if key != "type" and key in arbor
    ]
    if skill.family is None:
        errors.append(
            f"{skill.name}: a {skill.type} skill belongs in a family, which a campaign never "
            f"loads; a flat one loads with the project's skills"
        )
    return errors


def _placed_errors(skill: Skill, arbor: dict, where: str) -> list[str]:
    """Where a campaign's skill is placed: a placement for a mode it does not declare, and its chapters."""
    errors = [
        f"{where}.{key} places a {mode} skill, and it does not declare the {mode} mode"
        for key, mode in PLACEMENT.items()
        if key in arbor and mode not in skill.modes
    ]
    chapter = arbor.get("chapter")
    if chapter is not None and chapter not in lifecycle.CHAPTER_NAMES:
        errors.append(f"{where}.chapter: unknown chapter {chapter!r}")
    elif chapter is None and "run" in skill.modes:
        errors.append(f"{where}.chapter: a run skill names the chapter it runs in")
    errors += [
        f"{where}.chapters: unknown chapter {name!r}"
        for name in arbor.get("chapters") or []
        if isinstance(name, str) and name not in lifecycle.CHAPTER_NAMES
    ]
    return errors


def _flag_errors(arbor: dict, where: str) -> list[str]:
    """A campaign's skill: an event it cannot be triggered by, a switch that is no boolean, a lookup's value."""
    errors = [
        f"{where}.triggers: unknown event {event!r}"
        for event in arbor.get("triggers") or []
        if event not in lifecycle.EVENT_NAMES and event not in lifecycle.RETIRED_EVENTS
    ]
    errors += [
        f"{where}.{key} must be true or false"
        for key in ("gpu", "blocking")
        if key in arbor and not isinstance(arbor[key], bool)
    ]
    # A run skill whose turn owes a knowledge lookup (arbor/chapters.py ``owes_lookup``): the one value there is.
    if "lookups" in arbor and arbor["lookups"] != "owed":
        errors.append(f'{where}.lookups must be "owed" (the skill\'s turn owes a knowledge lookup), or be left out')
    return errors


def _owed_errors(arbor: dict, where: str) -> list[str]:
    """When the agent of its chapters must use the skill (arbor/lifecycle/owed.py), and what a turn that did not costs."""
    from arbor.lifecycle import owed

    errors: list[str] = []
    if owed.KEY in arbor:
        errors += owed.errors(arbor[owed.KEY], f"{where}.{owed.KEY}")
    if owed.UNPAID_KEY in arbor:
        if arbor[owed.UNPAID_KEY] not in owed.UNPAID:
            errors.append(
                f"{where}.{owed.UNPAID_KEY}: {arbor[owed.UNPAID_KEY]!r} is not one of {', '.join(owed.UNPAID)}"
            )
        if owed.KEY not in arbor:
            errors.append(
                f"{where}.{owed.UNPAID_KEY} says what an owed skill costs, and the skill declares no {owed.KEY}"
            )
    return errors


def manifest(path: Path) -> dict:
    """A family's ``family.json``; ``{}`` when it cannot be read."""

    try:
        found = json.loads((path / FAMILY_FILE).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def family_problems(path: Path) -> list[str]:
    """A family's errors: its ``family.json``, its name, that it holds a skill and is not a skill itself."""

    where = (SKILLS_DIR / path.name).as_posix()
    try:
        found = json.loads((path / FAMILY_FILE).read_text(encoding=_UTF8))
    except (OSError, ValueError) as exc:
        return [f"{where}: {FAMILY_FILE} cannot be read: {exc}"]
    errors = []
    if not isinstance(found, dict) or found.get("name") != path.name:
        errors.append(f"{where}: {FAMILY_FILE}'s name must be {path.name!r}, its folder's")
    elif not str(found.get("description") or "").strip():
        errors.append(f"{where}: {FAMILY_FILE} has no description")
    if (path / SKILL_FILE).is_file():
        errors.append(f"{where}: a family is not a skill; its {SKILL_FILE} belongs in a folder of its own")
    skills = family_skills(path)
    if not skills:
        errors.append(f"{where}: no <name>/{SKILL_FILE}")
        return errors
    kinds = sorted({_skill(skill, skill.name, path.name).type for skill in skills})
    if len(kinds) > 1:
        errors.append(f"{where}: mixes {' and '.join(kinds)} skills; a family's skills are all one type")
    return errors


def families_of(root: Path, kind: str) -> set[str]:
    """The families holding a skill of type ``kind``."""

    return {skill.family for skill in find(root).values() if skill.family is not None and skill.type == kind}


def development_families(root: Path) -> set[str]:
    """The families for developing Arbor: those holding a development skill. A campaign never loads one."""

    return families_of(root, lifecycle.DEVELOPMENT)


def launcher_families(root: Path) -> set[str]:
    """The families for launching or hosting Arbor: those holding a launcher skill. A campaign never loads one."""

    return families_of(root, lifecycle.LAUNCHER)


def outside_families(root: Path) -> set[str]:
    """Every family a campaign never loads: those holding a development or a launcher skill."""

    return {skill.family for skill in find(root).values() if skill.family is not None and skill.outside}


# ── what a launcher skill cites ───────────────────────────────────────────────

_SPAN = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_FENCE = re.compile(r"^\s*(```|~~~)")
_COMMAND = re.compile(r"\barbor\s+([a-z][a-z-]*)")
_MODULE = re.compile(r"-m\s+(arbor(?:\.[A-Za-z_]\w*)+)")
_FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
#: Placeholders a skill writes for a value: C, NNNN, <id>, *, ...
_PLACEHOLDER = re.compile(r"^(<[^>]*>|[A-Z]|N+|\*|\.\.\.?)$")
_LITERAL = re.compile(r"^(-?\d+(\.\d+)?|true|false|null|\"[^\"]*\"|'[^']*')$")
#: A word in a phrase that names something: with an underscore, a dot or a slash in it; a JSON key.
_NAMED = re.compile(r"[\w<>*-]*[_./][\w.<>*/-]*")
_KEY = re.compile(r"\"([A-Za-z_][\w.-]*)\"\s*:")


def _flags(p) -> set[str]:
    """Every option string of an argparse parser and of its sub-commands'."""

    import argparse

    found: set[str] = set()
    for action in p._actions:
        found.update(s for s in action.option_strings if s.startswith("--"))
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                found |= _flags(sub)
    return found


def command_flags() -> dict[str, set[str]]:
    """Each Arbor command's flags, from the parsers the commands build (``--payload`` with each)."""

    from arbor.cli import check as check_cmd
    from arbor import interface
    from arbor.cli import repin, status
    from arbor.records import inbox, usage
    from arbor.cli import payload

    found: dict[str, set[str]] = {}
    for command in payload.COMMANDS:
        actions = payload.ACTIONS.get(command, (None,))
        found[command] = set().union(*(_flags(payload.parser(command, action=a)) for a in actions))
    found["run"] |= _flags(payload.parser("run", dry_run=True)) | {"--dry-run"}
    for command, module in (
        ("check", check_cmd),
        ("status", status),
        ("send", inbox),
        ("interface", interface),
        ("repin", repin),
        ("usage", usage),
    ):
        found[command] = _flags(module.parser())
    found["schema"] = {"--markdown", "--write"}  # its parser is built inside its main
    from arbor.launcher import run as launcher

    found["launch"] = _flags(launcher.parser()) | found["master"]  # it passes the commands' own flags on
    return {command: flags | {"--payload", "--help"} for command, flags in found.items()}


@dataclass
class Citations:
    """What a launcher skill may cite, from this Arbor (``of``): the contract's names, its commands and their flags, and
    its tree's files and modules (``tree``, this checkout)."""

    tree: Path
    names: set[str]
    commands: dict[str, set[str]]

    @classmethod
    def of(cls) -> Citations:
        from arbor import interface

        doc = interface.contract()
        flags = command_flags()
        return cls(interface.ROOT, interface.vocabulary(doc), {c: flags.get(c, {"--help"}) for c in doc["commands"]})

    def _name(self, word: str, skills: set[str]) -> bool:
        return bool(
            not word or _PLACEHOLDER.match(word) or _LITERAL.match(word) or word in self.names or word in skills
        )

    def _known(self, token: str, skills: set[str]) -> bool:
        """A name the contract defines, or a file of the tree, a skill, a placeholder, a number or a literal; a path
        or a dotted name whose every part is one."""

        token = token.strip().rstrip(".,;:")
        if token.endswith(")") and "(" in token:  # a call: the name before it
            token = token[: token.index("(")]
        if "=" in token:  # KEY=VALUE: the key
            token = token.split("=", 1)[0]
        if self._name(token, skills):
            return True
        if token.startswith("--"):
            return any(token in flags for flags in self.commands.values())
        if not token.startswith(("/", "~")) and (self.tree / token.rstrip("/")).exists():
            return True
        parts = [part for part in token.split("/") if part]
        return bool(parts) and all(
            self._name(part, skills) or all(self._name(p, skills) for p in part.split(".")) for part in parts
        )

    def errors(self, skill: Skill, skills: set[str]) -> list[str]:
        """What ``skill`` cites that this Arbor does not have."""

        text = (skill.path / SKILL_FILE).read_text(encoding=_UTF8)
        body = FRONT.sub("", text, count=1)
        out: list[str] = []
        fenced = False
        for line in body.splitlines():
            if _FENCE.match(line):
                fenced = not fenced
                continue
            spans = [line] if fenced else _SPAN.findall(line)
            for span in spans:
                out += self._span(skill, span.strip(), skills, fenced)
        return list(dict.fromkeys(out))

    def _span(self, skill: Skill, span: str, skills: set[str], fenced: bool) -> list[str]:
        where = f"{skill.name}: `{span}`" if not fenced else f"{skill.name}: {span!r}"
        commands = _COMMAND.findall(span)
        out = self._cited(where, span, commands)
        if commands or fenced or _MODULE.search(span):
            return out
        return out + self._named(where, span, skills)

    def _cited(self, where: str, span: str, commands: list[str]) -> list[str]:
        """The commands, the modules and the flags a span cites that this Arbor does not have."""
        out = []
        for command in commands:
            if command not in self.commands:
                out.append(
                    f"{where}: `arbor {command}` is not a command of the contract ({', '.join(sorted(self.commands))})"
                )
        for module in _MODULE.findall(span):
            path = self.tree / Path(*module.split("."))
            if not path.with_suffix(".py").is_file() and not (path / "__init__.py").is_file():
                out.append(f"{where}: `{module}` is not a module of the tree")
        flags = _FLAG.findall(span)
        if commands and commands[0] in self.commands:
            takes = self.commands[commands[0]]
            out += [f"{where}: `arbor {commands[0]}` takes no {flag}" for flag in flags if flag not in takes]
        else:
            out += [
                f"{where}: {flag} is no command's flag"
                for flag in flags
                if not any(flag in f for f in self.commands.values())
            ]
        return out

    def _named(self, where: str, span: str, skills: set[str]) -> list[str]:
        """The names in a span that cites no command and no module which are neither the contract's nor a file of
        the tree."""
        if not re.search(r"\s", span):
            words = [] if span.startswith("--") else [span]
        else:
            words = [w for w in _NAMED.findall(span) if not _FLAG.match(w)] + _KEY.findall(span)
        return [
            f"{where}: {word!r} is not a name of the host contract (python3 -m arbor interface --json), nor a "
            f"file of the tree"
            for word in dict.fromkeys(words)
            if not self._known(word, skills)
        ]


def check(root: Path) -> tuple[list[str], list[str]]:
    """Every error and warning of the skills and families under ``root``; a launcher skill's citations among them."""

    errors: list[str] = []
    warnings: list[str] = []
    for path in families(root).values():
        errors += family_problems(path)
    found = find(root)
    for skill in found.values():
        problems, warned = skill_problems(skill)
        errors += problems
        warnings += warned
    launchers = [skill for skill in found.values() if skill.type == lifecycle.LAUNCHER]
    if launchers:
        cites = Citations.of()
        names = set(found) | {name.split(":", 1)[-1] for name in found} | set(families(root))
        for skill in launchers:
            errors += cites.errors(skill, names)
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]) if args else Path(__file__).resolve().parent.parent
    errors, warnings = check(root)
    for line in warnings:
        print(f"warning: {line}")
    for line in errors:
        print(f"error: {line}")
    print(f"{len(find(root))} skills, {len(families(root))} families: {len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
