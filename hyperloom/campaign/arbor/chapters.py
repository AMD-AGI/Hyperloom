# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor runs a chapter's ``run`` skills, each in an agent turn of its own (arbor/lifecycle/__init__.py, mode ``run``).

A turn in a chapter whose pack lists ``run`` skills is not the main agent's: Arbor runs the skills in order. For
``map``, that is the benchmark's, then ``map.discover``'s, ``map.measure``'s and ``map.directions``'s. For
``round_end``, it is that chapter's own.

**Each skill gets:**
- **its own agent turn,** dispatched as ``/<skill> <brief>``: a skill marked ``disable-model-invocation`` is not one
  an agent picks, but a dispatch runs it;
- **a brief,** written under ``<session>/runs/``: the campaign, the chapter, the files it must write, and the
  program the main agent would have read;
- **its chapter's ``use`` skills** and the pack's families.

**After its turn,** Arbor checks that the files the skill declares (``metadata.arbor.produces``) exist. A skill whose
files are there, for the same ``reuse_key`` values as its last complete run, is skipped (``fresh``). A skill that
leaves one missing stops the chapter, and the next turn takes it up again.

**What the iteration sees:** the skills' outputs, joined, then ``INTENT: LEARN`` and a ``DONE:`` line naming what
ran, so it is booked as the map's writing is today. The last skill's ``DIRECTIONS:`` line sets the map, so a dossier
pass exits ``mapped`` after ``map.directions``. Each run, skip or stop is written to the journal (``lifecycle.record``,
kind ``run``).

**Placeholders in ``produces``:**
- ``{dossier}``: ``docs/dossier/<name>/`` in the Arbor tree, ``<name>`` the config's ``dossier``, else the campaign's
  identity as a slug;
- ``{benchmark}``: ``benchmarks/<name>/``, ``<name>`` the config's ``benchmark``, else the pack's name;
- ``{session}``: the session directory;
- ``{workspace}``: the workspace root.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from arbor import lifecycle
from arbor.lifecycle import conflicts

#: A campaign's attribute that holds its config.
_CONFIG_ATTR = "config"
_UTF8 = "utf-8"

RUNS_DIR = "runs"
DOSSIER_ROOT = Path("docs") / "dossier"
BENCHMARK_ROOT = Path("benchmarks")
#: The chapters a turn in each chapter runs the ``run`` skills of, in order.
TURN_CHAPTERS = {lifecycle.MAP: ("benchmark", *lifecycle.MAP_CHAPTERS), "round_end": ("round_end",)}
DONE, INCOMPLETE, FRESH = "done", "incomplete", "fresh"
SLUG = re.compile(r"[^a-z0-9.]+")


@dataclass(frozen=True)
class Run:
    """A ``run`` skill as a turn runs it: its chapter, its name, and its declared files and reuse key."""

    chapter: str
    skill: str
    produces: tuple[str, ...]
    reuse_key: tuple[str, ...]
    lookups: bool = False  # its turn owes a knowledge lookup (``metadata.arbor.lookups: owed``)


def slug(text: str) -> str:
    """``text`` as a directory name: lower case, runs of other characters as one ``-``."""

    return SLUG.sub("-", text.lower()).strip("-.") or "campaign"


def places(campaign, session_dir, arbor_root) -> dict[str, str]:
    """The values of ``produces``'s placeholders for this campaign."""

    config = getattr(campaign, _CONFIG_ATTR, None) or {}
    dossier = str(config.get("dossier") or slug(str(getattr(campaign, "identity", "") or "campaign")))
    benchmark = str(config.get("benchmark") or getattr(campaign.pack, "name", "") or "benchmark")
    return {
        "dossier": str(Path(dossier) if Path(dossier).is_absolute() else Path(arbor_root) / DOSSIER_ROOT / dossier),
        "benchmark": str(Path(arbor_root) / BENCHMARK_ROOT / benchmark),
        "session": str(session_dir),
        "workspace": str(config.get("workspace_root") or ""),
    }


def resolve(pattern: str, values: dict[str, str]) -> Path:
    """A ``produces`` pattern with its placeholders filled; an unknown one is left as it is."""

    return Path(re.sub(r"\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), pattern))


def turn_runs(campaign, chapter: str, arbor_root) -> list[Run]:
    """The ``run`` skills a turn in ``chapter`` runs, in order, with what each declares; ``[]`` when there are none."""

    from arbor import skillcheck

    plan = lifecycle.declared(campaign)
    if plan is None:
        return []
    found = skillcheck.find(Path(arbor_root))
    session = lifecycle.session_of(campaign)
    if session:  # a merged skill declares what it produces itself
        _names, found = conflicts.applied(session, list(plan.load), found)
    runs = []
    for each in TURN_CHAPTERS.get(chapter, ()):
        for name in plan.runs(each):
            meta = found[name].arbor if name in found else {}
            runs.append(
                Run(
                    each,
                    name,
                    tuple(meta.get("produces") or ()),
                    tuple(meta.get("reuse_key") or ()),
                    meta.get("lookups") == LOOKUPS_OWED,
                )
            )
    return runs


#: ``metadata.arbor.lookups`` of a run skill whose turn owes a knowledge lookup, and the skill that pays it.
LOOKUPS_OWED = "owed"
KNOWLEDGE_SKILL = "knowledge:search"


def owes_lookup(campaign, run: Run, uses: list[str]) -> bool:
    """Whether ``run``'s turn owes a knowledge lookup: the skill says so, the campaign loads the search where the
    skill runs, and the config has not turned the debts off (``knowledge.lookups: "off"``, ``skills_owed: false``)."""
    config = getattr(campaign, _CONFIG_ATTR, None) or {}
    off = (config.get("knowledge") or {}).get("lookups") == "off" or config.get("skills_owed") is False
    return run.lookups and KNOWLEDGE_SKILL in uses and not off


def owed_lines(campaign, run: Run) -> list[str]:
    """What the brief says of the debt, and of the chapter's own budget."""
    from arbor.knowledge import search

    block = ((getattr(campaign, _CONFIG_ATTR, None) or {}).get("knowledge") or {}).get("budget") or {}
    budget = ", ".join(f"{verb} {int(block.get(verb, n))}" for verb, n in search.BUDGET.items())
    return [
        "This skill owes a knowledge lookup. Where its pages say what a kernel is, what it costs, or what could run",
        "in its place, search the campaign's knowledge first (`python3 -m arbor.knowledge find|get|ask`, the",
        f"`{KNOWLEDGE_SKILL}` skill) and cite what you used as the search gives it",
        "(`<source>@<pin>:<path>#L<start>-<end>`). A page you did not find says so in one line. Arbor reads the",
        "search's log and your files when the turn ends, and records whether the debt was paid.",
        f"This chapter has a budget of its own: {budget}.",
    ]


def lookups_paid(session_dir, run: Run, iteration: int, outputs: list[Path]) -> dict:
    """What ``run``'s turn did with its debt: the calls the search logged for this chapter in this iteration (a
    refused one and a failed one are no lookup), how many of the citations in the skill's files name a page one of
    those calls returned, and ``state``: ``paid`` with a call and such a citation, else ``unpaid``."""
    from arbor.knowledge import search

    calls, pages = 0, set()
    for rec in search._records(Path(session_dir)):
        if rec.get("iteration") != iteration or rec.get("chapter") != run.chapter:
            continue
        if rec.get("refused") or rec.get("failed") or rec.get("verb") not in search.BUDGET:
            continue
        calls += 1
        named = rec.get("hits") or rec.get("claims") or ([rec.get("query")] if rec.get("verb") == "get" else [])
        pages.update(str(c).split("#", 1)[0] for c in named)
    cited = 0
    for path in outputs:
        try:
            text = path.read_text(encoding=_UTF8, errors="replace")
        except OSError:
            continue
        cited += sum(1 for m in search.CITE_IN_TEXT.finditer(text) if m.group(0).split("#", 1)[0] in pages)
    return {"owed": True, "calls": calls, "cited": cited, "state": "paid" if calls and cited else "unpaid"}


def _record_path(session_dir, skill: str) -> Path:
    return Path(session_dir) / RUNS_DIR / f"{skill.replace(':', '__')}.json"


#: The chapters whose run skills write the directions, and so are told the map's length (arbor/directions/).
LENGTH_CHAPTERS = ("map.directions", "round_end")


#: A reuse key that is not a config key: the launch the campaign serves (its ``server_flags`` and ``server_env``), as
#: the profile gate stamps it (arbor/profile_gate.py ``launch_hash``). A skill that measures what is served names it:
#: its files describe one launch, and after a launch change the gate no longer counts its profile.
LAUNCH_KEY = "launch"


def _reuse(campaign, run: Run) -> dict[str, str]:
    """``run``'s reuse key, from the config; ``directions_length`` as it resolves, so its default counts as set, and
    ``launch`` as the hash of the configured launch."""
    from arbor import directions, profile_gate

    config = getattr(campaign, _CONFIG_ATTR, None) or {}

    def value(key: str) -> str:
        if key == "directions_length":
            return directions.length(campaign)
        if key == LAUNCH_KEY:
            return profile_gate.launch_hash(config)
        return str(config.get(key, ""))

    return {key: value(key) for key in run.reuse_key}


def settings(campaign, run: Run) -> list[str]:
    """The campaign settings ``run``'s skill reads from its brief, for the chapters that write the directions: the
    map's length, the kernel lane when one runs, and the upstream look's spec when the pack ships one."""
    from arbor import directions, stretch

    if run.chapter not in LENGTH_CHAPTERS:
        return []
    said = [stretch.lane_text(campaign), directions.upstream_text(campaign)]
    return [f"- {directions.length_text(campaign)}"] + [f"- {each}" for each in said if each]


def fresh(session_dir, run: Run, outputs: list[Path], reuse: dict[str, str]) -> bool:
    """Whether ``run``'s last complete run stands: every file it declares is there, for the same reuse key."""

    try:
        record = json.loads(_record_path(session_dir, run.skill).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return False
    was = record.get("reuse")
    if isinstance(was, dict) and LAUNCH_KEY in reuse and LAUNCH_KEY not in was:
        # A run recorded before the skill named its launch: it stands, as it did. Its next run records the launch.
        was = {**was, LAUNCH_KEY: reuse[LAUNCH_KEY]}
    return record.get("status") == DONE and was == reuse and bool(outputs) and all(path.exists() for path in outputs)


@dataclass(frozen=True)
class Parts:
    """What a brief says beside its skill and its iteration: the files the turn writes, where things are
    (``places``), the campaign's program, the lines under Settings (``settings``), and ``owed``, what the turn
    owes (``owed_lines``); None for a section the brief does not have."""

    outputs: list[Path]
    values: dict[str, str]
    program: str
    settings: list[str] | None = None
    owed: list[str] | None = None


def brief(session_dir, run: Run, iteration: int, parts: Parts) -> Path:
    """Write the brief ``run``'s turn reads, and return its path."""
    outputs, values, program, settings, owed = parts.outputs, parts.values, parts.program, parts.settings, parts.owed

    lines = [
        f"# Brief: {run.skill}, chapter {run.chapter}, iteration {iteration}",
        "",
        "Arbor runs this skill in a turn of its own. Do the skill's work for this campaign, then end your reply with",
        "the lines its instructions ask for. Write each file below; Arbor checks they exist when the turn ends.",
        "",
        "## Files to write",
        *([f"- `{path}`" for path in outputs] or ["- (the skill declares none)"]),
        "",
        "## Where things are",
        *[f"- **{key}:** `{value}`" for key, value in values.items() if value],
        "",
        *(["## Settings", *settings, ""] if settings else []),
        *(["## Owed", *owed, ""] if owed else []),
        "## The campaign (what the main agent reads)",
        "",
        program,
    ]
    path = Path(session_dir) / RUNS_DIR / f"{run.skill.replace(':', '__')}.brief.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding=_UTF8)
    return path


def delivered(campaign, chapter: str, session_dir, arbor_root) -> bool:
    """Whether the chapter's turn left what it is for: it has run skills, and each one's record says ``done`` (a
    skill found ``fresh`` keeps the record of the turn that ran it). A skill that left a file unwritten stopped the
    turn, so its record says ``incomplete`` and the chapter did not deliver."""

    runs = turn_runs(campaign, chapter, arbor_root)
    if not runs:
        return False
    for run in runs:
        try:
            record = json.loads(_record_path(session_dir, run.skill).read_text(encoding=_UTF8))
        except (OSError, ValueError):
            return False
        if not isinstance(record, dict) or record.get("status") != DONE:
            return False
    return True


def _enter_search_chapter(chapter: str) -> str | None:
    """Say which chapter a knowledge search is made from, for the turn about to run, and return what was said
    before. The search's log names the chapter of each call and budgets each chapter by itself: the turn's shell
    reads this (arbor/knowledge/search.py)."""
    from arbor.knowledge import search as _search

    before = os.environ.get(_search.ENV_CHAPTER)
    os.environ[_search.ENV_CHAPTER] = chapter
    return before


def _leave_search_chapter(before: str | None) -> None:
    """Put back the chapter a search was made from before the turn (``_enter_search_chapter``'s answer): the
    iteration's own, or none."""
    from arbor.knowledge import search as _search

    if before is None:
        os.environ.pop(_search.ENV_CHAPTER, None)
    else:
        os.environ[_search.ENV_CHAPTER] = before


def run_turns(
    scene: lifecycle.Scene, chapter: str, iteration: int, program: str, run_agent: Callable[[str, list[str], str], str]
) -> str:
    """Run the ``run`` skills of a turn in ``chapter`` (``turn_runs``), each through ``run_agent(prompt, skills,
    label)``, and return what the iteration reads as the agent's output. ``scene``: where the campaign runs, of
    which the campaign, the session's directory and the checkout are read."""
    campaign, session_dir, arbor_root = scene.campaign, scene.session_dir, scene.arbor_root
    values = places(campaign, session_dir, arbor_root)
    declared = lifecycle.declared(campaign) or lifecycle.Lifecycle()
    parts: list[str] = []
    summary: list[str] = []
    for run in turn_runs(campaign, chapter, arbor_root):
        outputs = [resolve(pattern, values) for pattern in run.produces]
        reuse = _reuse(campaign, run)
        if fresh(session_dir, run, outputs, reuse):
            lifecycle.record(session_dir, "run", run.skill, chapter=run.chapter, iteration=iteration, status=FRESH)
            summary.append(f"{run.skill} fresh")
            continue
        owes = owes_lookup(campaign, run, list(declared.uses(run.chapter)))
        path = brief(
            session_dir,
            run,
            iteration,
            Parts(outputs, values, program, settings(campaign, run), owed_lines(campaign, run) if owes else None),
        )
        began = time.time()
        uses = [conflicts.dispatch(session_dir, name) for name in declared.uses(run.chapter)]
        before = _enter_search_chapter(run.chapter)
        try:
            text = run_agent(f"/{conflicts.dispatch(session_dir, run.skill)} {path}", uses, f"run:{run.skill}")
        finally:
            _leave_search_chapter(before)
        missing = [str(p) for p in outputs if not p.exists()]
        status = INCOMPLETE if missing else DONE
        # A debt left unpaid is said, in the record, the journal and the turn's summary; it does not stop the
        # chapter: its turn is long, and running it again for one lookup would cost more than the lookup is worth.
        paid = lookups_paid(session_dir, run, iteration, outputs) if owes else None
        record = {
            "skill": run.skill,
            "chapter": run.chapter,
            "iteration": iteration,
            "status": status,
            "reuse": reuse,
            "outputs": [str(p) for p in outputs],
            "missing": missing,
            "seconds": round(time.time() - began, 1),
            **({"lookups": paid} if paid else {}),
        }
        _record_path(session_dir, run.skill).write_text(json.dumps(record, indent=2) + "\n", encoding=_UTF8)
        lifecycle.record(
            session_dir, "run", run.skill, chapter=run.chapter, iteration=iteration, status=status, missing=missing
        )
        parts.append(f"## {run.skill}\n\n{text.strip()}")
        summary.append(
            f"{run.skill} {status}"
            + (f" (missing {', '.join(missing)})" if missing else "")
            + (
                f" (its knowledge lookup: {paid['state']}, {paid['calls']} calls, {paid['cited']} cited)"
                if paid
                else ""
            )
        )
        if missing:
            break
    tail = f"INTENT: LEARN\nDONE: chapter {chapter}: {'; '.join(summary) or 'nothing to run'}"
    return "\n\n".join([*parts, tail])
