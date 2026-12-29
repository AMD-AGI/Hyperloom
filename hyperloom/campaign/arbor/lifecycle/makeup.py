# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a campaign is made of (``arbor.host`` 2.21): the ``makeup`` block of ``arbor check``, the table a start prints,
and, from 2.25, the ``launch`` block of a start's invocation record: who launched it, and the makeup it started with.

A campaign started on a pack that loads no skill runs: it writes no dossier, sets no map and profiles nothing, and
nothing said so until someone read its records. ``of`` says it before the start, from the campaign as loaded: the pack
and how it states its skills, where each skill takes part, the dossier, the map, the profiler, the knowledge skills
and the gates. ``lacks`` names what a serving campaign goes without, in words, and ``table`` is the same block for a
person. It reads; it writes nothing and starts nothing.
"""

from __future__ import annotations

import hashlib
import logging
import os
import traceback
from pathlib import Path

from arbor import checkpoints
from arbor.lifecycle import owed as _owed
from arbor.pack.schema import EMPTY, LOADED, NOT_PROVIDED

log = logging.getLogger(__name__)

#: A pack's manifest, in its directory.
_PACK_FILE = "pack.yaml"
#: The make-up block's own words for a dossier's state and a map's source: written by this run, or none.
_WRITTEN = "written"
_NONE = "none"
#: What a row of the printed make-up shows when there is nothing to show.
_SHOWN_NONE = "none"
#: The label of the dossier's row in the printed make-up.
_DOSSIER_ROW = "dossier"

#: What the block says (the contract's ``queries.check.makeup``).
FIELDS: dict[str, str] = {
    "pack": "the pack: its `name`, its `path`, the `sha256` of its pack.yaml, its workload's `kind`, and the pack it "
    "`extends` (null when it extends none; the `sha256` then covers the base's pack.yaml too)",
    "skills": "how the pack states its skills (`stated`: `loaded`, `empty` when it states an empty list, or "
    "`not_provided` when it says nothing), in which `form` (`lifecycle` or `skills`), the skills `loaded`, "
    "and where each takes part: `run` and `use` by chapter, `triggers` by event. `owed`: the `use` skills "
    "the agent must use at set turns, each with its `skill`, its `chapters` (every chapter when empty), "
    "`when` (its conditions as its metadata writes them) and `unpaid` (`refuse` or `note`); `owed_off`: "
    "whether the config turns them off for this run (`skills_owed: false`)",
    "dossier": "its `name` and `path`, whether one is there already (`exists`), the skills that write it "
    "(`written_by`) and read it (`read_by`), and `state`: `written` by this run, `read` from an earlier "
    "one, or `none`",
    "map": "whether map rounds run (`rounds`), and `source`: `written` by this run's map chapters, `seeded` when the "
    "session already holds one, or `none`",
    "profiler": "whether the profiler skill is `loaded`, and the `chapters` whose agent may use it",
    "knowledge": "the knowledge `skills` loaded, and the campaign's `sources` behind the search when it is loaded "
    "(each `id`, its `pin`, its `trust`, and `from`: Arbor's `registry`, or the launcher's `config`, its "
    "`knowledge.packages`)",
    "gates": "the `objective` (its metric, direction and bands), whether a new session waits for a `review` and what "
    "said so, whether the `accuracy` gate is on, and who owns the run's `keeps`: the `campaign` (a "
    'standalone run, or a host\'s with `component.keeps: "campaign"`) or the `host`, which gates and '
    "merges each KEEP itself; and `keep_checks`, which of the two checks on every KEEP this run makes "
    "(`short_prompts`, `accuracy`: both under a host unless the config's `keep_checks` turns one off, "
    "neither in a standalone run)",
    "lacks": "what a serving campaign goes without, one line each; empty when nothing is missing",
    "plugins": "from @since(plugins): the campaign's plugins (arbor/plugins.py), in the config's order; "
    "empty when it names none. Each: its `name` and `version`, the `module` the config names, the "
    "`points` it uses (each `point`, its `grade`, and `key`, null on a point without keys), how many "
    "`files` it is, and their `sha256` (one hash over the module's source, or every `.py` of its "
    "package; null when it has no file)",
}
#: How a pack states its skills (``skills.stated``): the pack schema's three words (arbor/pack/schema.py
#: ``skills_stated``).
STATED: dict[str, str] = {
    LOADED: "the pack loads skills",
    EMPTY: "the pack states an empty list: it goes without skills by its own statement",
    NOT_PROVIDED: "the pack says nothing about its skills",
}
#: The skills that carry reference knowledge. A skill will declare it (its metadata's kind); until then, by name.
KNOWLEDGE_SKILLS: tuple[str, ...] = ("knowledge:search", "kernels", "hardware", "serving-playbook")
SEARCH = "knowledge:search"
PROFILER = "profiler"
FLAT_DOSSIER = "dossier-v1"
DOSSIER_FAMILY = "dossier:"
DOSSIER_READ = "dossier:read"


def _skills(campaign, arbor_root) -> dict:
    """How the pack states its skills, and where each takes part."""
    from arbor import lifecycle
    from arbor.pack.loader import agent_skills

    pack = campaign.pack
    out = {
        "stated": NOT_PROVIDED,
        "form": None,
        "loaded": [],
        "run": {},
        "use": {},
        "triggers": {},
        "owed": [],
        "owed_off": _owed.off(getattr(campaign, "config", None)),
    }
    said = _pack_says(pack)
    if getattr(pack, "lifecycle", None) is not None:
        names = lifecycle.loaded(campaign) or []
        # The pack's own word, but for a list a host's mode empties: the campaign then goes without.
        out.update(form="lifecycle", loaded=list(names), stated=EMPTY if not names else said or LOADED)
        try:
            plan = lifecycle.declared(campaign, arbor_root)
        except Exception:  # a pack whose skills do not resolve is the start's to refuse, not this table's
            log.debug("the pack's declared skills were not read for the make-up", exc_info=True)
            plan = None
        if plan is not None:
            out.update(
                run={c: list(n) for c, n in plan.run.items() if n},
                use={c: list(n) for c, n in plan.use.items() if n},
                triggers={e: list(n) for e, n in plan.triggers.items() if n},
            )
        out["owed"] = _owes(names, arbor_root)
        return out
    names = agent_skills(pack)
    if names is None:
        return out
    # The older form: the same list for every chapter's agent.
    out.update(form="skills", loaded=list(names), stated=EMPTY if not names else said or LOADED)
    if names:
        out["use"] = {"*": list(names)}
        out["owed"] = _owes(names, arbor_root)
    return out


def _owes(names, arbor_root) -> list[dict]:
    """What the loaded skills owe (arbor/lifecycle/owed.py ``listing``); ``[]`` when the skills cannot be read."""
    from arbor import skillcheck

    try:
        return _owed.listing(names, skillcheck.find(Path(arbor_root)))
    except Exception:  # the start refuses skills that do not resolve, not this table
        log.debug("what the loaded skills owe was not read for the make-up", exc_info=True)
        return []


def owed_row(skills: dict) -> str | None:
    """The table's row for the skills the agent must use, None when the campaign has none."""
    listed = skills.get("owed") or []
    if not listed:
        return None
    said = "; ".join(_owed.line(entry) for entry in listed)
    return f"off for this run ({_owed.SWITCH}: false): {said}" if skills.get("owed_off") else said


def _pack_says(pack) -> str | None:
    """How the pack's own file states its skills, in the schema's words; None when the file cannot be read."""
    import yaml

    from arbor.pack import schema

    try:
        # The pack as resolved: one that extends another states its skills in its own file or in its base's.
        doc = getattr(pack, "manifest", None) or yaml.safe_load((Path(pack.pack_dir) / _PACK_FILE).read_text())
        return schema.skills_stated(doc) if isinstance(doc, dict) else None
    except (OSError, yaml.YAMLError):
        return None


def _everywhere(skills: dict, kind: str) -> list[str]:
    """Every skill named under ``kind`` (``run`` or ``use``), once each."""
    found: list[str] = []
    for names in skills[kind].values():
        found += [n for n in names if n not in found]
    return found


def _dossier(campaign, arbor_root, session, skills: dict) -> dict:
    from arbor import chapters

    path = Path(chapters.places(campaign, session, arbor_root)["dossier"])
    try:
        exists = path.is_dir() and any(path.iterdir())
    except OSError:
        exists = False
    runs, uses = _everywhere(skills, "run"), _everywhere(skills, "use")
    written_by = [n for n in runs if n.startswith(DOSSIER_FAMILY)] + [n for n in uses if n == FLAT_DOSSIER]
    read_by = [n for n in uses if n in (DOSSIER_READ, FLAT_DOSSIER)]
    state = _WRITTEN if written_by else "read" if exists and read_by else _NONE
    return {
        "name": path.name,
        "path": str(path),
        "exists": bool(exists),
        "written_by": written_by,
        "read_by": read_by,
        "state": state,
    }


def _map(campaign, session) -> dict:
    from arbor import directions

    rounds = directions.enabled(campaign)
    seeded = bool(session) and (Path(session) / "directions.json").is_file()
    # A session that already holds a map works that one (a seeded lane, a resumed campaign), whatever the pack loads.
    return {"rounds": bool(rounds), "source": "seeded" if seeded else _WRITTEN if rounds else _NONE}


def _knowledge(skills: dict, config: dict | None = None) -> dict:
    loaded = [n for n in skills["loaded"] if n in KNOWLEDGE_SKILLS]
    sources: list[dict] = []
    if SEARCH in loaded:
        try:
            from arbor.knowledge import registry

            found, _errors = registry.resolve(config)
            sources = [
                {"id": s.id, "pin": (s.commit or s.sha256 or "")[:12] or None, "trust": s.trust, "from": s.origin}
                for s in registry.select(found, config)
            ]
        except Exception:  # noqa: BLE001 - a registry that does not load is the search's to report
            # A source's entry can hold a url with a token, and an error can quote the entry: the traceback is
            # recorded only through the engine's own redaction (which a linter does not read as recorded).
            log.debug(
                "the knowledge sources were not read for the make-up: %s", checkpoints.redact(traceback.format_exc())
            )
            sources = []
    return {"skills": loaded, "sources": sources}


def _gates(campaign, review_gate) -> dict:
    from arbor.cli import review

    pack = campaign.pack
    objective = getattr(pack, "objective", None) or {}
    measurement = objective.get("measurement") or {}
    on, said = review.decision(campaign.config, review_gate)
    from arbor import component

    return {
        "keeps": component.keeps_by(campaign.config),
        "keep_checks": component.keep_checks(campaign.config),
        "objective": {
            "metric": objective.get("metric"),
            "direction": objective.get("direction"),
            "threshold_rel": measurement.get("threshold_rel"),
            "noise_band_pct": measurement.get("noise_band_pct"),
        },
        "review": {"on": bool(on), "said_by": said},
        "accuracy": bool((getattr(pack, "policy", None) or {}).get("accuracy_gate", False)),
    }


def _lacks(kind: str | None, skills: dict, dossier: dict, map_: dict, profiler: dict) -> list[str]:
    """What a serving campaign goes without. Other workloads (a document, a kernel lane) have their own make-up."""
    if kind != "serving":
        return []
    lacks: list[str] = []
    if skills["stated"] == NOT_PROVIDED:
        lacks.append(
            "skills: the pack says nothing about its skills (no `lifecycle:`, no `skills:`), so its agent "
            "gets none. Load them (`lifecycle: {load: [...]}`, as packs/serving does), or state the absence "
            "(`lifecycle: {load: []}`)"
        )
    elif skills["stated"] == EMPTY:
        lacks.append("skills: none, by the pack's own statement")
    if dossier["state"] == _NONE:
        lacks.append(
            "dossier: no skill writes one and none is read, so the agent starts with no account of the "
            "model, the workload or where the time goes"
        )
    if map_["source"] == _NONE:
        lacks.append("map: no map rounds, so the campaign has no ranked directions")
    if not profiler["loaded"]:
        lacks.append("profiler: not loaded, so a profile is taken however the agent chooses, or not at all")
    return lacks


def of(campaign, arbor_root, review_gate: bool | None = None) -> dict:
    """What ``campaign`` is made of (``FIELDS``). ``review_gate`` is the start's flag, as ``arbor check`` takes it."""
    pack = campaign.pack
    session = getattr(campaign, "session_root", None)
    manifest = Path(pack.pack_dir) / _PACK_FILE
    try:
        content = manifest.read_bytes()
        if getattr(pack, "base_dir", None):  # a pack that extends another: its base's pack.yaml is its content too
            content += b"\n" + (Path(pack.base_dir) / _PACK_FILE).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
    except OSError:
        digest = None
    kind = (getattr(pack, "workload", None) or {}).get("kind")
    skills = _skills(campaign, arbor_root)
    dossier = _dossier(campaign, arbor_root, session, skills)
    map_ = _map(campaign, session)
    uses = skills["use"]
    profiler = {
        "loaded": PROFILER in skills["loaded"],
        "chapters": [c for c, names in uses.items() if PROFILER in names],
    }
    return {
        "pack": {
            "name": pack.name,
            "path": str(pack.pack_dir),
            "sha256": digest,
            "kind": kind,
            "extends": getattr(pack, "base", "") or None,
        },
        "skills": skills,
        "dossier": dossier,
        "map": map_,
        "profiler": profiler,
        "knowledge": _knowledge(skills, campaign.config),
        "gates": _gates(campaign, review_gate),
        "lacks": _lacks(kind, skills, dossier, map_, profiler),
        "plugins": _plugins(campaign.config),
    }


def _plugins(config: dict | None) -> list[dict]:
    """The campaign's plugins that load (arbor/plugins.py); one that does not refuses the start, and is said there."""
    from arbor import plugins

    return plugins.of(config).records()


#: How many points of one grade the table's row names before it counts the rest: a plugin may listen at every
#: event, and the row is one line.
ROW_POINTS = 4


def _plugin_says(record: dict) -> str:
    """The table's row for one plugin: what it does at which points, a grade at a time, each point once."""
    by_grade: dict[str, list[str]] = {}
    for use in record["points"]:
        at = use["point"] + (f" ({use['key']})" if use.get("key") else "")
        if at not in by_grade.setdefault(use["grade"], []):
            by_grade[use["grade"]].append(at)
    parts = []
    for grade, seams_ in by_grade.items():
        more = len(seams_) - ROW_POINTS
        parts.append(f"{grade}s at {', '.join(seams_[:ROW_POINTS])}" + (f" and {more} more" if more > 0 else ""))
    uses = "; ".join(parts) or "uses no point"
    return f"{record['name']} {record['version']} ({record['module']}, {(record['sha256'] or 'no file')[:12]}): {uses}"


#: Who launched a start (the invocation record's ``launch.launcher``), read from the environment: best effort.
LAUNCHER: dict[str, str] = {
    "kind": "`host` (component mode), `agent` (a coding agent's shell), `job` (a scheduler's job), `terminal` (a "
    "person's shell), or `unknown`; the first that applies, in that order",
    "agent": "the coding agent whose shell it is (`claude-code`, `cursor`), or null",
    "job": "the scheduler's job id, or null",
    "tty": "whether the start's input is a terminal",
}


def launcher(config: dict | None, environ=None) -> dict:
    """Who launched this start (``LAUNCHER``), as far as the environment says."""
    from arbor import component
    from arbor.cli import caller

    env = os.environ if environ is None else environ
    agent, job, tty = caller.agent(env), caller.job(env), caller.tty()
    kind = (
        "host"
        if component.is_component(config or {})
        else "agent"
        if agent
        else "job"
        if job
        else "terminal"
        if tty
        else "unknown"
    )
    return {"kind": kind, "agent": agent, "job": job, "tty": tty}


def launch(campaign, arbor_root, review_gate: bool | None = None, block: dict | None = None) -> dict:
    """A start's ``launch`` block: who launched it and the makeup it started with (``block``, or read now)."""
    return {
        "launcher": launcher(getattr(campaign, "config", None)),
        "makeup": block if block is not None else of(campaign, arbor_root, review_gate),
    }


def warnings(block: dict) -> list[str]:
    """What a start says about the block and goes on: a serving pack that says nothing about its skills."""
    if block["pack"]["kind"] == "serving" and block["skills"]["stated"] == NOT_PROVIDED:
        return [
            "this campaign has no dossier, no map and no profiler: its pack says nothing about its skills. Load "
            "them (`lifecycle: {load: [...]}`, as packs/serving does), or state the absence "
            "(`lifecycle: {load: []}`)"
        ]
    return []


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def table(block: dict, arbor: dict | None = None) -> str:
    """The block as lines for a person: one row per thing a campaign is made of, then what it lacks."""
    pack, skills, dossier = block["pack"], block["skills"], block["dossier"]
    gates, knowledge = block["gates"], block["knowledge"]
    objective = gates["objective"]
    rows: list[tuple[str, str]] = []
    if arbor:
        rows.append(("Arbor", f"{arbor.get('version')} ({(arbor.get('commit') or 'no commit')[:12]})"))
    rows.append(("pack", f"{pack['name']} ({pack['kind']}), pack.yaml {(pack['sha256'] or 'unread')[:12]}"))
    stated = skills["stated"]
    rows.append(("skills", f"{len(skills['loaded'])} loaded" if stated == LOADED else STATED[stated]))
    owed_said = owed_row(skills)
    if owed_said:
        rows.append(("owed skills", owed_said))
    if dossier["state"] == _WRITTEN:
        rows.append((_DOSSIER_ROW, f"written by this run ({', '.join(dossier['written_by'])}) at {dossier['path']}"))
    elif dossier["state"] == "read":
        rows.append((_DOSSIER_ROW, f"read from {dossier['path']}"))
    else:
        rows.append((_DOSSIER_ROW, _SHOWN_NONE))
    rows.append(
        (
            "map",
            {"written": "written by this run", "seeded": "the session's own", "none": _SHOWN_NONE}[
                block["map"]["source"]
            ],
        )
    )
    rows.append(("profiler", "loaded" if block["profiler"]["loaded"] else "not loaded"))
    rows.append(("knowledge", ", ".join(knowledge["skills"]) or _SHOWN_NONE))
    bands = (
        ", ".join(
            f"{key} {objective[key]}" for key in ("threshold_rel", "noise_band_pct") if objective[key] is not None
        )
        or "built-in bands"
    )
    rows.append(("objective", f"{objective['metric']} ({objective['direction']}), {bands}"))
    rows.append(("review gate", f"{_yes(gates['review']['on'])} ({gates['review']['said_by']})"))
    rows.append(("accuracy gate", _yes(gates["accuracy"])))
    for record in block.get("plugins") or []:  # a row each, and none for a campaign without any
        rows.append(("plugin", _plugin_says(record)))
    width = max(len(name) for name, _ in rows)
    lines = [f"  {name.ljust(width)}  {says}" for name, says in rows]
    for lack in block["lacks"]:
        lines.append(f"  LACKS {lack}")
    return "\n".join(["This campaign is made of:", *lines])
