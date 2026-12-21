# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What an iteration used: the skills its agent invoked and its knowledge calls, on the row, and a reader that sets
them beside the verdicts.

A pack offers skills and knowledge sources, and whether they pay was a matter of reading transcripts. Each
iteration's row now says what its own turns used (``used``), so a session's rows can be split by it:

    used: {"skills": ["kernels", "dossier:read"], "knowledge": {"find": 5, "get": 2, "ask": 1}}

- **``skills``:** the skills the main agent used in the iteration's own turns (the proposing turn; a chapter's own
  turns for a chapter's row), by the name the pack loads them under, each once, in order of first use. Used is a
  call of the Skill tool that names it, or a read of one of its files, as an owed skill is paid (arbor/lifecycle/owed.py).
  Read from the turn's tool calls as the loop sees them, so it needs no hook and no owed condition. A call inside a
  sub-agent is not counted.
- **``knowledge``:** the iteration's calls of the knowledge search by verb, and how many were refused for the
  iteration's budget, counted from ``<session>/knowledge/queries.jsonl`` (arbor/knowledge/search.py), which carries
  the iteration. A verb with no call is absent.
- ``used`` is absent when nothing was used, and each of its two keys when empty. Annotation rows never carry it.

    python3 -m arbor usage --session D [--json]

prints each iteration's verdict and cause beside what it used, and the sums by verdict, with how many iterations
used nothing: the comparison a pack's owner wants before saying a skill pays. It reads the session and changes
nothing.

A kernel lane's iteration is a stage attempt, and its row's verdict is not the stage's result (a stage that failed
is a judged LEARN). The reader sets each attempt beside its iteration (``stages``), from the lane's stage records
(``stage_attempts``), and sums them by stage (``by_stage``).

A forge (arbor/forge.py) uses no tool of the agent's, so ``used`` counts nothing for it. What a forged iteration
spent is on its row's ``forge``, and the reader shows it beside the iteration (``forge``: the item, how the forge
ended, its seconds, what its own model use cost where the forge says, and the items a wave forged with it) and
sums the forges that ran (``forges``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

KEY = "used"
SKILLS, KNOWLEDGE = "skills", "knowledge"
#: The knowledge search's verbs (arbor/knowledge/search.py ``BUDGET``), and the count of calls refused for the budget.
VERBS: tuple[str, ...] = ("find", "get", "ask")
REFUSED = "refused"
SCHEMA = "arbor.usage/1"
#: What ``arbor usage --json`` prints.
FIELDS: dict[str, str] = {
    "schema": "arbor.usage/1",
    "session": "the session directory",
    "interface": "the host contract this Arbor speaks",
    "arbor": "the Arbor that printed it: {version, commit}",
    "iterations": "each iteration with a verdict, in order: {iteration, verdict, decision, cause, intent, skills, "
                  "knowledge, owed, stages}. `skills` and `knowledge`: the row's `used`, empty when it used nothing. "
                  "`owed`: {skill: state}, from the row's `skills_owed`. `stages`: a kernel lane's stage attempts "
                  "made in the iteration, [{item, stage, declared, harness}] (what the agent declared and what the "
                  "harness judged, which can differ). Every key is always present: `skills`, `knowledge`, `owed` "
                  "and `stages` are empty, not absent, when there is nothing. `stages` is joined by iteration from "
                  "the lane's stage records, `<session>/stages.json` for a stretch in flight and "
                  "`<session>/kernel_lane/*.json` between stretches, so it is empty outside a lane and for a "
                  "session that kept no such record. `forge`, the one key that is absent when there is none: on "
                  "an iteration whose next item was a forged stage's, {item, status}, with `seconds` (the row's own "
                  "forge's wall time; a wave's others ran beside it and add none) and `usd` (the model use of the "
                  "forges that ran in it, a wave's others included, where they say) for one that ran, `pinned` for "
                  "a turn that read an earlier forge's result with no command run, `read` (true) for one whose "
                  "command ran and only read a result it already had, `why` for one skipped or one that waited "
                  "for the next job (`waits`), and `wave`, "
                  "{item: status} for the items forged with it",
    "by_verdict": "for each verdict: {iterations, with_skills, with_knowledge, with_nothing, knowledge_calls}, the "
                  "iterations that used a skill, made a knowledge call, did neither, and the calls answered",
    "by_skill": "for each skill used: {iterations, owed, by_verdict}, the iterations it was used in, those of them "
                "where it was owed, and their verdicts",
    "by_stage": "for each stage a lane attempted: {attempts, results, declared, with_skills, with_knowledge}. "
                "`results` counts the attempts by what the harness judged (`not judged` for one it has not), "
                "`declared` by what the agent declared; the two can differ, and the harness's is the stage's "
                "result. `with_skills` and `with_knowledge`: the attempts made in an iteration that used a skill "
                "or made a knowledge call",
    "forges": "the forges that ran in the session's iterations: {ran, seconds, usd}. A forge uses no tool of the "
              "agent's, so `used` counts nothing for it; a turn that read a pinned result and a skipped forge ran "
              "none, and neither did a call whose command only read a result it already had (`read`): the three "
              "sums are of the forges that ran a campaign. `ran` counts forges, a wave's others included, and "
              "leaves out one `deferred`, which was not started: a wave of three is 3. `seconds` is wall time, "
              "the time during which the lane's cards were a forge's, so a wave is counted once, by its row's own "
              "forge, and it is not card-seconds. `usd` sums what every one of those forges said of its own model "
              "use, 0 when none said",
}


@dataclass
class Turns:
    """The skills an iteration's own turns used, filled by the loop as it reads each turn's tool calls.

    ``folders``: where each skill's files are, by the name the pack loads it under (``folders_of``). ``allowed``:
    the skills the iteration's turns were given, in the order given. A call that names another skill is one the
    Skill tool refuses, and a read of another skill's file is a read, not a use."""

    folders: dict[str, list[str]] = field(default_factory=dict)
    allowed: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)

    def given(self, names) -> None:
        self.allowed += [n for n in names or () if isinstance(n, str) and n not in self.allowed]

    def saw(self, tool, given) -> None:
        """One tool call of the main agent: counted as an owed skill's use is (``owed.pays``)."""
        from arbor.lifecycle import owed
        if tool not in (owed.SKILL_TOOL, owed.READ_TOOL):
            return
        call = [{"tool": tool, "input": given if isinstance(given, dict) else {}}]
        for name in self.allowed:
            if name not in self.skills and owed.pays({"skill": name, "folders": self.folders.get(name)}, call):
                self.skills.append(name)


def folders_of(arbor_root, plugins=None) -> dict[str, list[str]]:
    """Where each skill the repository has keeps its files: its folder in the repository, and for a family's skill
    the copy in the plugin built for the session (``<plugin>/skills/<leaf>``). ``{}`` when the skills cannot be
    read: reads then count for nothing, and Skill calls still do."""
    try:
        from arbor import skillcheck
        found = skillcheck.find(Path(arbor_root))
    except Exception:  # a row is not held back by a skill's metadata
        log.debug("the repository's skills could not be read", exc_info=True)
        return {}
    out: dict[str, list[str]] = {}
    for name, skill in found.items():
        where = [str(skill.path)]
        family, _, leaf = str(name).partition(":")
        if leaf:
            where += [str(Path(p) / "skills" / leaf) for p in plugins or () if Path(p).name == family]
        out[str(name)] = where
    return out


def knowledge(session_dir, iteration: int) -> dict[str, int]:
    """The iteration's knowledge calls by verb, and ``refused``: those turned away for the iteration's budget. Only
    what is not zero; ``{}`` for a session with no knowledge log or an iteration with no call."""
    counts: dict[str, int] = {}
    try:
        lines = (Path(session_dir) / "knowledge" / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return counts
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("iteration") != iteration:
            continue
        if rec.get("failed"):
            continue                      # a call that failed returned nothing: it is no use of the search
        key = REFUSED if rec.get("refused") else str(rec.get("verb") or "")
        if key == REFUSED or key in VERBS:
            counts[key] = counts.get(key, 0) + 1
    return {k: counts[k] for k in (*VERBS, REFUSED) if counts.get(k)}


def note(skills, session_dir, iteration: int) -> dict | None:
    """The row's ``used`` for an iteration: None when nothing was used."""
    out: dict = {}
    if skills:
        out[SKILLS] = list(skills)
    calls = knowledge(session_dir, iteration)
    if calls:
        out[KNOWLEDGE] = calls
    return out or None


# ── the reader ────────────────────────────────────────────────────────────────────────────────────────────────────

def _rows(session_dir) -> list[dict]:
    """One row for each iteration with a verdict, in order: its last that is not an annotation."""
    from arbor.directions import ANNOTATIONS
    try:
        lessons = json.loads((Path(session_dir) / "session.json").read_text()).get("lessons") or []
    except (OSError, ValueError):
        return []
    last: dict[int, dict] = {}
    for row in lessons:
        number = row.get("iteration") if isinstance(row, dict) else None
        if isinstance(number, int) and not isinstance(number, bool) and number > 0 \
                and str(row.get("decision") or "") not in ANNOTATIONS:
            last[number] = row
    return [last[n] for n in sorted(last)]


def stage_attempts(session_dir) -> dict[int, list[dict]]:
    """A kernel lane's stage attempts by iteration, each ``{item, stage, declared, harness}``: from a stretch in
    flight (``<session>/stages.json``) and from what the lane keeps for each rewrite between stretches
    (``<session>/kernel_lane/*.json``), an attempt in both counted once. ``{}`` for a session with no lane."""
    from arbor import stages, stretch
    root = Path(session_dir)
    found: dict[int, list[dict]] = {}

    def take(iid, item) -> None:
        if not isinstance(item, dict):
            return
        for attempt in item.get("attempts") or []:
            number = attempt.get("iteration") if isinstance(attempt, dict) else None
            if not isinstance(number, int) or isinstance(number, bool):
                continue
            one = {"item": str(iid), "stage": _word(item.get("stage")), "declared": _word(attempt.get("declared")),
                   "harness": _word(attempt.get("harness"))}
            if one not in found.setdefault(number, []):
                found[number].append(one)

    for path in [*sorted((root / stretch.FOUND_DIR).glob("*.json")), root / stages.FILE]:
        try:
            items = json.loads(path.read_text()).get("items")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(items, dict):
            for iid, item in items.items():
                take(iid, item)
        for item in items if isinstance(items, list) else ():
            take(item.get("id") if isinstance(item, dict) else None, item)
    return found


def _word(value) -> str | None:
    return str(value) if value not in (None, "") else None


def _entry(row: dict, attempts: list[dict]) -> dict:
    """One iteration of the report, from its row: its verdict, what it used and owed, its stage ``attempts``, and
    its forge when it has one."""
    used = row.get(KEY) if isinstance(row.get(KEY), dict) else {}
    said = used.get(KNOWLEDGE) if isinstance(used.get(KNOWLEDGE), dict) else {}
    one = {"iteration": row["iteration"], "verdict": str(row.get("verdict") or row.get("decision") or "?"),
           "decision": row.get("decision"), "cause": row.get("cause"), "intent": row.get("intent"),
           SKILLS: [s for s in used.get(SKILLS) or [] if isinstance(s, str)],
           KNOWLEDGE: {k: said[k] for k in (*VERBS, REFUSED) if isinstance(said.get(k), int) and said[k]},
           "owed": {str(e.get("skill")): (str(e["state"]) if e.get("state") else None)
                    for e in row.get("skills_owed") or [] if isinstance(e, dict)},
           "stages": attempts}
    forged = _forged(row)
    if forged:
        one["forge"] = forged
    return one


def _sum_forge(forges: dict, forged: dict) -> None:
    """Add an iteration's forges to the three sums, which are of the forges that ran a campaign alone: the row's
    own, unless no command ran (skipped, a pinned result read) or the command only read a result it had (`read`);
    and, in a wave, each of the others that was started. One that waited for the next job (`waits`) started no
    command either."""
    own = (forged["status"] not in ("skipped", "waits") and "pinned" not in forged
           and not forged.get("read"))
    ran = int(own) + sum(said in FORGE_RAN for said in (forged.get("wave") or {}).values())
    if ran:
        forges["ran"] += ran
        forges["seconds"] = round(forges["seconds"] + forged.get("seconds", 0.0), 1)
        forges["usd"] = round(forges["usd"] + forged.get("usd", 0.0), 2)


def _sum_stages(by_stage: dict, one: dict) -> None:
    """Add an iteration's stage attempts to the sums by stage."""
    for attempt in one["stages"]:
        total = by_stage.setdefault(attempt["stage"] or "?", {"attempts": 0, "results": {}, "declared": {},
                                                              "with_skills": 0, "with_knowledge": 0})
        result, declared = attempt["harness"] or "not judged", attempt["declared"] or "none"
        total["attempts"] += 1
        total["results"][result] = total["results"].get(result, 0) + 1
        total["declared"][declared] = total["declared"].get(declared, 0) + 1
        total["with_skills"] += bool(one[SKILLS])
        total["with_knowledge"] += bool(one[KNOWLEDGE])


def _sum_verdict(by_verdict: dict, one: dict) -> None:
    """Add an iteration to the sums of its verdict."""
    skills, calls = one[SKILLS], one[KNOWLEDGE]
    total = by_verdict.setdefault(one["verdict"], {"iterations": 0, "with_skills": 0, "with_knowledge": 0,
                                                   "with_nothing": 0, "knowledge_calls": 0})
    total["iterations"] += 1
    total["with_skills"] += bool(skills)
    total["with_knowledge"] += bool(calls)
    total["with_nothing"] += not skills and not calls
    total["knowledge_calls"] += sum(v for k, v in calls.items() if k != REFUSED)


def _sum_skills(by_skill: dict, one: dict) -> None:
    """Add an iteration to the sums of each skill it used."""
    for skill in one[SKILLS]:
        total = by_skill.setdefault(skill, {"iterations": 0, "owed": 0, "by_verdict": {}})
        total["iterations"] += 1
        total["owed"] += skill in one["owed"]
        total["by_verdict"][one["verdict"]] = total["by_verdict"].get(one["verdict"], 0) + 1


def report(session_dir) -> dict:
    """A session's iterations with what each used, and the sums by verdict (``arbor.usage/1``)."""
    iterations: list[dict] = []
    by_verdict: dict = {}
    by_skill: dict = {}
    by_stage: dict = {}
    forges = {"ran": 0, "seconds": 0.0, "usd": 0.0}
    attempts = stage_attempts(session_dir)
    for row in _rows(session_dir):
        one = _entry(row, attempts.get(row["iteration"], []))
        iterations.append(one)
        if "forge" in one:
            _sum_forge(forges, one["forge"])
        _sum_stages(by_stage, one)
        _sum_verdict(by_verdict, one)
        _sum_skills(by_skill, one)
    from arbor import interface, version
    return {"schema": SCHEMA, "session": str(session_dir), "interface": interface.ID, "arbor": version.provenance(),
            "iterations": iterations, "by_verdict": by_verdict, "by_skill": by_skill, "by_stage": by_stage,
            "forges": forges}


#: A forge's statuses that say it was started (arbor/forge.py): not ``skipped``, not ``waits`` (held for the next
#: job), and not a wave's ``deferred``.
FORGE_RAN = ("done", "failed", "timeout", "stuck")


def _forged(row: dict) -> dict | None:
    """A row's ``forge`` as the report shows it: {item, status}, with ``seconds`` and ``usd`` (the model use of
    the forges that ran in the iteration, a wave's others included, where they say) for one that ran, ``pinned`` for a turn that read an earlier forge's result, ``why`` for one
    skipped, and ``wave``, the items forged with it. None for a row without one."""
    note = row.get("forge")
    if not isinstance(note, dict) or not note.get("item"):
        return None
    out = {"item": str(note["item"]), "status": str(note.get("status") or "?")}
    if isinstance(note.get("seconds"), (int, float)) and not isinstance(note.get("seconds"), bool):
        out["seconds"] = float(note["seconds"])
    costs = [note.get("cost"), *((note.get("wave_cost") or {}).values() if isinstance(note.get("wave_cost"), dict)
                                 else [])]
    said = [c["usd"] for c in costs if isinstance(c, dict) and isinstance(c.get("usd"), (int, float))
            and not isinstance(c.get("usd"), bool)]
    if said:
        out["usd"] = round(float(sum(said)), 2)
    if isinstance(note.get("pinned"), int):
        out["pinned"] = note["pinned"]
    if note.get("read") is True:
        out["read"] = True
    if note.get("why"):
        out["why"] = str(note["why"])
    if isinstance(note.get("wave"), dict) and note["wave"]:
        out["wave"] = {str(k): str(v) for k, v in note["wave"].items()}
    return out


def _iteration_lines(rows: list[dict]) -> list[str]:
    """The report's table of iterations: a heading, a rule, and a line for each, with a stage column when any
    iteration has a stage attempt."""
    lane = any(r["stages"] for r in rows)
    lines = [f"{'it':>4}  {'verdict':<13} {'cause':<22} " + (f"{'stage':<11} " if lane else "") + "used",
             "-" * (90 if lane else 78)]
    for r in rows:
        calls = ", ".join(f"{k} {v}" for k, v in r[KNOWLEDGE].items())
        skills = ", ".join(f"{s}{' (owed)' if s in r['owed'] else ''}" for s in r[SKILLS])
        said = "; ".join(x for x in (f"skills: {skills}" if skills else "", f"knowledge: {calls}" if calls else "")
                         if x) or "nothing"
        stage = ", ".join(f"{a['stage'] or '?'} {a['harness'] or 'not judged'}"
                          + (f" (declared {a['declared']})" if a["declared"] not in (None, a["harness"]) else "")
                          for a in r["stages"])
        lines.append(f"{r['iteration']:>4}  {r['verdict']:<13} {str(r['cause'] or ''):<22} "
                     + (f"{stage:<11} " if lane else "") + said)
    return lines


def _verdict_lines(by_verdict: dict) -> list[str]:
    lines = ["", "By verdict:",
             f"  {'verdict':<13} {'iterations':>10} {'with skills':>12} {'with knowledge':>15} {'with nothing':>13} "
             f"{'knowledge calls':>16}"]
    for verdict, t in sorted(by_verdict.items()):
        lines.append(f"  {verdict:<13} {t['iterations']:>10} {t['with_skills']:>12} {t['with_knowledge']:>15} "
                     f"{t['with_nothing']:>13} {t['knowledge_calls']:>16}")
    return lines


def _skill_lines(by_skill: dict) -> list[str]:
    if not by_skill:
        return []
    lines = ["", "By skill (iterations it was used in; of those, where it was owed; by verdict):"]
    for skill, one in sorted(by_skill.items(), key=lambda kv: (-kv[1]["iterations"], kv[0])):
        split = ", ".join(f"{v} {n}" for v, n in sorted(one["by_verdict"].items()))
        lines.append(f"  {skill:<28} {one['iterations']:>4}  owed in {one['owed']:>3}  {split}")
    return lines


def _stage_lines(by_stage: dict) -> list[str]:
    if not by_stage:
        return []
    lines = ["", "By stage (a kernel lane's attempts, as the harness judged them):",
             f"  {'stage':<6} {'attempts':>8} {'with skills':>12} {'with knowledge':>15}  results"]
    for stage, one in sorted(by_stage.items()):
        split = ", ".join(f"{v} {n}" for v, n in sorted(one["results"].items()))
        lines.append(f"  {stage:<6} {one['attempts']:>8} {one['with_skills']:>12} {one['with_knowledge']:>15}  "
                     f"{split}")
    return lines


def _forge_lines(ran: dict) -> list[str]:
    if not ran.get("ran"):
        return []
    return ["", f"Forges (a kernel lane's S2 and S3 done by a command): {ran['ran']} ran, "
                f"{ran['seconds'] / 3600:.1f} h" + (f", {ran['usd']:.2f} USD of the forge's own model use"
                                                     if ran.get("usd") else "")]


def text(doc: dict) -> str:
    """The report for a person."""
    rows = doc.get("iterations") or []
    if not rows:
        return "No iteration with a verdict in this session yet."
    lines = [*_iteration_lines(rows), *_verdict_lines(doc["by_verdict"]), *_skill_lines(doc["by_skill"]),
             *_stage_lines(doc["by_stage"]), *_forge_lines(doc.get("forges") or {}),
             "", "A count is not a cause: a skill used in iterations that were kept may be used because they were "
                 "going well.", "Compare like with like (the same stage, the same campaign with and without it)."]
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m arbor usage",
                                description="What each iteration of a session used (skills, knowledge calls), "
                                            "beside its verdict, and the sums by verdict. Reads only.")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--session", help="the session directory")
    where.add_argument("--config", help="the campaign config whose session it is")
    p.add_argument("--json", action="store_true", help="the report as JSON (arbor.usage/1)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    session = args.session
    if session is None:
        from arbor.master import session_of
        try:
            session = session_of(args.config)
        except Exception as exc:  # a config that does not load names no session
            log.debug("the config's session could not be told", exc_info=True)
            print(f"[arbor] usage: {exc}", file=sys.stderr)
            return 2
    if not Path(session).is_dir():
        print(f"[arbor] usage: no session at {session}", file=sys.stderr)
        return 2
    doc = report(session)
    print(json.dumps(doc, indent=2) if args.json else text(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
