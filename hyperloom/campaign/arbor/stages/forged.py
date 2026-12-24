# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stages: the forge's side of a lane: what it builds, what it reads back, and when it stands in.

A part of ``arbor.stages``, which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path
from arbor import directions

from arbor.stages.layout import (
    CASE_SPEEDUP,
    CASE_SPEEDUP_TOTAL,
    FORGED_STAGES,
    FORGE_CASES,
    FORGE_KEY,
    FORGE_TRIES,
    IN_SITU,
    IN_SITU_TOLERANCE_PCT,
    KINDS,
    Kind,
    _CONFIG_ATTR,
    _DONE,
    _FORGE_AUTO,
    _KERNEL_PLAN,
    _LESSONS_ATTR,
    _Lane,
    _MIN,
    _PASS,
    _PERCENT,
    _REFERENCE,
    _SESSION_ROOT_ATTR,
    _TOLERANCE_PCT,
)
from arbor.stages.plan import _num, load, next_item, plan_items
from arbor.stages.judging import judge

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.stages")


def builds(st: dict | None, stage: str) -> bool:
    """Whether a first declaration on a stage of this kind owes a lookup (arbor/knowledge/owed.py): the stage builds
    a design (its kind's ``lookup``). In a lane whose S2 and S3 are a forge's, the reference stage is where the
    design is decided: what the search says goes into the task the forge reads, and a forged stage builds nothing
    of the agent's."""
    kind = KINDS.get(stage)
    if (st or {}).get(FORGE_KEY) == _FORGE_AUTO:
        return stage == "S1" or bool(kind and kind.lookup and stage not in FORGED_STAGES)
    return bool(kind and kind.lookup)


def forge_lane(campaign, state, doc) -> bool:
    """Whether ``doc`` is a kernel plan's lane whose S2 and S3 are the forge's (the policy's ``kernel_forge``)."""
    try:
        from arbor import forge
    except ImportError:
        return False
    return bool(
        directions.is_lane(doc)
        and ((doc or {}).get("lane") or {}).get("kind") == _KERNEL_PLAN
        and forge.wanted(campaign, state)
    )


def forge_item(campaign, state, doc) -> tuple[dict | None, str | None]:
    """The lane's next item when it is a forged stage's, and why the agent does it all the same.

    ``(item, None)``: the forge does it before the turn. ``(item, why)``: the agent does it, as without a forge:
    a forge was skipped for it before (the row's ``forge`` says why), ``FORGE_TRIES`` forges of it left nothing
    to judge, or the session is a fork that carried the rewrite's forge directory from its parent
    (``forge_carried``). ``(None, None)``: the next item is no forged stage's, or the lane has no forge."""
    if not forge_lane(campaign, state, doc):
        return None, None
    item = next_item(doc)
    if not item or item.get("stage") not in FORGED_STAGES:
        return None, None
    return item, forge_gave_up(state, item["id"]) or forge_carried(getattr(campaign, _SESSION_ROOT_ATTR, None), doc)


def forge_does(state, root, item_id: str, entries) -> bool:
    """Whether the forge still does a forged stage's item: it has not given the item up (``forge_gave_up``), and
    the session is no fork that carried the rewrite's forge directory from its parent (``forge_carried``).
    ``entries``: the rewrite's items, a lane's own or the ones a stretch left; ``root``: the session. Every rule of
    the lane that tells a forge's turn from the agent's asks here: a stage taken for a forge when the agent does
    it is given a forge's estimate, and waits for a job long enough for one."""
    return forge_gave_up(state, item_id) is None and forge_carried(root, {"directions": entries}) is None


def forge_carried(root, doc) -> str | None:
    """Why no forge starts for the lane's rewrite in this session, or None: the session is a fork, and the
    rewrite's forge directory is the parent's as it was when the fork was made (arbor/forge.py ``carried``). The
    agent does the rewrite's forged stages until that directory is removed. None where it cannot be told."""
    if not root:
        return None
    try:
        from arbor import forge

        tell = getattr(forge, "carried", None)
        return tell(root, forge_task((doc or {}).get("directions"), root)) if tell else None
    except Exception:  # what cannot be read holds no forge back
        _logger.debug("whether the forge's directory is the parent's was not read", exc_info=True)
        return None


def _forge_runs_here(campaign, state, doc) -> bool:
    """Whether a forge will do this lane's S2 and S3: the lane has one, and it can run where the campaign's work
    runs (arbor/forge.py ``usable``). Where it cannot, the agent does those stages and the reference stage owes the
    forge nothing."""
    if campaign is None or not forge_lane(campaign, state, doc):
        return False
    try:
        from arbor import forge

        usable = getattr(forge, "usable", None)
        return not (usable and usable(getattr(campaign, _CONFIG_ATTR, None) or {}))
    except Exception:  # what cannot be asked holds no stage back
        _logger.debug("whether a forge can run here was not asked", exc_info=True)
        return False


def forge_reference_text(campaign, state, doc, checks=()) -> str:
    """What the reference stage's turn is told in a lane whose S2 and S3 are a forge's: the turn cannot see the
    policy, and a reference stage that leaves no task leaves the forge nothing to start from. ``checks``: the flags
    the plan's forged gates read from the driver (``forge_driver_flags``). "" without a forge."""
    if not _forge_runs_here(campaign, state, doc):
        return ""
    named = ", ".join(f"`check: {f} True|False`" for f in checks)
    return (
        "**A forge does this rewrite's S2 and S3** (the policy's `kernel_forge: auto`): you do not write the "
        "kernel at S2. This stage leaves the forge's task, cited among its STAGE line's artifacts, in this "
        "iteration's directory: the kernel it starts from as one file (`<op>_kernel.py`), `driver.py`, "
        "`graph_harness.py` and `program.md`. The kernels skill's `forge.md` says what each holds: read it "
        "before you write them. A pass whose artifacts no forge can start from is refused."
        + (
            f" The plan's gates require flags the driver reports: run with no arguments, it prints {named}, "
            "and each also decides its `allclose` line."
            if checks
            else ""
        )
        + _in_situ_text(doc, campaign)
    )


def _in_situ_text(doc: dict, campaign) -> str:
    """What the reference stage's turn is told of the in-situ reading, with the key its own gate gives."""
    try:
        root = getattr(campaign, _SESSION_ROOT_ATTR, None)
        item = next_item(doc)
        key = in_situ_key((plan_items(root, doc) if root else {}).get((item or {}).get("id")) or {})
    except Exception:  # the page says it too
        _logger.debug("the in-situ key was not read for the reference stage's text", exc_info=True)
        key = None
    if not key:
        return ""
    return (
        f" The forge optimises against this stage's reference, so hold it to the server: take a kernel trace of "
        f"a short served run in this session, and declare the same quantity from it as `{key}` in `measured`, "
        f"with the trace cited. The harness holds the measure you declare to that number with the gate's "
        f"tolerance, and not to the plan's own reference, which is a figure from before: a pass without the "
        f"in-situ reading is refused, and one that differs from it by more fails this stage. Give the "
        f"driver at least {FORGE_CASES} cases, the served spread of rows and contexts, and cite its bench "
        f"output."
    )


def _no_forge_task(lane: _Lane, spec: dict, entry: dict) -> str | None:
    """For a reference stage declared passed in a lane whose S2 and S3 are a forge's: why no forge can start from
    what it cites (arbor/forge.py ``startable``). None when one can, and for any other declaration."""
    root, doc, campaign, state = lane.root, lane.doc, lane.campaign, lane.state
    if spec.get("stage") != "S1" or entry.get("result") != _PASS or not _forge_runs_here(campaign, state, doc):
        return None
    try:
        from arbor import forge

        startable = getattr(forge, "startable", None)
        if startable is None:
            return None
        cited = {**(entry.get("evidence") or {}), "iterations": [entry["iteration"]]}
        task = forge_task([{"id": entry["item"], "stage": "S1", "status": _DONE, "evidence": cited}], root)
        config = getattr(campaign, _CONFIG_ATTR, None) or {}
        why = startable(config, root, task)
        cases = None if why else getattr(forge, "task_cases", lambda *_a: None)(config, root, task)
    except Exception:  # a check that cannot run refuses nothing
        _logger.debug("whether a forge can start from what the stage cites was not checked", exc_info=True)
        return None
    if why:
        return f"a forge does this rewrite's S2 and S3, and it cannot start from what this stage cites: {why}"
    if isinstance(cases, int) and cases < FORGE_CASES:
        return (
            f"a forge does this rewrite's S2 and S3, and its task times {cases} case: a forge optimises exactly "
            f"the cases its driver has, so one case buys a kernel for one shape that may be slower at the "
            f"others the server runs. The driver takes at least {FORGE_CASES}: the served spread of rows and "
            f"contexts"
        )
    key = in_situ_key(spec)
    if key and not _num((entry.get("measured") or {}).get(key)):
        return (
            f"a forge does this rewrite's S2 and S3 and optimises against this stage's reference: declare "
            f"`{key}` in `measured`, the same quantity read in the server in this session (a kernel trace of a "
            f"short served run, cited among the artifacts). The plan's reference is a figure from before; the "
            f"driver must time what the server runs now"
        )
    return None


def in_situ_key(spec: dict) -> str | None:
    """The key a reference stage declares its in-situ reading under: the gate's measure with ``_in_situ``. None for
    a gate that names no measure."""
    measure = (spec.get("gate") or {}).get("measure")
    return f"{measure}{IN_SITU}" if measure else None


def _held_in_situ(lane: _Lane, spec: dict, entry: dict) -> tuple[dict, dict]:
    """For a reference stage declared passed with its in-situ reading, in a lane whose S2 and S3 are a forge's: the
    spec it is judged by, and what the attempt notes. The gate's ``reference`` and ``tolerance_pct`` are left out
    of the judging: ``_reference_off`` holds the measure to the in-situ reading with that tolerance instead. A plan
    figure the measure is further from than the tolerance is noted (``plan_reference``: the figure and how far),
    for the plan's own sizing: it fails nothing. ``(spec, {})`` for any other declaration."""
    doc, campaign, state = lane.doc, lane.campaign, lane.state
    gate = spec.get("gate") or {}
    key = in_situ_key(spec)
    if (
        spec.get("stage") != "S1"
        or entry.get("result") != _PASS
        or not key
        or not _num((entry.get("measured") or {}).get(key))
        or not _forge_runs_here(campaign, state, doc)
    ):
        return spec, {}
    judged = {**spec, "gate": {k: v for k, v in gate.items() if k not in (_REFERENCE, _TOLERANCE_PCT)}}
    value, ref = (entry.get("measured") or {}).get(gate.get("measure")), gate.get("reference")
    tolerance = gate.get("tolerance_pct") if _num(gate.get("tolerance_pct")) else IN_SITU_TOLERANCE_PCT
    if _num(value) and _num(ref) and ref and abs(value - ref) / abs(ref) * _PERCENT > tolerance:
        off = round(abs(value - ref) / abs(ref) * _PERCENT, 1)
        print(
            f"[arbor] lane: {entry['item']}: the plan's reference ({ref}) is {off} % from what the driver reads "
            f"({value}); the stage is held to the in-situ reading, and the plan's figure is noted as stale",
            file=sys.stderr,
        )
        return judged, {"plan_reference": {"reference": ref, "off_pct": off}}
    return judged, {}


def case_speedups(measured: dict) -> tuple[dict, str]:
    """A forge's report's speedup for each case, and what it is against: ``reference`` (the reference stage's
    kernel: the totals when the report has them) or ``report`` (the report's own cases: a report with no
    totals whose campaign may have started from an earlier attempt's kernel is read as it is)."""
    total = {
        k[len(CASE_SPEEDUP_TOTAL) :]: v
        for k, v in (measured or {}).items()
        if k.startswith(CASE_SPEEDUP_TOTAL) and _num(v)
    }
    if total:
        return total, "reference"
    return {
        k[len(CASE_SPEEDUP) :]: v for k, v in (measured or {}).items() if k.startswith(CASE_SPEEDUP) and _num(v)
    }, "report"


def _faster_in_every_case(spec: dict, kind: Kind, entry: dict, row: dict | None, served: bool) -> dict:
    """For a forged design stage (S3) declared passed whose report misses the plan's bar (the gate's measure
    under its ``min``) and nothing else: what the attempt notes when the stage passes all the same (``plan_bar``:
    the measure, the bar, the value, the cases and the slowest case's speedup), or {} when it does not. It passes
    when the report says the kernel is ``correct``, ``improved``, and faster in every case it timed (at least
    one). The bar is the plan's estimate of the saving that pays served; whether it pays is S5's A/B to say."""
    gate, measured = spec.get("gate") or {}, entry.get("measured") or {}
    m = gate.get("measure")
    if spec.get("stage") != "S3" or not m or "min" not in gate or not _num(measured.get(m)):
        return {}
    if measured[m] >= gate["min"]:
        return {}  # the bar is not what failed
    relaxed = {**spec, "gate": {k: v for k, v in gate.items() if k != _MIN}}
    if judge(relaxed, kind, measured, row, served)[0] != _PASS:
        return {}  # something else failed too
    cases, against = case_speedups(measured)
    if (
        measured.get("correct") is not True
        or measured.get("improved") is not True
        or not cases
        or min(cases.values()) <= 1.0
    ):
        return {}
    slowest = round(min(cases.values()), 4)
    print(
        f"[arbor] lane: {entry['item']}: {m} {measured[m]} is under the plan's bar ({gate['min']}); the forged "
        f"kernel is correct and faster in each of its {len(cases)} cases (the least {slowest}x): the stage "
        f"passes, and the A/B decides",
        file=sys.stderr,
    )
    return {
        "plan_bar": {
            "measure": m,
            "min": gate["min"],
            "value": measured[m],
            "cases": len(cases),
            "slowest": slowest,
            "against": against,
        }
    }


def _reference_off(lane: _Lane, spec: dict, entry: dict) -> str | None:
    """For a reference stage declared passed in a lane whose S2 and S3 are a forge's: why its driver does not time
    what the server runs. The measure it declares is held to the in-situ reading it declares beside it
    (``in_situ_key``), with the gate's own tolerance. None when they agree, and for any other declaration.

    A driver can reproduce the plan's figure and still be wrong: the figure is from an earlier profile, and a
    standalone harness that agrees with it may time the region at twice what the server spends there. A forge then
    beats a reference nobody serves, and the kernel loses in the tree, two hours and a wiring later."""
    doc, campaign, state = lane.doc, lane.campaign, lane.state
    if spec.get("stage") != "S1" or entry.get("result") != _PASS or not _forge_runs_here(campaign, state, doc):
        return None
    gate, measured = spec.get("gate") or {}, entry.get("measured") or {}
    key = in_situ_key(spec)
    value, there = measured.get(gate.get("measure")), measured.get(key) if key else None
    if not _num(there):
        return None
    if not _num(value):  # the in-situ reading stands for the plan's figure: the measure must be there
        return f"measured has no number for {gate.get('measure')}"
    tolerance = gate.get("tolerance_pct") if _num(gate.get("tolerance_pct")) else IN_SITU_TOLERANCE_PCT
    off = abs(value - there) / abs(there) * _PERCENT if there else (0.0 if value == there else float("inf"))
    if off <= tolerance:
        return None
    return (
        f"{gate['measure']} {value} is {off:.1f} % from its in-situ reading {there} (`{key}`, tolerance "
        f"{tolerance} %): the driver does not time what the server runs, and a forge would optimise against it"
    )


def forge_tried(state, item_id: str) -> list[tuple[str | None, str | None, bool]]:
    """How each forge of an item ended, from the rows, oldest first: ``(status, why, own)``. ``own``: in a turn of
    the item's own (the row's ``forge``), else in a wave that forged it ahead (the row's ``forge.wave``). [] for
    an item no forge has been run for."""
    tried = []
    for row in getattr(state, _LESSONS_ATTR, None) or []:
        note = row.get("forge") if isinstance(row, dict) else None
        if not isinstance(note, dict):
            continue
        if note.get("item") == item_id:
            tried.append((note.get("status"), note.get("why"), True))
        elif isinstance(note.get("wave"), dict) and item_id in note["wave"]:
            tried.append((note["wave"][item_id], None, False))
    return tried


def forge_gave_up(state, item_id: str) -> str | None:
    """Why the agent does a forged stage's item itself, from the rows; None while the forge still does it. A forge
    was skipped for it (the row's ``forge`` says why), or ``FORGE_TRIES`` forges of it left nothing to judge, in a
    turn of its own or in a wave that forged it ahead (the row's ``forge.wave``)."""
    tried = forge_tried(state, item_id)
    statuses = [status for status, _why, _own in tried]
    skipped = next(
        (str(why or "a forge was skipped for it before") for status, why, own in tried if own and status == "skipped"),
        None,
    )
    if skipped:
        return skipped
    fruitless = sum(s in ("failed", "timeout") for s in statuses)
    return f"{fruitless} forges of it left nothing to judge" if fruitless >= FORGE_TRIES else None


def forge_task(entries, session_dir) -> dict | None:
    """What a forge starts from: the artifacts a rewrite's passed S1 item left (the kernel it replaces, the driver
    that reproduces the region). ``entries``: the rewrite's items, a lane's own or the ones a stretch left. None
    when no S1 is done, or it left no artifact."""
    for d in entries or []:
        ev = d.get("evidence") or {}
        if d.get("stage") == "S1" and d.get("status") == _DONE and ev.get("artifacts"):
            n = (ev.get("iterations") or [d.get("closed_at")])[0]
            return {
                "reference": d["id"],
                "iteration": n,
                "dir": str(Path(session_dir) / f"iter_{n}"),
                "artifacts": [str(a) for a in ev["artifacts"]],
            }
    return None


def forged_pass(root, item_id: str) -> bool:
    """Whether the item passed on a forge's report: its passing attempt carries the forge's note (``_forged``).
    False for a stage the agent did itself, which is judged by its own numbers whatever an older forge of the item
    pinned (``_forge_skipped``): the turn that wires the kernel is then not told where "the forge left" one. True
    where it cannot be told (no lane record, no passing attempt), so that turn is told as it always was."""
    try:
        attempts = ((load(root) or {}).get("items") or {}).get(item_id, {}).get("attempts") or []
        passed = [a for a in attempts if isinstance(a, dict) and a.get("harness") == _PASS]
        return bool(passed[-1].get("forge")) if passed else True
    except Exception:  # what cannot be read changes nothing
        _logger.debug("whether the item passed on a forge's report was not read", exc_info=True)
        return True


def forge_pinned(root, item_id: str, attempts: list | None = None) -> dict | None:
    """A forge's pinned result for the item that no attempt has judged yet (arbor/forge.py ``fresh``): the forge
    ended well and the turn that would have declared the stage did not (it failed, or it was another rewrite's
    turn while a wave forged this one ahead). The item's next turn reads it; nothing is forged again. None
    otherwise: never forged, or its result was judged, and the next attempt forges anew. ``attempts``: the item's,
    for a rewrite whose lane is not the session's map now (what its last stretch left); the lane's own without."""
    try:
        from arbor import forge

        if attempts is None:
            attempts = ((load(root) or {}).get("items") or {}).get(item_id, {}).get("attempts") or []
        tried = [a.get("iteration") for a in attempts if isinstance(a, dict) and isinstance(a.get("iteration"), int)]
        return forge.fresh(root, item_id, max(tried) + 1 if tried else 0)
    except Exception:  # without a result to read, the forge runs
        _logger.debug("the forge's pinned result was not read", exc_info=True)
        return None


def _forge_skipped(state, row: dict | None, iid: str, entry: dict) -> bool:
    """Whether the forge was skipped for the item in the iteration that declared it, so that the agent did the
    stage: the iteration's row says so (its ``forge``). ``row``: the iteration's verdict row; without one, the
    session's rows of that iteration."""
    rows = (
        [row]
        if isinstance(row, dict)
        else [
            r
            for r in getattr(state, _LESSONS_ATTR, None) or []
            if isinstance(r, dict) and r.get("iteration") == entry.get("iteration")
        ]
    )
    return any(
        isinstance(r.get("forge"), dict) and r["forge"].get("item") == iid and r["forge"].get("status") == "skipped"
        for r in rows
    )


def _forged(root, entry: dict) -> tuple[dict, dict, str | None]:
    """A declaration on a forged item, as it is judged: its ``measured`` replaced by the forge's report's, its
    evidence gaining the pinned report; what the attempt records of the forge (``{"forge": {...}}``, with what the
    turn declared); and why it cannot be judged at all when the pinned report is not the one that was pinned.
    ``(entry, {}, None)`` for an item that was not forged, and without the forge module."""
    try:
        from arbor import forge
    except ImportError:
        return entry, {}, None
    try:
        rec = forge.record(root, entry["item"])
    except Exception as exc:  # a record that cannot be read judges nothing
        _logger.debug("the forge's record was not read", exc_info=True)
        return entry, {}, f"the forge's record for {entry['item']} cannot be read: {exc}"
    if not rec:
        return entry, {}, None
    note = {
        "forge": {"report": rec.get("report"), "sha256": rec.get("sha256"), "declared": entry.get("measured") or {}}
    }
    path = Path(str(rec.get("report") or ""))
    path = path if path.is_absolute() else Path(root) / path
    try:
        now = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return entry, note, f"the forge's pinned report cannot be read: {exc}"
    if now != rec.get("sha256"):
        return (
            entry,
            note,
            (
                f"the forge's report changed since it was pinned (sha256 {now[:12]}, pinned "
                f"{str(rec.get('sha256'))[:12]})"
            ),
        )
    # The pinned report is the stage's evidence. What the forge says it left (``artifacts``) is on the attempt's
    # note, not among the evidence: those are paths as the forge saw them, which this host may not hold.
    try:
        cited = path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        cited = str(path)
    note["forge"]["report"] = cited
    if rec.get("artifacts"):
        note["forge"]["artifacts"] = [str(a) for a in rec["artifacts"]]
    evidence = dict(entry.get("evidence") or {})
    have = [a for a in evidence.get("artifacts") or [] if directions.artifact_path(root, a).resolve() != path.resolve()]
    evidence["artifacts"] = [*have, cited]
    return {**entry, "measured": dict(rec.get("measured") or {}), "evidence": evidence}, note, None
