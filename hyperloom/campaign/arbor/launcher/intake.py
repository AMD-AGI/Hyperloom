# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A dealt round taken into the master's session: what its workers reported and kept.

A round's work is dealt to workers, each in a slot with a session of its own (arbor/slots/, ``roles.deal``). When
they have ended, the master's session takes the round in: each worker's report is folded into the master's map, its
stretch is booked as a NOTE, the directions the round left open are closed, the additions are integrated
(arbor/launcher/integrate.py), and the round's own report answers the master's order.

These are the steps, as functions of the master's session. The dealer that runs the workers itself
(arbor/launcher/dealer.py, ``arbor run --split workers``) calls them as each worker ends; a master that is given a round's
deliveries by a launcher calls the same ones, so the two cannot drift.

Each step is safe to give twice: a master that takes a round in may be started again after a kill, with the same
deliveries. A report folded twice changes nothing the second time (``roles.fold``), a stretch is booked once
(``book_stretch``), closing a closed direction is nothing (``close_left``), and the integration books each
addition's row once (``integrate.run``).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from arbor import component, roles
from arbor.launcher import integrate
from arbor.state import CampaignState

_SESSION_FILE = "session.json"
#: Whose fault an unreported round is, when it is not the harness's.
_ENVIRONMENT = "environment"
_UTF8 = "utf-8"
_ADDITION = "addition"


def out_of_time(report: dict) -> bool:
    """Whether a worker's report says its time ended its stretch: under a host its deadline (``deadline``), and
    alone its own time budget, which ends ``done`` and says so in its detail (arbor/master/). Its time is the
    round's, so nothing more is dealt in that round."""
    ended = report.get("ended")
    return ended == "deadline" or (ended == "done" and component.BUDGET_SAID in str(report.get("detail") or ""))


def unreported(dealt: dict, why: str) -> dict:
    """A report for an order whose worker wrote none: its directions come back open."""
    return {
        "schema": roles.REPORT_SCHEMA,
        "order": dealt["id"],
        "ended": why,
        "iterations": [None, None],
        "keeps": [],
        "summary": f"no report: {why}",
        "directions": {"closed": [], "open": list(dealt["map"]["open"]), "added": [], "proposals": []},
    }


def book_stretch(session_dir, report: dict, dealt: dict, added: bool, more: dict | None = None) -> bool:
    """The worker's stretch in the master's session: a NOTE at an iteration of its own, citing its directions.
    Booked once: False, and nothing written, when the session already has the row of that order. ``more``: what a
    delivered round adds to the row's ``worker`` (the round and the master's order it was dealt from, the worker's
    exit, a workspace left at another tree)."""
    path = Path(session_dir) / _SESSION_FILE
    state = CampaignState.load(path)
    if any(isinstance(r, dict) and (r.get("worker") or {}).get("order") == dealt["id"] for r in state.lessons):
        return False
    state.iteration += 1
    cites = ", ".join(dealt["map"]["open"])
    state.lessons.append(
        {
            "iteration": state.iteration,
            "decision": "NOTE",
            "ts": time.time(),
            "change": f"worker order {dealt['id']} ({cites}): {report.get('summary', '')}"[:600],
            "worker": {
                "order": dealt["id"],
                "ended": report.get("ended"),
                "session": report.get("session"),
                "keeps": len(report.get("keeps") or []),
                "addition": bool(added),
                **(more or {}),
            },
        }
    )
    state.save(path)
    return True


@dataclass(frozen=True)
class Reported:
    """What a dealt round reported, for the steps that close it: the master's ``order``, its workers' ``reports``
    and the round's number (``round_no``)."""

    order: dict
    reports: list
    round_no: int


def close_left(session_dir, reported: Reported, crashed, timed_out: bool) -> list[str]:
    """The directions the round leaves open in the master's map, closed ``killed`` saying why, unless the time is out
    (the master then ends the campaign). ``crashed``: the directions of a worker that left no report, which stay
    open: it says nothing about them. What was closed; nothing, the second time."""
    from arbor import directions

    order, reports, round_no = reported.order, reported.reports, reported.round_no
    doc, _ = directions.load(session_dir)
    if not doc or timed_out:
        return []
    state = roles.pool(order, reports)
    closed, left = [], []
    for d in doc.get("directions") or []:
        if d.get("status") != directions.OPEN:
            continue
        if d["id"] in crashed:
            left.append(d["id"])
            continue
        n = state["returned"].get(d["id"], 0)
        why = (
            f"handed back open by {n} workers: not settled in round {round_no}"
            if n
            else f"waits on {', '.join(d.get('depends_on') or [])}, which no worker settled in round {round_no}"
            if d.get("depends_on")
            else f"never dealt in round {round_no}"
        )
        d.update(status="killed", why=why, closed_at=order["start_iteration"], unsettled=True)
        closed.append(d["id"])
    if closed:
        directions.save(session_dir, doc)
        print(f"[arbor] Dealer: closed what the round left open: {', '.join(closed)}")
    if left:
        print(f"[arbor] Dealer: left open, its worker exited without a report: {', '.join(left)}")
    return closed


def round_report(session_dir, reported: Reported, additions, doc: dict, ended: str) -> dict:
    """The round's report, answering the master's order: its workers' stretches, and where the integration's record
    is."""
    order, reports, round_no = reported.order, reported.reports, reported.round_no
    state = CampaignState.load(Path(session_dir) / _SESSION_FILE)
    kept = len(doc.get("kept") or [])
    report = roles.worker_report(
        state,
        session_dir,
        order,
        ended,
        f"{len(reports)} worker stretches, {len(additions)} additions, {kept} kept by the integration",
    )
    report["workers"] = [
        {
            "order": r.get("order"),
            "ended": r.get("ended"),
            "session": r.get("session"),
            "keeps": len(r.get("keeps") or []),
            "summary": r.get("summary"),
        }
        for r in reports
    ]
    report["integration"] = str(integrate.where(session_dir, round_no) / "integration.json")
    report["summary"] = roles.summary(report)
    roles.write_report(session_dir, report)
    print(f"[arbor] Dealer: round {round_no}: {report['summary']}")
    return report


# ── a round a launcher delivers ───────────────────────────────────────────────────────────────────────────────────

#: ``<session>/integrate/round-<n>/``: the deliveries file a launcher writes, and the master's own record of taking
#: it in.
DELIVERED, RECORD = "delivered.json", "intake.json"
SCHEMA, RECORD_SCHEMA = "arbor.deliveries/3", "arbor.intake/3"
SCHEMA_FILE = Path(__file__).resolve().parent.parent.parent / "docs" / "schema" / "roles" / "deliveries.schema.json"
#: Why the launcher stopped dealing the round. ``drained`` is the only one after which the directions the round left
#: open are closed by the round's rule: with any other, nobody tried them.
DRAINED = "drained"
ENDED = (DRAINED, "deadline", "handoff", "no_slot", "stopped")  # the known ones; any other leaves open too
TAKING, TAKEN = "taking", "taken"
#: A round's workers were given their time and none came back with a report: the cause of a run that ends on
#: ``UNREPORTED_ROUNDS`` such rounds in a row. Otherwise a broken node, or a worker that cannot start, is dealt to
#: for as long as the campaign has time.
WORKERS_UNREPORTED, UNREPORTED_ROUNDS = "workers_unreported", 3
#: The causes that end a run and are no iteration's outcome, for the contract (``attribution.round_causes``).
ROUND_CAUSES = {
    WORKERS_UNREPORTED: f"{UNREPORTED_ROUNDS} dealt rounds in a row whose workers were given their time "
    "and left no report; by `environment` when no worker of them ever started, "
    "else by `harness`. On ABORTED.md and the exit record"
}
#: After these values of ``ended`` a round with no report counts: the dealing was not cut short from outside.
NO_SLOT = "no_slot"
COUNTED_ENDS = (DRAINED, NO_SLOT)
#: How a worker ends when it was stopped from outside (its exit record's reason, or the code of a signal's end):
#: that says nothing of the node or of Arbor.
STOPPED_REASONS, STOPPED_CODES = ("stopped", "interrupted"), (130, 143, -2, -15)


def unreported_round(doc: dict) -> str | None:
    """Whose fault a delivered round with no report is, when it counts toward the run's end: ``environment`` when
    no worker of it ever started (no slot could be made ready, or the command did not start: the node's), else
    ``harness``. None for a round that does not count: one with a report, one that dealt nothing because nothing
    was left to deal, one whose dealing was cut short (``ended`` is not in ``COUNTED_ENDS``), and one whose workers
    were all stopped from outside. A round with no order at all after ``no_slot`` counts, by ``environment``: no
    slot could be made ready, and without the count the master would order and the launcher fail for as long as
    the campaign has time."""
    orders = doc.get("orders") or []
    if not orders:
        # No order was even prepared. After `no_slot` that is the node's: no slot could be made ready, and the
        # master's next order would meet the same slots. A round with nothing to deal counts for nothing.
        return _ENVIRONMENT if doc.get("ended") == NO_SLOT else None
    if any(d.get("report") for d in orders) or doc.get("ended") not in COUNTED_ENDS:
        return None
    exits = [d.get("exit") or {} for d in orders]
    if all(e.get("reason") in STOPPED_REASONS or e.get("code") in STOPPED_CODES for e in exits):
        return None
    return _ENVIRONMENT if all(e.get("code") is None for e in exits) else "harness"


def unreported_streak(session_dir, round_no: int) -> list[dict]:
    """The rounds up to ``round_no`` that the master took in one after another with no report (their records,
    newest first): the streak that ends the run at ``UNREPORTED_ROUNDS``."""
    found = []
    for n in range(round_no, 0, -1):
        rec = load_record(session_dir, n)
        if not rec or rec.get("state") != TAKEN or not rec.get("unreported"):
            break
        found.append(rec)
    return found


def record_path(session_dir, round_no) -> Path:
    return integrate.where(session_dir, round_no) / RECORD


def load_record(session_dir, round_no) -> dict | None:
    """The master's record of taking round ``round_no`` in; None when it has not begun to."""
    try:
        doc = json.loads(record_path(session_dir, round_no).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def next_round(session_dir) -> int:
    """The number the session's next dealt round is kept under: one more than the highest round the session holds
    anything of, 1 where it holds none. What it holds of a round is under ``integrate/round-<n>/``, whichever route
    dealt it (a launcher's verbs, or the one process's dealer): the base its workers are prepared from, written as
    the round is dealt; a launcher's deliveries and the master's record of taking them in; the integration's
    record. So a campaign that deals every map round, each once, numbers its rounds as the map does, and one
    that deals a map round again counts on, with a base of its own.

    It is asked when the master writes an order, which it does only when none waits (``driver._master``): a round
    whose order still waits keeps its number. A number is used from the round's base on, taken in or not: workers
    prepared from a round's base must not find another under its number, and deliveries must not meet a record
    that holds another file's digest (a round cut after its report and before its record's last write)."""
    used = [0]
    for folder in integrate.where(session_dir, 0).parent.glob("round-*"):
        number = folder.name.partition("-")[2]
        if number.isdigit() and folder.is_dir() and any(folder.iterdir()):
            used.append(int(number))
    return max(used) + 1


def _save_record(session_dir, rec: dict) -> None:
    path = record_path(session_dir, rec["round"])
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".tmp")
    part.write_text(json.dumps(rec, indent=2) + "\n", encoding=_UTF8)
    part.replace(path)


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inside(session: Path, rel) -> Path | None:
    """``rel``, a path a deliveries file names, as a path inside the session; None when it is not one."""
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        return None
    path = (session / rel).resolve()
    return path if session.resolve() in path.parents else None


def _json(path) -> dict | None:
    try:
        doc = json.loads(Path(path).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def read(session_dir, path) -> tuple[dict | None, list[str]]:
    """The deliveries file at ``path``: ``(doc, [])``, or ``(None, why it is not one)``. It is a file inside the
    session, of the schema a launcher writes (``arbor.deliveries/3``)."""
    from arbor import interface

    session, path = Path(session_dir).resolve(), Path(path).resolve()
    if session not in path.parents:
        return None, [f"--delivered names {path}, which is not inside the session ({session})"]
    doc = _json(path)
    if doc is None:
        return None, [f"--delivered: {path} is not there, or is not a JSON object"]
    try:
        schema = json.loads(SCHEMA_FILE.read_text(encoding=_UTF8))
    except (OSError, ValueError) as exc:
        return None, [f"the deliveries' schema cannot be read ({exc})"]
    problems = interface.validate(doc, schema)
    return (None, [f"--delivered: {path.name}: {p}" for p in problems[:8]]) if problems else (doc, [])


def refusals(session_dir, path) -> list[str]:
    """Why the master does not take the deliveries at ``path`` in; [] when it does. Checked before the session is
    touched, so a refusal is a start's (``refused.json``, exit 2).

    The file is the round's that waits: its ``round`` is the open order's, and each delivery is of an order that was
    dealt from it in this session (``workers/<order id>/work_order.json``, whose ``deal.order`` is the master's
    order). A report or an addition it names is there, inside the session, and names that order. A delivery is
    final: the same round given with another file is refused. The same file again is always taken: a round already
    taken in is said to be, and one that was cut is taken up where it stopped."""
    doc, why = read(session_dir, path)
    if doc is None:
        return why
    session, n = Path(session_dir), doc["round"]
    rec = load_record(session, n)
    if rec is not None:
        if rec.get("sha256") != _sha(path):
            return [
                f"round {n} was given to the master with other deliveries (sha256 "
                f"{str(rec.get('sha256'))[:12]}, {rec.get('state')}): a delivery is final"
            ]
        if rec.get("state") == TAKEN:
            return []
    order = roles.open_order(session)
    if order is None:
        # Cut between the round's report and the record's last write: nothing is left to check against.
        return (
            []
            if rec is not None
            else [
                f"no work order of this session waits for its round: round {n} was not dealt from it, or it is answered"
            ]
        )
    if order.get("round") != n:
        return [f"the deliveries are round {n}'s, and the order that waits is round {order.get('round')}'s"]
    problems, seen = [], set()
    for d in doc["orders"]:
        oid = d["order"]
        if oid in seen:
            problems.append(f"order {oid} is delivered twice")
            continue
        seen.add(oid)
        problems += _delivery_problems(session, d, order)
    return problems[:8]


def _delivery_problems(session: Path, d: dict, order: dict) -> list[str]:
    """What is wrong with one delivery of the file: its order was not dealt in this session, or not from the order
    that waits; a report or an addition it names is not a file inside the session, or is another order's."""
    from arbor import slots

    oid = d["order"]
    dealt = roles.load(slots.order_dir(session, oid), roles.ORDER_FILE)
    if not dealt:
        return [f"order {oid}: no {roles.ORDER_FILE} under {slots.KEY}/{oid}: it was not dealt in this session"]
    problems = []
    if (dealt.get("deal") or {}).get("order") != order["id"]:
        problems.append(f"order {oid} was not dealt from the order that waits ({order['id']})")
    for key in ("report", _ADDITION):
        if d.get(key) is None:
            continue
        found = _inside(session, d[key])
        named = _json(found) if found else None
        if named is None:
            problems.append(f"order {oid}: its {key} ({d[key]}) is not a file inside the session")
        elif named.get("order") != oid:
            problems.append(f"order {oid}: its {key} ({d[key]}) is order {named.get('order')}'s")
        elif key == _ADDITION:
            # The schema's walk of the addition stays in this function: one below where it ran, not two.
            problems += _addition_problems(session, d, named, _not_an_addition(named))
    return problems


def _addition_problems(session: Path, d: dict, named: dict, fault: str | None) -> list[str]:
    """What is wrong with the addition a delivery names: it is not its schema's record (``fault``), or a patch it
    names, its own or a package's, is not in the session."""
    from arbor import slots

    oid = d["order"]
    if fault:
        # A field this master does not know is refused whole: read past, it would be half an addition.
        return [f"order {oid}: its addition ({d[_ADDITION]}) is not an {slots.ADDITION_SCHEMA} record: {fault}"]
    if named.get("patch") and not (_inside(session, named["patch"]) or Path()).is_file():
        return [f"order {oid}: its addition's patch ({named['patch']}) is not in the session"]
    return [
        f"order {oid}: its addition's patch for the package {p.get('name')} ({p['patch']}) is not in the session"
        for p in named.get("packages") or []
        if p.get("patch") and not (_inside(session, p["patch"]) or Path()).is_file()
    ]


def _not_an_addition(doc: dict) -> str | None:
    """What is wrong with an addition's record by its schema, the first fault (it names the field); None when it
    validates."""
    from arbor import interface, slots

    faults = interface.check_record(slots.ADDITION, doc)
    return str(faults[0]) if faults else None


def pending(session_dir) -> dict | None:
    """A round whose deliveries the master has begun to take in and not finished (the integration did not fit the
    time, or the command was cut): ``{"round", "deliveries"}``, for the exit record, so the next start's launcher
    gives the same file again. None when there is none."""
    found = []
    for path in sorted(integrate.where(session_dir, 0).parent.glob(f"round-*/{RECORD}")):
        rec = _json(path)
        if (
            rec
            and rec.get("state") == TAKING
            and isinstance(rec.get("round"), int)
            and isinstance(rec.get("deliveries"), str)
        ):
            found.append(rec)
    if not found:
        return None
    rec = max(found, key=lambda r: r["round"])
    return {"round": rec["round"], "deliveries": rec.get("deliveries")}


def undelivered(session_dir, order: dict, doc: dict) -> list[str]:
    """The orders that were dealt from the master's ``order`` in this session and that the deliveries ``doc`` do not
    name, by id. Leaving one out is no refusal (the master issues one order a round and the launcher deals the rest,
    so it cannot know them all beforehand), and it is said: what such a worker kept is integrated by nobody."""
    from arbor import slots

    named = {d.get("order") for d in doc.get("orders") or []}
    found = []
    for path in sorted((Path(session_dir) / slots.KEY).glob(f"*/{roles.ORDER_FILE}")):
        dealt = _json(path)
        if dealt and (dealt.get("deal") or {}).get("order") == order["id"] and dealt.get("id") not in named:
            found.append(str(dealt.get("id")))
    return found


#: <session>/workers/<order id>/: the launcher's marker that a person dropped the order's work with its round.
DROPPED, DROPPED_RECORD = "dropped.json", "dropped"


def dropped(session_dir, order_id: str, round_no: int) -> dict | None:
    """The launcher's marker that a person dropped the dealt order ``order_id`` with round ``round_no``
    (``arbor launch --drop-round``), or None. A marker that does not validate (``arbor.dropped/3``), or that names
    another order or another round, is passed over: it is a remark on a note, and no round stops for it."""
    from arbor import interface, slots

    doc = _json(Path(session_dir) / slots.KEY / order_id / DROPPED)
    if doc is None or interface.check_record(DROPPED_RECORD, doc):
        return None
    return doc if doc["order"] == order_id and doc["round"] == round_no else None


def _dropped_says(marks: dict) -> str:
    """Who dropped which orders, and when, for the note's words."""
    return "; ".join(f"{oid} by {m['by'] or 'a person'}, {m['at']}" for oid, m in marks.items())


def book_undelivered(session_dir, round_no: int, order: dict, orders: list[str], marks: dict | None = None) -> bool:
    """A NOTE row for the orders of ``round_no`` that were dealt and not delivered. Booked once a round.
    ``marks``: the ones a person dropped with the round, by id (``dropped``). Their work was set aside by a
    decision and is not owed; the others were dealt and never handed in, which is the case to look at."""
    path = Path(session_dir) / _SESSION_FILE
    state = CampaignState.load(path)
    if any(isinstance(r, dict) and (r.get("undelivered") or {}).get("round") == round_no for r in state.lessons):
        return False
    marks = {oid: m for oid, m in (marks or {}).items() if oid in orders}
    rest = [oid for oid in orders if oid not in marks]
    one = len(orders) == 1
    said = (
        f"round {round_no}: {len(orders)} dealt order{' is' if one else 's are'} in no delivery "
        f"({', '.join(orders)}): nothing of {'it' if one else 'theirs'} was folded or integrated. "
    )
    if marks:
        which = ("it" if one else "them") if not rest else f"{len(marks)} of them"
        said += (
            f"A person dropped {which} with the round's work (`arbor launch --drop-round`: "
            f"{_dropped_says(marks)}): that work was set aside and is not owed. "
        )
    if rest:
        said += (
            (f"{', '.join(rest)} {'was' if len(rest) == 1 else 'were'} dealt and never handed in. " if marks else "")
            + f"What {'it' if len(rest) == 1 else 'one of them'} kept is in its slot's addition "
            f"(workers/<order id>/) and in no tree of the master's"
        )
    state.iteration += 1
    state.lessons.append(
        {
            "iteration": state.iteration,
            "decision": "NOTE",
            "ts": time.time(),
            "change": said.strip()[:600],
            "undelivered": {"round": round_no, "orders": list(orders), "dropped": list(marks)},
        }
    )
    state.save(path)
    return True


def _exit_says(exit_: dict | None) -> str:
    """Why a worker left no report, from what the launcher saw of its exit."""
    exit_ = exit_ or {}
    if exit_.get("code") is None:
        return "its worker never started"
    return f"the worker exited {exit_['code']}" + (f" ({exit_['reason']})" if exit_.get("reason") else "")


@dataclass(frozen=True)
class Bounds:
    """The time the master has to take a round in: ``left``, the seconds it has; ``ab_s``, what one addition's A/B
    takes; ``rounds``, the rounds of that A/B; ``reserve_s``, the time the round's dealing left for the
    integration; ``may_wait``, a next job can take the round in (the bound is a job's hand-off time, not the
    campaign's deadline)."""

    left: float | None = None
    ab_s: float | None = None
    rounds: int | None = None
    reserve_s: float | None = None
    may_wait: bool = False


def _folded(session: Path, doc: dict, order: dict) -> tuple[list, set, list]:
    """Each order of the deliveries ``doc``, in the file's order: its report folded into the master's map and its
    stretch booked. The reports, the directions of the workers that left none, and the additions for the
    integration."""
    from arbor import slots

    n = doc["round"]
    reports, crashed, additions = [], set(), []
    for d in doc["orders"]:
        dealt = roles.load(slots.order_dir(session, d["order"]), roles.ORDER_FILE)
        report = _json(_inside(session, d["report"])) if d.get("report") else None
        more = {"dealt": {"round": n, "order": order["id"]}}
        if report is None:
            report = unreported(dealt, _exit_says(d.get("exit")))
            crashed.update(dealt["map"]["open"])
            more["exit"] = {"reason": (d.get("exit") or {}).get("reason"), "code": (d.get("exit") or {}).get("code")}
        reports.append(report)
        folded = roles.fold(session, report, at=order["start_iteration"])
        add = None
        if d.get("addition"):
            took = _json(_inside(session, d["addition"]))
            add = _as_addition(session, took, dealt, report)
            additions.append(add)
            if took.get("left"):
                more["left"] = took["left"]  # the workspace was left at another tree than the one it kept
        book_stretch(session, report, dealt, bool(add), more)
        print(
            f"[arbor] Master: order {dealt['id']} ({report.get('ended')}): {report.get('summary', '')}"
            + (f"; closed {', '.join(folded['closed'])}" if folded["closed"] else "")
            + ("; an addition for the integration" if add else "")
        )
    return reports, crashed, additions


def _as_addition(session: Path, took: dict, dealt: dict, report: dict) -> dict:
    """A delivered addition as the integration takes it: its patches resolved inside the session, its order, its
    directions and their best rank, and what its worker kept."""
    ranks = [x.get("rank") for x in dealt["map"]["directions"] if isinstance(x.get("rank"), int)]
    return {
        **took,
        "patch": str(_inside(session, took["patch"])) if took.get("patch") else None,
        # A package's patch is named as the workspace's is, relative to the session.
        "packages": [
            {**p, "patch": str(_inside(session, p["patch"])) if p.get("patch") else None}
            for p in took.get("packages") or []
            if isinstance(p, dict)
        ],
        "order": dealt["id"],
        "directions": list(dealt["map"]["open"]),
        "rank": min(ranks or [999]),
        "keeps": [str(k.get("change") or "")[:120] for k in report.get("keeps") or []],
    }


def _undelivered_open(session: Path, order: dict, doc: dict) -> set:
    """The orders dealt from ``order`` that the deliveries do not name, said once as a NOTE; the directions they
    held, which nobody's report settles: they stay open, as a worker's that left no report do."""
    from arbor import slots

    n = doc["round"]
    left_out = undelivered(session, order, doc)
    marks = {oid: mark for oid in left_out if (mark := dropped(session, oid, n))}
    if left_out and book_undelivered(session, n, order, left_out, marks):
        print(
            f"[arbor] Master: round {n}: dealt and in no delivery: {', '.join(left_out)}. Nothing of theirs is "
            f"taken in" + (f" ({', '.join(marks)} dropped by a person)" if marks else ""),
            file=sys.stderr,
        )
    held = set()
    for oid in left_out:
        held.update(
            (roles.load(slots.order_dir(session, oid), roles.ORDER_FILE) or {}).get("map", {}).get("open") or []
        )
    return held


def _integration_waits(session: Path, n: int, additions: list, bounds: Bounds) -> str | None:
    """Why the round's integration is not begun now, or None: additions are still to measure, a next job can take
    the round in, and the time left is less than they take (their A/Bs, and never more than the reserve)."""
    measured = {e["order"] for e in (integrate.load(session, n) or {}).get("additions") or [] if e.get("outcome")}
    todo = [a for a in additions if a["order"] not in measured]
    needs = [x for x in (bounds.ab_s * len(todo) if bounds.ab_s else None, bounds.reserve_s) if x]
    need = min(needs) if needs else None
    if todo and bounds.may_wait and bounds.left is not None and need and bounds.left < need:
        return (
            f"round {n}'s integration waits: {len(todo)} additions to measure, about {need / 60:.0f} "
            f"min, and {max(0.0, bounds.left) / 60:.0f} min are left. The reserve was short; the same deliveries "
            f"are taken in at the next start"
        )
    return None


def _unreported_end(session: Path, n: int, by: str | None) -> dict:
    """What a taken round adds to its answer when it is the last of ``UNREPORTED_ROUNDS`` rounds in a row with no
    report: ``{"unreported": {"by", "rounds", "why"}}``; else nothing."""
    streak = unreported_streak(session, n) if by else []
    if len(streak) < UNREPORTED_ROUNDS:
        return {}
    # The node's when every round of the streak is; the harness's when any worker started and left nothing.
    whose = _ENVIRONMENT if all(r["unreported"] == _ENVIRONMENT for r in streak) else "harness"
    rounds_said = ", ".join(str(r["round"]) for r in reversed(streak))
    return {
        "unreported": {
            "by": whose,
            "rounds": [r["round"] for r in reversed(streak)],
            "why": f"{len(streak)} rounds in a row (rounds {rounds_said}) whose workers left no report: "
            + ("no worker could be started" if whose == _ENVIRONMENT else "their workers started and wrote none")
            + ". Each order's row says how its worker ended",
        }
    }


def _record_taken(session: Path, rec: dict, doc: dict, reported: int) -> str | None:
    """The record's last write, the round is taken in; whose fault the round is when it left no report and counts
    (``unreported_round``), else None."""
    rec.pop("pending", None)
    by = unreported_round(doc)
    rec.update(
        state=TAKEN,
        reported=reported,
        orders=len(doc["orders"]),
        taken=time.time(),
        **({"unreported": by} if by else {}),
    )
    _save_record(session, rec)
    return by


def take(config_path, session_dir, path, bounds: Bounds | None = None, ab_run=None) -> dict:
    """Take the round the deliveries at ``path`` are of into the master's session, as ``dealer.Round`` does for the
    workers it runs itself: each report folded and its stretch booked, in the file's order (a later deal depended on
    the earlier reports); what the round left open closed, after a round that drained; the additions integrated by
    rank; the round's report written, which answers the master's order.

    ``bounds`` (``Bounds``): ``left``, the seconds the master has; ``ab_s``, what one addition's A/B takes;
    ``reserve_s``, the time the round's dealing left for the integration; ``may_wait``, a next job can take the
    round in (its bound is a hand-off time). Then, with additions still to measure and less time than they
    take (their A/Bs, and never more than the reserve the launcher kept), the integration is not begun: the record
    stays ``taking`` and the caller hands over, to be given the same file at the next start. At the campaign's own
    deadline nothing comes after, so the integration is begun with what is left, as a dealer's is, and its A/Bs mind
    the deadline. Every step is safe to give twice, by order id, so the same
    call after a kill takes up where it stopped. Returns ``{"round", "state", "ended", "reported", "orders"}``, with
    ``pending`` (why the integration waits) or ``restore_failed`` when it is not ``taken``, ``again`` for a
    round that was already taken in, and ``unreported`` (``{"by", "rounds", "why"}``) when this is the last of
    ``UNREPORTED_ROUNDS`` rounds in a row with no report: the run ends there."""
    bounds = Bounds() if bounds is None else bounds
    session, doc = Path(session_dir), json.loads(Path(path).read_text(encoding=_UTF8))
    n, ended = doc["round"], doc["ended"]
    reported = sum(1 for d in doc["orders"] if d.get("report"))
    out = {"round": n, "ended": ended, "reported": reported, "orders": len(doc["orders"])}
    rec = load_record(session, n) or {
        "schema": RECORD_SCHEMA,
        "round": n,
        "state": TAKING,
        "ended": ended,
        "sha256": _sha(path),
        "deliveries": Path(path).resolve().relative_to(session.resolve()).as_posix(),
        "began": time.time(),
    }
    if rec.get("state") == TAKEN:
        print(f"[arbor] Master: round {n} is taken in ({rec.get('reported')} of {rec.get('orders')} orders reported)")
        return {**out, "state": TAKEN, "again": True}
    order = roles.open_order(session)
    if order is None:  # cut after the round's report: only the record's last write was missing
        rec.update(state=TAKEN, reported=reported, orders=len(doc["orders"]), taken=time.time())
        _save_record(session, rec)
        return {**out, "state": TAKEN, "again": True}
    _save_record(session, rec)
    print(
        f"[arbor] Master: taking round {n} in: {len(doc['orders'])} orders, {reported} reported, dealing ended "
        f"`{ended}`"
    )
    reports, crashed, additions = _folded(session, doc, order)
    crashed.update(_undelivered_open(session, order, doc))
    reported_round = Reported(order, reports, n)
    close_left(session, reported_round, crashed, timed_out=ended != DRAINED)
    why = _integration_waits(session, n, additions, bounds)
    if why:
        rec.update(pending=why)
        _save_record(session, rec)
        print(f"[arbor] Master: {why}")
        return {**out, "state": TAKING, "pending": why}
    left = bounds.left
    result = integrate.run(
        config_path,
        session,
        n,
        sorted(additions, key=lambda a: (a["rank"], a["order"])),
        integrate.Measuring(
            time.time() + left if left is not None else time.time() + 365 * 86400, ab_run=ab_run, rounds=bounds.rounds
        ),
    )
    # What the round booked in this session (each stretch, each integration's verdict) is saved by now: written to
    # the session's metrics, once (arbor/records/row_metrics.py).
    from arbor.records import row_metrics

    row_metrics.emit_rows(session)
    if result.get("restore_failed"):
        return {**out, "state": TAKING, "restore_failed": True}
    round_report(session, reported_round, additions, result, ended)
    by = _record_taken(session, rec, doc, reported)
    return {**out, "state": TAKEN, **_unreported_end(session, n, by)}
