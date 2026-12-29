# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A dealt round under the launcher: several workers at once, each in a slot of the config's ``workers`` block.

``python3 -m arbor launch --split workers`` starts a master that deals its map (``arbor master --deal``). When the
master has ordered, this module runs the round, through the reference client alone:

1. **The slots and the reserve** (``host.slots("plan")``), and the workers' bound: the campaign's time left less the
   integration's reserve (``arbor check --split workers``: ``bounds.workers.worker_s``), or this job's hand-off time
   less the reserve when that is sooner. No order is dealt past the bound, and each worker's deadline is the bound.
   Once this session's workers have measured an iteration, no order is dealt with less than one before the bound
   either (the round's floor, ``bounds.workers.floor_s``: the reserve and that iteration).
2. **The round's base** (``host.slots("base")``).
3. **Dealing:** for each free slot, the next order (``host.deal``), the slot made ready (``host.slots("prepare")``),
   and its worker started (``arbor worker --order W --config C``), its output in the order's ``worker.log``.
4. **A worker that ended:** what it kept is taken (``host.slots("addition")``, which waits out a worker that was
   killed and still reads as alive), its delivery is noted, and its slot is dealt again.
5. **The deliveries** (``<session>/integrate/round-<n>/delivered.json``, ``arbor.deliveries/3``): every order that was
   dealt, in the order the workers ended, and how the round ended. Written whole, with one rename. The launcher then
   gives it to the master (``arbor master --deal --delivered FILE``), which folds, measures and decides.

**Every command gets the launch's environment** (``env``: ``ARBOR_ROOT``, where the campaign's packs are). The
config the launcher runs is in the session, outside the checkout, so a command without it does not find the pack:
on a node every ``arbor slots`` verb answered "the config does not load".

**The launcher interprets nothing:** a delivery carries the worker's exit as it was (its record's reason, its
command's code). The master decides what a missing report means.

**A worker that ran and left no report settles nothing,** so the deal would give its directions out again, and
again after the next worker died the same way. The launcher holds them for the rest of the round: they stay open,
and the master's next map has them. An order whose worker never started is another matter: nothing was tried, its
slot sits the round out, and its directions go to another slot.

**A worker that ended at its deadline says the round's time is out.** A worker's deadline is the round's bound, and
a worker ends ``deadline`` before that moment, as soon as its next iteration would not fit. Dealing on would hand
its direction to a next worker with the same deadline, which ends at once, and again, until the deal counts the
direction as handed back too often and the round reads as drained: the master then closes it as tried and not
settled, for lack of time and not on evidence. So after one such end nothing more is dealt, the workers still
running finish, and the round ends by its bound.

**How a round ends** (``ended``): ``drained`` (nothing left to deal, no worker running), ``deadline`` or
``handoff`` (the bound was reached with directions still to deal: named by what the bound was made from), or
``no_slot`` (no slot could start a worker). A stop (SIGTERM, Ctrl-C) reaches every running worker; nothing starts
after it, and nothing is given to the master.

**After a kill of the launcher,** its own record of the round (``<session>/launcher/round-<n>.json``) names the
orders it started. The next launch waits for each such worker to end, takes its delivery, and goes on dealing.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from arbor import host
from arbor.launcher import DIR

SCHEMA = "arbor.deliveries/3"
FILE = "delivered.json"
DRAINED, DEADLINE, HANDOFF, NO_SLOT = "drained", "deadline", "handoff", "no_slot"
#: What ``Round.run`` answers beside a deliveries file: the round was stopped, or could not be run at all.
STOPPED, REFUSED = "stopped", "refused"
#: How often the running workers are looked at, and how often a worker that still reads as alive is asked again.
POLL_S, ALIVE_POLL_S = 10.0, 20.0
#: How long a stopped worker has to end before the launcher gives up waiting for it.
STOP_WAIT_S = 180.0


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _read(path) -> dict | None:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def where(session, round_no: int) -> Path:
    """The round's deliveries file."""
    return Path(session) / "integrate" / f"round-{round_no}" / FILE


def pending(session) -> str | None:
    """The deliveries the master must take in before anything is dealt, at a launch's start; None when there are
    none. The exit record says so when a master handed off inside its integration (``intake``, arbor.host 2.76):
    a launcher started by a new job has no memory, and the record is there for it. Else the file this launcher
    wrote last, which covers a kill: a round already taken in is said to be, and the master goes on."""
    info = host.end(session)
    intake = getattr(info, "intake", None) if info is not None else None
    named = (intake or {}).get("deliveries") if isinstance(intake, dict) else None
    if named:
        path = Path(named) if Path(named).is_absolute() else Path(session) / named
        if path.is_file():
            return str(path)
    return last_delivered(session)


def last_delivered(session) -> str | None:
    """The deliveries file the launcher last wrote for this session, from its own records; None when it wrote
    none, when that file's round turned out to be gone (``not_taken`` with ``round_gone``), or when a person
    dropped the round (``drop``). Given to the master again at a launch's start: a round already taken in is said
    to be, and the master goes on (arbor.host 2.76). A file the master refused for a round it still waits for is
    given again at every start, and refused again, until it is put right or dropped: a second start is often not
    a person's (a requeued job, a successor), and must not be what drops a round's work."""
    found = None
    for path in sorted((Path(session) / DIR).glob("round-*.json")):
        doc = _read(path) or {}
        if doc.get("delivered") and Path(doc["delivered"]).is_file():
            found = None if (doc.get("not_taken") or {}).get("round_gone") else doc["delivered"]
    return found


def drop(session, delivered, by: str = "") -> Path:
    """A person's word that a round's dealt work is dropped (``arbor launch --drop-round N``): the deliveries are
    kept under the launcher's folder, the round's orders are marked dropped in the launcher's record, and the
    launcher no longer gives the file. The master is then started without it; its order still waits, so the round
    is dealt again. Where the copy is."""
    n = (_read(delivered) or {}).get("round")
    path = Path(session) / DIR / f"round-{n}.json"
    doc = _read(path) or {"round": n, "orders": [], "delivered": str(delivered)}
    kept = (
        Path(session) / DIR / f"round-{n}" / f"delivered-dropped-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    )
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_bytes(Path(delivered).read_bytes())
    for entry in doc.get("orders") or []:
        entry["dropped"] = True
        # In the order's own folder too (arbor.dropped/3), so the session says a person dropped it, not only that
        # it was in no delivery: the master reads it when it takes the round in again, and its `undelivered` note
        # says such an order's work was set aside (arbor/launcher/intake.py ``dropped``).
        mine = Path(str(entry.get("session") or "")).parent
        if entry.get("session") and mine.is_dir():
            _write(
                mine / "dropped.json",
                {
                    "schema": "arbor.dropped/3",
                    "order": entry["order"],
                    "round": n,
                    "by": by or None,
                    "at": _iso(time.time()),
                },
            )
    doc.setdefault("drops", []).append(
        {"at": _iso(time.time()), "by": by, "deliveries": str(kept), "refused": doc.pop("not_taken", None)}
    )
    doc["delivered"] = None
    _write(path, doc)
    return kept


#: The master's order that waits for its round, in the session (arbor.work_order/3).
ORDER_FILE = "work_order.json"


def round_gone(session, delivered) -> tuple[bool, str]:
    """Whether the round a deliveries file is of is no longer the session's, and how that reads: no order of the
    session waits, or the one that waits is of another round (a session restored to an earlier checkpoint). Read
    from the two files, not from a refusal's words. A file whose round is the waiting order's is still owed."""
    mine = (_read(delivered) or {}).get("round")
    order = _read(Path(session) / ORDER_FILE)
    if order is None:
        return True, f"the deliveries are of round {mine}, and no order of the session waits"
    if order.get("round") != mine:
        return True, f"the deliveries are of round {mine}, and the order that waits is of round {order.get('round')}"
    return False, f"the deliveries are of round {mine}, which the session's order still waits for"


#: What the master's refusal says when it had begun taking in other deliveries for the round (arbor/launcher/intake.py):
#: a delivery is final, so no second file for that round is taken, and a drop cannot free it.
FINAL = "with other deliveries"


def final(reasons) -> bool:
    """Whether a refusal says the round's intake had begun with other deliveries: dealing the round again would
    only be refused the same way."""
    return any(FINAL in str(r) for r in reasons or ())


def not_taken(session, delivered, reasons, gone: bool) -> Path:
    """Note that the master refused a deliveries file, with its reasons, in the launcher's own record of that
    round. Nothing is deleted: the file stays where it is, and a person can give it by hand. The launcher does
    not give it again by itself."""
    n = (_read(delivered) or {}).get("round")
    path = Path(session) / DIR / f"round-{n}.json"
    doc = _read(path) or {"round": n, "orders": [], "delivered": str(delivered)}
    doc["not_taken"] = {
        "at": _iso(time.time()),
        "deliveries": str(delivered),
        "reasons": [str(r) for r in reasons],
        "round_gone": gone,
    }
    _write(path, doc)
    return path


@dataclass(frozen=True)
class Launched:
    """What the launch gives a round of its workers: the flags each worker's command gets (``worker_flags``), the
    commands' environment (``env``), this job's hand-off time (``until``), how the round's lines are said
    (``say``), the stops asked so far (``stopping``, which the launch appends to; a list of the round's own when
    None), a rolling job's ``tick``, and whether each dealt order's session starts with what earlier workers
    wrote on its directions (``carry``, the launch's ``--continue``)."""

    worker_flags: tuple | list = ()
    env: dict | None = None
    until: float | None = None
    say: object = print
    stopping: list | None = None
    tick: object = None
    carry: bool = False


@dataclass(frozen=True)
class Means:
    """How a round reads the time and waits: its ``clock`` and its ``sleep`` (a test's move on at once)."""

    clock: object = time.time
    sleep: object = time.sleep


class Round:
    """One dealt round: from the master's order to the deliveries file."""

    def __init__(self, config, session, order_path, by: Launched | None = None, means: Means | None = None):
        by, means = by or Launched(), means or Means()
        worker_flags, env, until, say = by.worker_flags, by.env, by.until, by.say
        stopping, tick, clock, sleep = by.stopping, by.tick, means.clock, means.sleep
        self.config, self.session, self.order_path = str(config), Path(session), str(order_path)
        self.worker_flags, self.env, self.until = list(worker_flags), env, until
        self.say, self.stopping, self.tick = say, stopping if stopping is not None else [], tick
        self.clock, self.sleep, self.carry = clock, sleep, by.carry
        self.order = _read(order_path) or {}
        self.n = int(self.order.get("round") or 0)
        self.record_path = self.session / DIR / f"round-{self.n}.json"
        self.record = _read(self.record_path) or {
            "round": self.n,
            "order": self.order.get("id"),
            "orders": [],
            "delivered": None,
        }
        self.running: dict[str, dict] = {}  # slot -> its entry in the record, with the Run when started here
        self.sat_out: set[str] = set()
        self.bound: float | None = None
        self.bound_from: str | None = None
        self.margin = 0.0  # how long before the bound the dealing stops: one worker iteration
        self.timed_out = False  # a worker ended at its deadline: the bound is as good as reached

    # ── the launcher's own record of the round ──────────────────────────────────────────────

    def _save(self) -> None:
        _write(
            self.record_path,
            {**self.record, "orders": [{k: v for k, v in e.items() if k != "run"} for e in self.record["orders"]]},
        )

    def _entry(self, slot: str, order_id: str, dealt: Path, directions: list, ready: dict) -> dict:
        entry = {
            "order": order_id,
            "slot": slot,
            "dealt": str(dealt),
            "directions": list(directions),
            "session": ready["session"],
            "log": ready["log"],
            "state": "prepared",
            "delivery": None,
        }
        self.record["orders"].append(entry)
        self._save()
        return entry

    # ── the bound ───────────────────────────────────────────────────────────────────────────

    def _bounds(self, reserve_s: float) -> None:
        """The workers' bound, and what it was made from: the campaign's time left less the reserve (the check's
        ``worker_s``), or this job's hand-off time less the reserve when that is sooner."""
        now = self.clock()
        checked = host.check(self.config, ["--split", "workers"], env=self.env)
        workers = ((checked.get("plan") or {}).get("bounds") or {}).get("workers") or {}
        left = workers.get("worker_s")
        if isinstance(left, (int, float)):
            self.bound, self.bound_from = now + float(left), DEADLINE
        if self.until is not None and (self.bound is None or self.until - reserve_s < self.bound):
            self.bound, self.bound_from = self.until - reserve_s, HANDOFF
        # The round's floor (arbor.host 2.78): the reserve and one iteration of this session's workers, once they
        # have measured one. A worker dealt with less than an iteration before the bound ends at once, having
        # tried nothing; so no order is dealt in that last stretch, as the one process's dealer deals none.
        floor = workers.get("floor_s")
        if isinstance(floor, (int, float)) and not isinstance(floor, bool):
            self.margin = max(0.0, float(floor) - reserve_s)

    def _past(self) -> bool:
        """Whether nothing more is dealt: a worker ended at its deadline, or less is left before the bound than
        one worker iteration (``margin``; none measured yet: the bound itself)."""
        return self.timed_out or (self.bound is not None and self.clock() >= self.bound - self.margin)

    # ── a delivery ──────────────────────────────────────────────────────────────────────────

    def _rel(self, path) -> str | None:
        try:
            return Path(path).resolve().relative_to(self.session.resolve()).as_posix()
        except (ValueError, OSError):
            return None

    def _addition(self, entry: dict) -> str | None:
        """What the worker kept, taken (``arbor slots addition``): the record's path, or None. A worker that was
        killed reads as alive until its heartbeat is old; the verb says how long to wait, and this waits."""
        while True:
            taken = host.slots(
                "addition", self.config, round=self.n, slot=entry["slot"], order_id=entry["order"], env=self.env
            )
            if "error" not in taken:
                if taken.get("left"):
                    self.say(
                        f"round {self.n}: {entry['slot']}'s workspace was left at {taken['left']['workspace'][:10]}"
                        f", not at the tree order {entry['order']} kept ({taken['left']['kept'][:10]}): an "
                        f"iteration was cut before it was judged. The addition is what it kept"
                    )
                return taken.get("addition")
            if taken.get("key") != "slot" or self.stopping:
                self.say(f"round {self.n}: what order {entry['order']} kept could not be taken: {taken['error']}")
                return None
            self.say(
                f"round {self.n}: {entry['slot']}'s worker still reads as alive; asking again in {ALIVE_POLL_S:.0f} s"
            )
            self.sleep(ALIVE_POLL_S)

    def _deliver(self, entry: dict, code: int | None) -> None:
        """Note how an order's worker ended and take what it kept. The launcher interprets nothing."""
        mine = Path(entry["session"])
        info = host.end(mine, code)
        report = mine / "worker_report.json"
        said = _read(report) if report.is_file() else None
        # Taken for every order that was prepared, a worker that never started included (it answers null): the
        # slot is made ready for another order only once its last order's addition was taken.
        addition = self._addition(entry)
        entry["delivery"] = {
            "order": entry["order"],
            "exit": {"reason": info.end if info else None, "code": code},
            "report": self._rel(report) if said and said.get("order") == entry["order"] else None,
            "addition": self._rel(addition) if addition else None,
        }
        entry["state"] = "ended"
        entry["ended_at"] = _iso(self.clock())
        self._save()
        self.say(
            f"round {self.n}: {entry['slot']} ended order {entry['order']} "
            f"({entry['delivery']['exit']['reason'] or 'no exit record'}, exit {code})"
            + ("" if entry["delivery"]["report"] else "; no report")
            + ("; an addition for the master" if entry["delivery"]["addition"] else "")
        )

    def _delivered(self) -> list[dict]:
        """The round's deliveries, in the order the workers ended. An order a person dropped with its round is
        not among them: its round is dealt again."""
        ended = [e for e in self.record["orders"] if e.get("delivery") and not e.get("dropped")]
        return sorted(ended, key=lambda e: e.get("ended_at") or "")

    # ── dealing ─────────────────────────────────────────────────────────────────────────────

    def _held(self) -> list[str]:
        """The directions no deal may give out now: the running workers', and those of a worker that ran and left
        no report (held for the rest of the round: the deal would hand them out again, to die the same way)."""
        unsettled = [
            e
            for e in self.record["orders"]
            if e.get("delivery") and e.get("started") and not e["delivery"]["report"] and not e.get("dropped")
        ]
        return [d for e in [*self.running.values(), *unsettled] for d in e["directions"]]

    def _reports(self) -> list[str]:
        return [str(self.session / e["delivery"]["report"]) for e in self._delivered() if e["delivery"]["report"]]

    def _deal(self, slot: str, size: int) -> str:
        """Deal one order to ``slot`` and start its worker. ``started``; ``nothing`` when no order is free now;
        ``sat_out`` when the slot could not take one (it sits the round out)."""
        k = len(self.record["orders"]) + len(self.sat_out) + 1
        dealt = self.session / DIR / f"round-{self.n}" / f"dealt-{k:03d}.json"
        dealt.parent.mkdir(parents=True, exist_ok=True)
        line = host.deal(self.order_path, dealt, reports=self._reports(), held=self._held(), size=size, env=self.env)
        if not line.get("order"):
            return "nothing"
        ready = host.slots(
            "prepare",
            self.config,
            round=self.n,
            slot=slot,
            order=dealt,
            deadline=_iso(self.bound) if self.bound is not None else "none",
            env=self.env,
        )
        if "error" in ready:
            # Not prepared, so not an order of the round: its directions are free again for another slot.
            self.say(f"round {self.n}: {slot} could not be made ready ({ready['error']}): it sits the round out")
            self.sat_out.add(slot)
            return "sat_out"
        if self.carry:
            self._carried(slot, ready["order"])
        entry = self._entry(slot, ready["order"], dealt, line.get("directions") or [], ready)
        try:
            entry["run"] = host.launch(
                ready["config"],
                ["--order", ready["order_file"], *self.worker_flags],
                command="worker",
                env=self.env,
                log=ready["log"],
                precheck=False,
                session=ready["session"],
            )
        except host.HostError as exc:
            self.say(f"round {self.n}: {slot}'s worker could not be started ({exc}): it sits the round out")
            entry["state"] = "not_started"
            self._deliver(entry, None)
            self.sat_out.add(slot)
            return "sat_out"
        entry["state"], entry["started"] = "started", True
        self._save()
        self.running[slot] = entry
        self.say(f"round {self.n}: {slot} works {', '.join(entry['directions'])} (order {entry['order']})")
        return "started"

    def _carried(self, slot: str, order_id: str) -> None:
        """With ``--continue``: the ledger records earlier workers wrote on the order's directions, laid into its
        session before its worker starts (``arbor slots carry``). Said where any were laid. A refusal is said
        too, and so is a verb that could not be run (it ended in an error, or ran out of its time); the worker
        starts without them either way: what it would have read is knowledge, not a condition."""
        try:
            carried = host.slots("carry", self.config, round=self.n, slot=slot, order_id=order_id, env=self.env)
        except host.HostError as exc:
            carried = {"error": str(exc)}
        if "error" in carried:
            self.say(f"round {self.n}: {slot} starts without earlier ledger records ({carried['error']})")
        elif carried.get("records"):
            orders = ", ".join(f"order {given['order']}" for given in carried.get("from") or [])
            self.say(f"round {self.n}: {slot} starts with {carried['records']} ledger record(s) of {orders}")

    def _recover(self) -> None:
        """Orders an earlier launch started and never delivered: wait for each worker to end, and take its
        delivery. Its command is not this process's, so its exit code is not known (null)."""
        for entry in self.record["orders"]:
            if entry.get("delivery"):
                continue
            if entry["state"] == "prepared":  # prepared, and the launcher died before the start
                entry["state"] = "not_started"
            self.say(
                f"round {self.n}: order {entry['order']} in {entry['slot']} was started by an earlier launch: "
                "taking its delivery"
            )
            self._deliver(entry, None)

    def _stop(self) -> None:
        for entry in self.running.values():
            entry["run"].terminate()
        give_up = self.clock() + STOP_WAIT_S
        while self.clock() < give_up and any(e["run"].running() for e in self.running.values()):
            self.sleep(1.0)
        self._save()

    def run(self) -> tuple[str | None, str]:
        """Run the round. The deliveries file and how the round ended; or None with ``stopped`` or ``refused``."""
        plan = self._opened()
        if plan is None:
            return None, REFUSED
        self._recover()
        free, drained = [s["name"] for s in plan["slots"]], False
        while True:
            drained = self._dealt_out(free, int(plan["size"]))
            if self.stopping:
                self._stop()
                self.say(f"round {self.n}: stopped; nothing is given to the master")
                return None, STOPPED
            if not self.running:
                break
            self.sleep(POLL_S)
            if self.tick:
                self.tick()
            self._taken_in(free)
        return self._closed(drained, free)

    def _opened(self) -> dict | None:
        """The round's plan, its bound set and its base exported, with the round's first line said; None when the
        order does not read as one or the plan or the base is refused (said)."""
        if not self.order.get("id") or not self.n:
            self.say(f"the master's order {self.order_path} does not read as one: no round")
            return None
        plan = host.slots("plan", self.config, env=self.env)
        if "error" in plan:
            self.say(f"refused: {plan['error']}")
            return None
        self._bounds(float(plan["reserve_s"]))
        base = host.slots("base", self.config, round=self.n, env=self.env)
        if "error" in base:
            self.say(f"refused: {base['error']}")
            return None
        names = [s["name"] for s in plan["slots"]]
        self.say(
            f"round {self.n}: {len(names)} slots ({', '.join(names)}), base {str(base['commit'])[:10]}"
            + (
                f"; the workers' bound is {_iso(self.bound)} (the {self.bound_from} less the reserve of "
                f"{plan['reserve_s'] / 60:.0f} min)"
                + (
                    f"; no order is dealt in the last {self.margin / 60:.0f} min before it, one iteration of this "
                    f"session's workers"
                    if self.margin
                    else ""
                )
                if self.bound is not None
                else "; no deadline"
            )
        )
        return plan

    def _dealt_out(self, free: list, size: int) -> bool:
        """Deal to the free slots while there is something to deal; whether the map had nothing left with no worker
        running (the round is drained)."""
        drained = False
        while free and not self.stopping and not self._past():
            got = self._deal(free[0], size)
            if got == "nothing":
                drained = not self.running
                break
            free.pop(0)
        return drained

    def _taken_in(self, free: list) -> None:
        """Take the delivery of each worker that has ended and free its slot; a worker that ended at its deadline
        ends the dealing."""
        for slot, entry in list(self.running.items()):
            if entry["run"].running():
                continue
            del self.running[slot]
            self._deliver(entry, entry["run"].wait(0))
            free.append(slot)
            if entry["delivery"]["exit"]["reason"] == DEADLINE and self.bound is not None and not self.timed_out:
                self.timed_out = True
                self.say(
                    f"round {self.n}: order {entry['order']}'s worker ended at its deadline, which is the "
                    f"round's bound ({_iso(self.bound)}): nothing more is dealt in this round"
                )

    def _closed(self, drained: bool, free: list) -> tuple[str, str]:
        """Write the deliveries file and the round's record; the file and how the round ended."""
        ended = DRAINED if drained else self.bound_from if self._past() else NO_SLOT if not free else DRAINED
        out = where(self.session, self.n)
        _write(
            out,
            {
                "schema": SCHEMA,
                "round": self.n,
                "ts": _iso(self.clock()),
                "ended": ended,
                "orders": [e["delivery"] for e in self._delivered()],
            },
        )
        self.record["delivered"] = str(out)
        self.record["ended"] = ended
        self._save()
        self.say(f"round {self.n} ended ({ended}): {len(self._delivered())} orders delivered ({out})")
        return str(out), ended
