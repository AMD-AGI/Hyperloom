# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``ARBOR_STANDALONE=1 arbor run --split workers``: one master, several workers per round,
standalone, in one process, in one job on one node.

Since arbor.host 2.79 ``arbor run --split workers`` on a campaign's own config is the launcher's
(arbor/launcher/round.py), which deals the same rounds through the commands. This module is the one process's
dealing, kept for one release behind ``ARBOR_STANDALONE=1``.

**A round:**
1. **The master maps** (``arbor master --deal``): the setup, the dossier, the map, which it starts itself. It exits
   ``ordered``, its work order listing the map's open directions.
2. **Dealing:** each free slot (arbor/slots/) gets an order of a few open directions (``roles.deal``: by rank, as
   their dependencies allow, none a running worker holds). The slot's workspace is reset to the round's base first.
3. **The workers run at once,** each ``arbor worker --order W --config C`` in a session of its own, its output in
   ``<session>/workers/<order>/worker.log``. Its budget ends the integration's reserve before the run's. No order
   is dealt with less than the round's floor left (the reserve, and one worker iteration once the run's workers have
   measured theirs), nor after a worker ended for its time: that time is the round's, and the round then ends as
   one whose time is out, with what is open left open.
4. **A slot frees when its worker exits.** Its report folds into the master's map (``roles.fold``), what it kept is
   taken from its workspace (``slots.addition``), the slot's server is stopped, and the slot is dealt again.
5. **Drain:** nothing is left to deal, and no worker runs. A direction still open was handed back too often, or waits
   on one that was: it is closed ``killed``, saying so, and the next map may bring it back. One whose worker exited
   without a report stays open: a worker that died settled nothing. When the time left is the reserve, they all stay
   open: the master ends the campaign instead of a round.
6. **Integration** (arbor/launcher/integrate.py): the additions by rank, each A/B'd on this node against the tree so far.
7. **The round's report** answers the master's order (``worker_report.json`` in its session), so its next command takes
   the map on: the update round, then the next round.

Each worker's stretch is a NOTE in the master's session, at an iteration of its own, and each measured addition a KEEP
or a REVERT (arbor/launcher/integrate.py): the round's record (``directions._close_round``) counts both.

A SIGTERM goes on to every running command; nothing starts after it, and the round is not integrated.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from arbor import component, roles, slots
from arbor.launcher import intake, integrate

#: Named so because functions here have a ``log`` of their own (a worker's log file).
_logger = logging.getLogger(__name__)

POLL_S = 10.0


def _spawn(argv: list[str], log, env: dict):
    return subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)


def run(argv: list[str] | None, args, spawn=None) -> int:
    """The rounds, until the master ends the campaign; the exit code. ``spawn(argv, log, env)`` starts a worker's
    command and returns its process (``subprocess.Popen``'s ``poll`` and ``send_signal``)."""
    from arbor import driver, master
    from arbor.cli.iterate import _find_arbor_root

    config_path = str(Path(args.config).resolve())
    try:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        pool = slots.plan(raw)
        session_dir = master.session_of(config_path)
        from arbor.pack.loader import load_campaign

        reserve = slots.reserve_s(raw, load_campaign(config_path, str(_find_arbor_root(Path(config_path)))))
    except (OSError, ValueError) as exc:
        print(f"[arbor] Run: --split workers: {exc}", file=sys.stderr)
        return 2
    started = time.time()
    budget = raw.get("time_budget_minutes")
    if isinstance(budget, str) and budget.strip().lower() == component.NO_DEADLINE:
        budget = None  # "none": no time budget, as the loader reads it (arbor/pack/loader.py)
    deadline = started + 60 * float(budget) if budget else None
    rest = driver._without(list(argv or []), "--split")
    for_worker = driver._without(
        driver._without(driver._without(rest, "--config"), "--review-gate", False), "--no-review-gate", False
    )
    rest += ["--started", repr(started), "--deal"]
    from arbor.cli import payload

    payload.started_by(session_dir, args, "run")  # each command it starts names this run's record (``by``)
    env = {**os.environ, "ARBOR_ROOT": str(_find_arbor_root(Path(config_path)))}
    print(
        f"[arbor] Run: {len(pool)} worker slots: "
        + "; ".join(f"{s.name} {s.container} cards {','.join(map(str, s.gpu_ids))} port {s.port}" for s in pool)
    )
    while True:
        (session_dir / roles.EXIT_FILE).unlink(missing_ok=True)
        rc = driver._call([sys.executable, "-m", "arbor", "master", *rest])
        done = roles.load(session_dir, roles.EXIT_FILE) or {}
        if rc != 0 or driver._stopping or done.get("outcome") != roles.ORDERED:
            return rc
        order = roles.read_order(done["path"])
        rc = Round(
            Of(config_path, raw, session_dir),
            order,
            Workers(pool, for_worker, env, spawn or _spawn),
            Timing(deadline, reserve),
        ).run()
        if rc != 0 or driver._stopping:
            return rc


@dataclass(frozen=True)
class Of:
    """Whose round it is: the campaign's config (its path and what it reads as) and the master's session."""

    config_path: object
    raw: dict
    session_dir: object


@dataclass(frozen=True)
class Workers:
    """How a round's workers run: the slots (``pool``), the arguments each worker's command gets beside its order
    and its config (``worker_args``), its environment, and what starts it (``spawn``)."""

    pool: object
    worker_args: list
    env: dict
    spawn: object


@dataclass(frozen=True)
class Timing:
    """A round's time: the campaign's ``deadline`` (None: none), the ``reserve`` kept for the integration (the
    config's when None), and the round's own ``clock`` and ``sleep`` (a test's moves on at once)."""

    deadline: float | None
    reserve: float | None = None
    clock: object = time.time
    sleep: object = time.sleep


class Round:
    """One round's dealing, from the master's order to the round's report."""

    def __init__(self, of: Of, order, workers: Workers, timing: Timing):
        config_path, raw, session_dir = of.config_path, of.raw, of.session_dir
        pool, worker_args, env, spawn = workers.pool, workers.worker_args, workers.env, workers.spawn
        deadline, reserve, clock, sleep = timing.deadline, timing.reserve, timing.clock, timing.sleep
        self.config_path, self.raw, self.session_dir, self.order = config_path, raw, Path(session_dir), order
        self.clock, self.sleep = clock, sleep  # the round's own clock and wait: a test's moves on at once
        self.pool, self.deadline, self.worker_args, self.env, self.spawn = pool, deadline, worker_args, env, spawn
        self.n = order.get("round")
        self.reserve = slots.reserve_s(raw) if reserve is None else reserve
        self.reports: list[dict] = []
        self.crashed: set[str] = set()  # the directions of an order whose worker exited without its report
        self.additions: list[dict] = []
        self.running: dict[str, dict] = {}

    def left(self) -> float | None:
        return None if self.deadline is None else self.deadline - self.clock()

    def held(self) -> list[str]:
        return [did for w in self.running.values() for did in w["order"]["map"]["open"]]

    def floor(self) -> float:
        """The least time left with which an order is dealt: the reserve, and one worker iteration once this run's
        workers have measured theirs (``slots.round_floor``)."""
        return slots.round_floor(self.raw, None, self.session_dir, kept={"reserve_s": self.reserve})["floor_s"]

    def _measuring(self) -> integrate.Measuring:
        """How this round's additions are measured: to the round's deadline (a year from now where it has none),
        with the A/B's rounds the config's ``workers`` block names."""
        return integrate.Measuring(
            self.deadline if self.deadline is not None else self.clock() + 365 * 86400,
            rounds=slots.block(self.raw).get("ab_rounds"),
        )

    def run(self) -> int:
        from arbor import driver

        base = slots.export_base(self.raw, integrate.where(self.session_dir, self.n) / "base")
        slots.stop_master(self.raw)  # its cards are the slots' until the integration
        print(
            f"[arbor] Dealer: round {self.n}, base {base['commit'][:10]}, "
            f"{len(self.order['map']['open'])} open directions: {', '.join(self.order['map']['open'])}"
        )
        free, timed_out = list(self.pool), False
        previous = signal.signal(signal.SIGTERM, self._forward)
        try:
            while True:
                left = self.left()
                if free and not timed_out and left is not None and left <= self.floor():
                    timed_out = True
                if not timed_out:
                    self._deal_out(free, base)
                if not self.running:
                    break
                self.sleep(POLL_S)
                timed_out = self._taken_back(free, timed_out)
        finally:
            signal.signal(signal.SIGTERM, previous)
        if driver._stopping:
            print("[arbor] Dealer: stopped; the round is not integrated")
            return 128 + driver._stopping[0]
        return self._integrated(timed_out)

    def _deal_out(self, free: list, base: dict) -> None:
        """Deal an order to each free slot, while the map has one to deal and no stop is asked."""
        from arbor import driver

        while free and not driver._stopping:
            dealt = roles.deal(self.order, self.reports, self.held(), slots.size(self.raw))
            if dealt is None:
                break
            slot = free.pop(0)
            try:
                self.start(slot, dealt, base)
            except Exception as exc:  # the slot sits the round out; its order goes back
                _logger.debug("a slot could not start its order", exc_info=True)
                print(f"[arbor] Dealer: {slot.name} could not start order {dealt['id']}: {exc}", file=sys.stderr)
                self.reports.append(intake.unreported(dealt, f"not started: {exc}"))

    def _taken_back(self, free: list, timed_out: bool) -> bool:
        """Take in each worker that has ended and free its slot; whether the round's time is up (it was, or a
        worker ended for its time)."""
        for name, w in list(self.running.items()):
            rc = w["proc"].poll()
            if rc is not None:
                del self.running[name]
                self.finish(w, rc)
                free.append(w["slot"])
                if self.deadline is not None and not timed_out and intake.out_of_time(self.reports[-1]):
                    # Its time is the round's: a next worker would get the same end and stop at once, and
                    # after two such hand-backs the round would read as drained and close what it left.
                    timed_out = True
                    print(
                        f"[arbor] Dealer: round {self.n}: order {w['order']['id']}'s worker ended for "
                        f"its time, which is the round's: nothing more is dealt in this round"
                    )
        return timed_out

    def _integrated(self, timed_out: bool) -> int:
        """Close what the round left, integrate its additions and write its report; the dealer's exit code."""
        self.close_left(timed_out)
        doc = integrate.run(
            self.config_path,
            self.session_dir,
            self.n,
            sorted(self.additions, key=lambda a: (a["rank"], a["order"])),
            self._measuring(),
        )
        if doc.get("restore_failed"):
            print("[arbor] Dealer: the integration could not put the master's tree back; stopping", file=sys.stderr)
            return 1
        self.report(doc, "time" if timed_out else "drained")
        return 0

    def _forward(self, signum, _frame) -> None:
        from arbor import driver

        driver._stopping.append(signum)
        for w in self.running.values():
            w["proc"].send_signal(signum)

    def start(self, slot: slots.Slot, dealt: dict, base: dict) -> None:
        """Deal ``dealt`` to ``slot``: its workspace at the base, its config and order written, its worker started."""
        where = slots.order_dir(self.session_dir, dealt["id"])
        at = slots.prepare(slot, base, f"round {self.n}, order {dealt['id']}, master {base['commit'][:10]}")
        doc = slots.worker_config(self.raw, slot, where, base.get("config") or {})
        limits = dict(dealt.get("limits") or {})
        if limits.get("time_budget_minutes"):
            # The worker's budget is its config's, from the run's start (the order's): it ends the reserve early.
            limits["time_budget_minutes"] = max(1.0, float(limits["time_budget_minutes"]) - self.reserve / 60)
            doc["time_budget_minutes"] = limits["time_budget_minutes"]
        cfg = slots.write_config(where, doc)
        dealt.update(
            limits=limits,
            slot={
                "name": slot.name,
                "container": slot.container,
                "gpu_ids": list(slot.gpu_ids),
                "port": slot.port,
                "base": at,
            },
        )
        path = where / roles.ORDER_FILE
        path.write_text(json.dumps(dealt, indent=2) + "\n", encoding="utf-8")
        log = open(where / "worker.log", "ab")
        try:
            proc = self.spawn(
                [
                    sys.executable,
                    "-m",
                    "arbor",
                    "worker",
                    "--order",
                    str(path),
                    "--config",
                    str(cfg),
                    *self.worker_args,
                ],
                log,
                self.env,
            )
        finally:
            log.close()  # the child holds its own descriptor
        self.running[slot.name] = {"slot": slot, "order": dealt, "dir": where, "at": at, "proc": proc}
        print(
            f"[arbor] Dealer: {slot.name} (cards {','.join(map(str, slot.gpu_ids))}) works "
            f"{', '.join(dealt['map']['open'])} (order {dealt['id']})"
        )

    def finish(self, w: dict, rc: int) -> None:
        """A worker exited: its report folded into the master's map, its stretch booked, what it kept taken."""
        slot, dealt = w["slot"], w["order"]
        report = roles.load(w["dir"] / "session", roles.REPORT_FILE)
        if not report or report.get("order") != dealt["id"]:
            # The worker wrote no report: one is made for it, and its directions come back open.
            report = intake.unreported(dealt, f"the worker exited {rc}")
            self.crashed.update(dealt["map"]["open"])
        self.reports.append(report)
        folded = roles.fold(self.session_dir, report, at=self.order["start_iteration"])
        try:
            add = slots.addition(slot, w["at"], self.raw, w["dir"] / "addition.patch", w["dir"] / "session")
            if add and add.get("left"):
                print(
                    f"[arbor] Dealer: {slot.name}: order {dealt['id']}'s workspace was left at "
                    f"{add['left']['workspace'][:10]}, not at the tree it kept ({add['left']['kept'][:10]}): an "
                    f"iteration was cut before it was judged. The addition is what it kept"
                )
        except Exception as exc:  # its KEEPs stay in its session; the master's tree goes on without
            _logger.debug("what a slot's order kept could not be taken", exc_info=True)
            print(
                f"[arbor] Dealer: {slot.name}: what order {dealt['id']} kept could not be taken: {exc}", file=sys.stderr
            )
            add = None
        if add is not None:
            ranks = [d.get("rank") for d in dealt["map"]["directions"] if isinstance(d.get("rank"), int)]
            add.update(
                order=dealt["id"],
                directions=list(dealt["map"]["open"]),
                rank=min(ranks or [999]),
                keeps=[str(k.get("change") or "")[:120] for k in report.get("keeps") or []],
            )
            self.additions.append(add)
        try:
            slots.stop(slot)
        except Exception as exc:  # the master's A/B stops every server it finds anyway
            _logger.debug("a slot's server did not stop cleanly", exc_info=True)
            print(f"[arbor] Dealer: {slot.name}: its server did not stop cleanly: {exc}", file=sys.stderr)
        self._book(report, dealt, add)
        print(
            f"[arbor] Dealer: {slot.name} reported order {dealt['id']} ({report.get('ended')}): "
            f"{report.get('summary', '')}"
            + (f"; closed {', '.join(folded['closed'])}" if folded["closed"] else "")
            + ("; an addition for the integration" if add else "")
        )

    def _book(self, report: dict, dealt: dict, add: dict | None) -> None:
        """The worker's stretch in the master's session: a NOTE at an iteration of its own, citing its directions."""
        intake.book_stretch(self.session_dir, report, dealt, bool(add))

    def close_left(self, timed_out: bool) -> list[str]:
        """The directions the round leaves open in the master's map, closed ``killed`` saying why, unless the time is
        out (the master then ends the campaign)."""
        return intake.close_left(
            self.session_dir, intake.Reported(self.order, self.reports, self.n), self.crashed, timed_out
        )

    def report(self, doc: dict, ended: str) -> dict:
        """The round's report, answering the master's order."""
        return intake.round_report(
            self.session_dir, intake.Reported(self.order, self.reports, self.n), self.additions, doc, ended
        )
