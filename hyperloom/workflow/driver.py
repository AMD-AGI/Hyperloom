# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The built-in driver: it runs a workflow's steps in their order, in one process, with nothing to install.

A driver only orders the steps of ``steps.py``. This one goes through the blocks: a round's gate, the block's
plan, its jobs (as many at once as the spec has nodes, each after the jobs it waits for), then its booking. The
Snakemake rules in ``snakemake/`` are a second driver for the same steps and the same files, so a run started by
one can be carried on by the other.

A driver can be killed at any time. The jobs it started go on, and a driver started again finds every record:
a booked block is not run again, a planned block keeps its plan, and a started job is waited for, not launched.
"""

from __future__ import annotations

import fcntl
import queue
import sys
import threading

from hyperloom.workflow import steps
from hyperloom.workflow.steps import Flow

#: Another driver holds the workdir.
EXIT_HELD = 4


def changed(flow: Flow) -> str | None:
    """The first started block that the spec no longer describes as it was planned; ``None`` when all still do."""
    k = 0
    while steps.pinned(flow, k).is_file():
        if k >= len(flow.blocks):
            return f"block number {k + 1} has started, and the spec no longer has it"
        block = flow.blocks[k]
        if steps.read(steps.pinned(flow, k))["hash"] != flow.planner.block_hash(block):
            return f"block {block['id']} (number {k + 1}) has started, and the spec changed it"
        k += 1
    return None


def run_jobs(flow: Flow, k: int, poll: float) -> None:
    """Every job of block ``k`` that has no ``done`` file yet: in the plan's order, as many at once as there are
    nodes, each after the jobs it waits for. A step that raises ends the run with its error."""
    plan = steps.plan_file(flow, k)
    left = [j["id"] for j in steps.read(plan)["jobs"] if not steps.done_file(flow, j["id"]).is_file()]
    waits = {jid: steps.after(plan, jid) for jid in left}
    width = max(1, len(flow.spec.get("nodes") or ()))
    ended: queue.Queue = queue.Queue()
    running: set[str] = set()

    def work(jid: str) -> None:
        try:
            steps.job(flow, jid, steps.done_file(flow, jid), poll)
            ended.put((jid, None))
        except BaseException as exc:  # handed to the driver's own thread, which raises it
            ended.put((jid, exc))

    while left or running:
        for jid in list(left):
            if len(running) >= width:
                break
            if all(steps.done_file(flow, d).is_file() for d in waits[jid]):
                left.remove(jid)
                running.add(jid)
                # A daemon: a driver that is interrupted leaves at once, and the job itself goes on.
                threading.Thread(target=work, args=(jid,), name=f"job-{jid}", daemon=True).start()
        if not running:
            raise RuntimeError(f"jobs that wait for each other: {left}")
        jid, exc = ended.get()
        running.discard(jid)
        if exc is not None:
            raise exc


def run(flow: Flow, poll: float = 30.0) -> int:
    """Drive the workflow to its end, or to the point where it waits. 0: done. 2: a started block was changed.
    3: it waits for a go-ahead. 4: another driver holds the workdir."""
    w = flow.workdir
    w.mkdir(parents=True, exist_ok=True)
    with open(w / "driver.lock", "a") as lock:  # the kernel drops it when this process ends, however it ends
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another driver holds {w}", file=sys.stderr)
            return EXIT_HELD
        why = changed(flow)
        if why:
            print(f"{why}: put it back as it was, or start a new workdir", file=sys.stderr)
            return steps.EXIT_CHANGED
        if not steps.state_before(flow, 0).is_file():
            steps.init(flow, steps.state_before(flow, 0))
        for k in range(len(flow.blocks)):
            if steps.state_after(flow, k).is_file():
                continue
            rnd = steps.gate_round(flow, k)
            if rnd and not steps.gate_file(flow, rnd).is_file():
                code = steps.gate(flow, rnd, steps.gate_file(flow, rnd))
                if code:
                    return code
            code = steps.plan(flow, k, steps.plan_file(flow, k))
            if code:
                return code
            run_jobs(flow, k, poll)
            code = steps.book(flow, k, steps.state_after(flow, k))
            if code:
                return code
    return 0


__all__ = ["EXIT_HELD", "changed", "run", "run_jobs"]
