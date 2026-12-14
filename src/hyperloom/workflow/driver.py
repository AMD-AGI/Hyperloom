# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The built-in driver: it runs a workflow's steps in their order, in one process, with nothing to install.

A driver only orders the steps of ``steps.py``. This one goes through the blocks: a round's gate, the block's
plan, then passes over the block's jobs until every one has ended, then the block's booking. In a pass it looks
once at each job that runs, and starts each job that can start: one whose earlier jobs have ended, on a node no
job holds. Between two passes it sleeps. So one process watches every job, however long the jobs run.

``run`` is that driver for a caller with nothing else to do, and ``arun`` is the same driver as a coroutine, for a
caller that has an event loop: between two passes it awaits, and the loop's other tasks run. A caller whose jobs
are its own coroutines makes the passes itself and awaits its jobs between them (``awaited.py``).

The Snakemake rules in ``snakemake/`` are a second driver for the same steps and the same files, so a run started
by one can be carried on by the other.

A driver can be killed at any time. The jobs it started go on, and a driver started again finds every record:
a booked block is not run again, a planned block keeps its plan, and a started job is looked at, not launched.
The one exception is a job that ran in the killed driver's own process (``awaited.py``): it was cut with the
driver, and the next driver launches it again.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import functools
import itertools
import sys
import time

from hyperloom.workflow import steps
from hyperloom.workflow.steps import Flow

#: Another driver holds the workdir.
EXIT_HELD = 4
#: The driver was given a number of passes, and has made them; jobs still run.
EXIT_PASSES = 5
#: The caller asked the driver to stop, and it did, between two blocks.
EXIT_STOPPED = 7


class HandedOver(Exception):
    """A job handed itself over, and the spec says the driver ends there (``handover: stop``)."""


def changed(flow: Flow) -> str | None:
    """Why the spec no longer describes the run that began: a run of the planner's fixed steps given blocks, or
    the other way round; else the first started block that is not as it was planned. ``None`` when all still
    is."""
    if steps.pinned(flow, 0).is_file():
        was_fixed = bool(steps.read(steps.pinned(flow, 0)).get("fixed"))
        if was_fixed and not flow.fixed:
            return "this run was made by the fixed steps, and the spec has blocks of its own now"
        if flow.fixed and not was_fixed:
            return "this run was made by a spec with blocks of its own, and the spec has none now"
    k = 0
    while steps.pinned(flow, k).is_file():
        if k >= len(flow.blocks):
            return f"block number {k + 1} has started, and the spec no longer has it"
        block = flow.blocks[k]
        if steps.read(steps.pinned(flow, k))["hash"] != flow.planner.block_hash(block):
            return f"block {block['id']} (number {k + 1}) has started, and the spec changed it"
        k += 1
    return None


def waits_for(doc: dict, job: dict) -> list[str]:
    """The jobs of its block that a job starts after (``steps.after``, from the plan itself)."""
    if job.get("of"):
        return [job["of"]]
    return [j["id"] for j in doc["jobs"] if j["kind"] == steps.PREPARE] if job.get("after") == steps.PREPARE else []


def one_pass(flow: Flow, k: int, state: dict, handles: dict, spawn_fn=None) -> bool:
    """One pass over block ``k``: first a look at each job that runs, then a start for each that can start, in the
    plan's order, a job that closes another before the rest. ``handles`` holds the launches this driver made, by
    job; a job an earlier driver started is looked at through its files. Whether every job of the block has
    ended."""
    spec, p = flow.spec, flow.planner
    doc = steps.plan_of(flow, k)
    fresh: set[str] = set()  # started in this pass: a job is looked at from the pass after its start on
    for planned in doc["jobs"]:  # what ended, what failed to launch, what ran past its bound
        jid, out = planned["id"], steps.done_file(flow, planned["id"])
        started = p.job_dir(spec, planned) / steps.STARTED
        if out.is_file() or not started.is_file() or jid in fresh:
            continue
        job, before = dict(planned), dict(state)
        steps.ready(flow, doc, job, before)  # the node of the job it closes, a merge's candidate tree
        handed = int(steps.tries(flow, job).get("handed_over", 0))
        got, rec, handle = steps.look(flow, job, steps.read(started), handles.get(jid), spawn_fn)
        if got is steps.AGAIN:  # its launch failed, or it handed itself over: pending again, and this pass may start it
            handles.pop(jid, None)
            if spec.get("handover") == "stop" and int(steps.tries(flow, job).get("handed_over", 0)) > handed:
                # A flow inside one job of a scheduler: the job that handed over ended its part at this job's
                # hand-off time, and launched again here it would run past it. The next job's driver launches it.
                raise HandedOver(jid)
            continue
        if handle is not None:
            handles[jid] = handle
        if got is None:
            continue
        chained = steps.finish(flow, steps.Block(doc, before), job, steps.Ended(rec, got), spawn_fn)
        handles.pop(jid, None)
        if chained is not None:  # the job that closes it was started on its node
            handles[chained[0]] = chained[1]
            fresh.add(chained[0])
    steps.repin(flow, k)  # a pending job whose node left the spec, or is out, would wait for it forever
    doc = steps.plan_of(flow, k)
    for planned in sorted(doc["jobs"], key=lambda j: not j.get("of")):  # what can start
        jid, out = planned["id"], steps.done_file(flow, planned["id"])
        jdir = p.job_dir(spec, planned)
        if out.is_file() or (jdir / steps.STARTED).is_file():
            continue
        if not all(steps.done_file(flow, d).is_file() for d in waits_for(doc, planned)):
            continue
        job, before = dict(planned), dict(state)
        cannot = steps.ready(flow, doc, job, before)
        if cannot is not None:
            steps.write(out, cannot)
            continue
        jdir.mkdir(parents=True, exist_ok=True)
        with steps.locked(jdir / "start.lock"):
            node = None if (jdir / steps.STARTED).is_file() else steps.try_claim(flow, job, doc)
            if node is not None:
                job["ran_on"] = node
                handles[jid] = steps.launch(flow, job, before, spawn_fn)[1]
    return all(steps.done_file(flow, j["id"]).is_file() for j in doc["jobs"])


def _open(flow: Flow, k: int) -> int:
    """Block ``k`` before its jobs: the gate of the round it begins, then its plan. 0, else the code the run ends
    with."""
    rnd = steps.gate_round(flow, k)
    if rnd and not steps.gate_file(flow, rnd).is_file():
        code = steps.gate(flow, rnd, steps.gate_file(flow, rnd))
        if code:
            return code
    return steps.plan(flow, k, steps.plan_file(flow, k))


def _jobs(flow: Flow, k: int, handles: dict, spawn_fn, spent):
    """The passes over block ``k``, as a generator: it yields after each pass that left jobs running. Its value is
    0 when every job of the block has ended, else the code the run ends with."""
    state = steps.read(steps.state_before(flow, k))
    try:
        while not one_pass(flow, k, state, handles, spawn_fn):
            why = steps.stranded(flow, k)
            if why:  # the log's last line says why, and a driver run again tries every node again
                steps.event(flow, k, why)
                return steps.EXIT_NO_NODE
            if spent():
                return EXIT_PASSES
            yield
    except HandedOver:
        return steps.HANDED_OVER
    return 0


def passes(flow: Flow, spawn_fn=None, max_loops: int | None = None, stop=None):
    """The drive itself, as a generator, for a caller that holds the workdir (``driving``). It yields each time a
    pass over a block left jobs running: the caller waits there, in its own way, and asks for the next pass. Its
    value is the driver's exit code (``run``)."""
    why = changed(flow)
    if why:
        print(f"{why}: put it back as it was, or start a new workdir", file=sys.stderr)
        return steps.EXIT_CHANGED
    booked = steps.latest_state(flow)[0]  # the run goes on after its last booked block
    if booked == 0 and not steps.state_before(flow, 0).is_file():
        steps.init(flow, steps.state_before(flow, 0))
    steps.resumed(flow, booked)  # a new run of the driver: every node gets its launches again
    steps.cut(flow, booked)  # and a job that ran in the last driver's own process is pending again
    handles: dict[str, object] = {}
    made = itertools.count(1)

    def spent() -> bool:
        return max_loops is not None and next(made) >= max_loops

    for k in range(booked, len(flow.blocks)):
        if stop is not None and stop():
            return EXIT_STOPPED
        code = _open(flow, k) or (yield from _jobs(flow, k, handles, spawn_fn, spent))
        code = code or steps.book(flow, k, steps.state_after(flow, k))
        if code:
            return code
    return 0


def more(drive) -> int | None:
    """One pass more of a drive (``passes``): its exit code when it is over, else ``None`` (wait, then ask
    again)."""
    try:
        next(drive)
    except StopIteration as over:
        return over.value
    return None


@contextlib.contextmanager
def driving(flow: Flow, spawn_fn=None, max_loops: int | None = None, stop=None):
    """Hold the workdir for one driver, and give its drive as a function: each call makes passes until jobs are
    left running and returns ``None``, or returns the exit code when the drive is over. With the workdir held by
    another driver, the function returns ``EXIT_HELD`` at once."""
    flow.workdir.mkdir(parents=True, exist_ok=True)
    held = steps.lock_file(flow)
    held.parent.mkdir(parents=True, exist_ok=True)
    with open(held, "a") as lock:  # the kernel drops it when this process ends, however it ends
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another driver holds {flow.workdir} (the lock is {held})", file=sys.stderr)
            yield lambda: EXIT_HELD
            return
        drive = passes(flow, spawn_fn, max_loops, stop)
        try:
            yield functools.partial(more, drive)
        finally:
            drive.close()


def run(flow: Flow, poll: float = steps.POLL_S, spawn_fn=None, max_loops: int | None = None, stop=None) -> int:
    """Drive the workflow to its end, or to the point where it waits. 0: done. 2: a started block was changed.
    3: it waits for a go-ahead. 4: another driver holds the workdir. 5: ``max_loops`` passes were made, and jobs
    still run. 6: no node is left for the jobs that wait. 7: ``stop()`` said to stop, which is asked before
    each block, so that a job that runs is waited for and booked. 75: a job handed itself over and the spec
    says the driver ends there (``handover: stop``); a driver run again launches it. ``spawn_fn(spec, node,
    command)`` starts a job and gives a handle with ``poll()``; the default runs the spec's launch line here."""
    with driving(flow, spawn_fn, max_loops, stop) as more:
        while (code := more()) is None:
            time.sleep(poll)
    return code


async def arun(flow: Flow, poll: float = steps.POLL_S, spawn_fn=None, max_loops: int | None = None, stop=None) -> int:
    """``run`` as a coroutine, for a caller with an event loop of its own: the same drive and the same exit codes,
    and between two passes it awaits, so the loop's other tasks run while the jobs do.

    A pass is made on the loop and awaits nothing: it reads a few small files and launches what can start, so no
    other task of the loop finds a block half looked at, and ``spawn_fn`` may start a job as a task of the loop.
    Keep ``poll`` short when jobs are such tasks: the driver learns that one ended at its next pass.

    Cancelling it ends the driver as a kill ends ``run``: the workdir is free again, the jobs it launched go on,
    and a driver started again finds every record. ``stop()`` is asked on the loop, before each block."""
    with driving(flow, spawn_fn, max_loops, stop) as more:
        while (code := more()) is None:
            await asyncio.sleep(poll)
    return code


__all__ = [
    "EXIT_HELD",
    "EXIT_PASSES",
    "EXIT_STOPPED",
    "HandedOver",
    "arun",
    "changed",
    "driving",
    "more",
    "one_pass",
    "passes",
    "run",
    "waits_for",
]
