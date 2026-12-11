# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The built-in driver: it runs a workflow's steps in their order, in one process, with nothing to install.

A driver only orders the steps of ``steps.py``. This one goes through the blocks: a round's gate, the block's
plan, then passes over the block's jobs until every one has ended, then the block's booking. In a pass it looks
once at each job that runs, and starts each job that can start: one whose earlier jobs have ended, on a node no
job holds. Between two passes it sleeps. So one process watches every job, however long the jobs run.

The Snakemake rules in ``snakemake/`` are a second driver for the same steps and the same files, so a run started
by one can be carried on by the other.

A driver can be killed at any time. The jobs it started go on, and a driver started again finds every record:
a booked block is not run again, a planned block keeps its plan, and a started job is looked at, not launched.
"""

from __future__ import annotations

import fcntl
import sys
import time

from hyperloom.workflow import steps
from hyperloom.workflow.steps import Flow

#: Another driver holds the workdir.
EXIT_HELD = 4
#: The driver was given a number of passes, and has made them; jobs still run.
EXIT_PASSES = 5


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


def waits_for(doc: dict, job: dict) -> list[str]:
    """The jobs of its block that a job starts after (``steps.after``, from the plan itself)."""
    if job.get("of"):
        return [job["of"]]
    return [j["id"] for j in doc["jobs"] if j["kind"] == "prepare"] if job.get("after") == "prepare" else []


def one_pass(flow: Flow, k: int, state: dict, handles: dict, spawn_fn=None) -> bool:
    """One pass over block ``k``: a look at each job that runs, and a start for each that can start. ``handles``
    holds the launches this driver made, by job; a job an earlier driver started is looked at through its files.
    Whether every job of the block has ended."""
    spec, p = flow.spec, flow.planner
    doc = steps.read(steps.plan_file(flow, k))
    fresh: set[str] = set()  # started in this pass: looked at from the next one on, as every started job is
    for planned in doc["jobs"]:
        jid, out = planned["id"], steps.done_file(flow, planned["id"])
        if out.is_file() or jid in fresh:
            continue
        if not all(steps.done_file(flow, d).is_file() for d in waits_for(doc, planned)):
            continue
        job, before = dict(planned), dict(state)
        cannot = steps.ready(flow, doc, job, before)
        if cannot is not None:
            steps.write(out, cannot)
            continue
        jdir = p.job_dir(spec, job)
        jdir.mkdir(parents=True, exist_ok=True)
        started = jdir / "started.json"
        if not started.is_file():
            with steps.locked(jdir / "start.lock"):
                node = None if started.is_file() else steps.try_claim(flow, job, doc)
                if node is not None:
                    job["ran_on"] = node
                    handles[jid] = steps.launch(flow, job, before, node, spawn_fn)[1]
            continue  # looked at in the next pass
        got, rec, handle = steps.look(flow, job, steps.read(started), handles.get(jid), spawn_fn)
        if handle is not None:
            handles[jid] = handle
        if got is None:
            continue
        chained = steps.finish(flow, doc, job, before, rec, got, out, spawn_fn)
        handles.pop(jid, None)
        if chained is not None:
            handles[chained[0]] = chained[1]
            fresh.add(chained[0])
    return all(steps.done_file(flow, j["id"]).is_file() for j in doc["jobs"])


def run(flow: Flow, poll: float = 30.0, spawn_fn=None, max_loops: int | None = None) -> int:
    """Drive the workflow to its end, or to the point where it waits. 0: done. 2: a started block was changed.
    3: it waits for a go-ahead. 4: another driver holds the workdir. 5: ``max_loops`` passes were made, and jobs
    still run. ``spawn_fn(spec, node, command)`` starts a job and gives a handle with ``poll()``; the default runs
    the spec's launch line here."""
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
        booked = steps.latest_state(flow)[0]  # the run goes on after its last booked block
        if booked == 0 and not steps.state_before(flow, 0).is_file():
            steps.init(flow, steps.state_before(flow, 0))
        handles: dict[str, object] = {}
        loops = 0
        for k in range(booked, len(flow.blocks)):
            rnd = steps.gate_round(flow, k)
            if rnd and not steps.gate_file(flow, rnd).is_file():
                code = steps.gate(flow, rnd, steps.gate_file(flow, rnd))
                if code:
                    return code
            code = steps.plan(flow, k, steps.plan_file(flow, k))
            if code:
                return code
            state = steps.read(steps.state_before(flow, k))
            while not one_pass(flow, k, state, handles, spawn_fn):
                loops += 1
                if max_loops is not None and loops >= max_loops:
                    return EXIT_PASSES
                time.sleep(poll)
            code = steps.book(flow, k, steps.state_after(flow, k))
            if code:
                return code
    return 0


__all__ = ["EXIT_HELD", "EXIT_PASSES", "changed", "one_pass", "run", "waits_for"]
