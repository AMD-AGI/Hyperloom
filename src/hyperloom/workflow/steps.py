# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The steps of a workflow's run. A driver decides which step runs next; a step does the work.

A workflow is a list of blocks. A block's jobs are known only when the block before it has been booked, so a block
is three steps: plan its jobs from the state before it, run each job, book what the jobs left into the state after
it. Each step is a call here, and reads and writes files only:

    init    a new run's state                                 -> <workdir>/state0.json
    plan    the jobs of a block, from the state before it     -> <workdir>/blocks/<k>/plan.json
    a job   started on a node, looked at until its end        -> <workdir>/done/<job id>.json
    book    the block's results into the state after it       -> <workdir>/blocks/<k>/state_after.json
    status  how far the run is, and what runs now

A job is three calls, which the driver makes between its passes over a block: ``launch`` starts it, ``look`` says
whether it has ended, and ``finish`` writes down how.

Every decision about the work is a call into the workflow's planner (``planner.py``).

**A job is launched at most once, whatever the driver does.** A driver may run a step again when it did not see it
end (it was killed, or its host went down). So the records that decide are files no driver owns:

- ``blocks/<k>/plan.pinned.json``: a block's plan, written once. A second ``plan`` gives the same jobs, and refuses
  a block the spec changed since (exit 2).
- ``<job folder>/started.json``: written before the launch, under a lock. A driver that finds it launches
  nothing: it looks for the same ``rc`` file.
- ``nodes/<node>.claim``: which job holds a node, until that job's ``rc`` is there. It outlives the driver.

The job itself runs in a session of its own (``spawn``), so it outlives a killed driver too.

**The spec's key ``reattach`` is the runner's own** (a planner does not read it). With ``reattach: true`` the
spec's launch line finds its job by the job's id, so running it again starts nothing new (a queue's client, for
example). Then a launch line that ends with an error before its job left an ``rc`` is run again by the driver
that started it, on the same node and as the same launch, ``MAX_REATTACH`` times at most. Without the key such a
job is pending again and is launched anew, ``LAUNCH_TRIES`` times at most (:func:`launch_failed`). A driver
started later runs no launch line again, with the key or without: it looks for the job's ``rc`` until the job's
bound, so a job that died with its launch line is booked only then, unless a person writes its ``rc``.

**A job may hand itself over.** Where a node is held for a few hours only, a long job ends its part at the hand-off
time and leaves ``rc`` 75 (``HANDED_OVER``): it has not ended, and its command run again carries it on. The runner
books nothing for it, sets its launch record and its ``rc`` aside, and launches it again, on a node that is free
by then, ``MAX_HANDOVERS`` times at most. The job's bound counts from each launch. A flow whose spec says
``"handover": "stop"`` ends its run where a job hands itself over, and the job is launched again by the next run of
the flow: the limit is not for such a flow (:func:`most_handovers`).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

from hyperloom.workflow import planner as planners
from hyperloom_common.shared_storage import child_umask, make_shared_dirs, open_shared_append, write_shared_bytes

#: A started block is not what the spec says now.
EXIT_CHANGED = 2
#: No node is left for the jobs that wait: launches failed on every one.
EXIT_NO_NODE = 6
#: Launches of one job, and failed launches in a row on one node, before the runner gives up on it.
LAUNCH_TRIES = 3
#: Seconds a job stopped at its bound has to end after SIGTERM before the look that stopped it goes on.
STOP_GRACE_S = 30.0
#: What a look gives for a job that is pending again: its launch failed (``launch_failed``), or it handed itself
#: over (``handover``).
AGAIN = {"again": True}
#: The ``rc`` of a job that handed itself over at its hand-off time: it has not ended, and its command carries it on.
HANDED_OVER = 75
#: How often one job may hand itself over before the runner books it failed, where the runner launches it again in
#: the same run. A planner may give its own number (``MAX_HANDOVERS``).
MAX_HANDOVERS = 16
#: The ``rc`` a job is booked with once it handed itself over more often than that: it failed. A code of its own,
#: so that ``HANDED_OVER`` means one thing wherever it is read: not ended, and to be carried on.
HANDED_OVER_TOO_OFTEN = 76

#: A launch record without a pid and without a log this long after it was written: the launch itself was lost
#: (the step died between the record and the launch). The job is booked failed (rc 125), not waited for.
LAUNCH_GRACE_S = 120.0
#: How often a launch line that finds its job by id (``reattach: true``) is run again for one job.
MAX_REATTACH = 5
#: The bound of a job whose kind the planner gives none for, in hours: above a scheduler's usual limit of a day,
#: so that a job which fills such a limit is ended by it, and not by this bound.
DEFAULT_JOB_HOURS = 26.0
#: Seconds between two looks at a running job, for a driver that is told none.
POLL_S = 30.0
UTF8 = "utf-8"
#: A job's launch record, in its folder: written just before the launch, set aside when the job is pending again.
STARTED = "started.json"
#: How often a job's launch failed, and how often the job handed itself over, in its folder.
TRIES = "tries.json"
#: What a launched job printed, in its folder, when its launch line keeps it there: each launch writes it anew.
JOB_LOG = "job.log"
#: The lock of the nodes' folder, and the count of each node's failed launches in a row, both in that folder.
POOL_LOCK, FAILURES = "pool.lock", "failures.json"
#: What a planner's job may not name: a node to run on, a job it closes, or a kind of job it starts after. The
#: runner places no job and chains none, and a plan that asks for either is refused (:func:`plan`).
PLACED = ("node", "of", "after")


@dataclass(frozen=True)
class Flow:
    """One workflow: its spec as the planner loaded it, and the planner."""

    planner: ModuleType
    spec: dict

    @property
    def workdir(self) -> Path:
        return Path(self.spec["_workdir"])

    @property
    def blocks(self) -> list[dict]:
        """The spec's blocks."""
        return self.spec["_flow"]

    def constant(self, name: str):
        return planners.constant(self.planner, name)

    @property
    def failed_state(self) -> str:
        """The planner's word for the state of a job that did not end well."""
        return self.constant("FAILED")


class Looked(NamedTuple):
    """One look at a started job: what it left when it has ended (``AGAIN`` when it is pending again, ``None``
    while it runs), its launch record, and the handle of its launch."""

    got: dict | None
    rec: dict
    handle: object


class Launch(NamedTuple):
    """A started job's launch as a look finds it: its record, its handle (``None`` for a launch an earlier driver
    made) and its line's exit code (``None`` while the line runs, and for a launch without a handle)."""

    rec: dict
    handle: object
    code: int | None


class Ended(NamedTuple):
    """A job that has ended: its launch record, and what it left."""

    rec: dict
    got: dict


def nodes_dir(flow: Flow) -> Path:
    """The folder of the nodes: each node's claim while a job holds it, and the nodes' failed launches."""
    return flow.workdir / "nodes"


def pid_of(handle) -> int | None:
    """The process a launch's handle stands for, when it has one."""
    return getattr(handle, "pid", None)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------------------------------------- files
def load(path, planner: str | ModuleType | None = None) -> Flow:
    """The workflow the spec at ``path`` describes, read by its planner."""
    module = planner if isinstance(planner, ModuleType) else planners.load(planner)
    return flow_of(module, module.load_spec(path), path)


def flow_of(module: ModuleType, spec: dict, path="the spec") -> Flow:
    """The workflow of a spec its planner has loaded."""
    if "_workdir" not in spec or "_flow" not in spec:
        raise SystemExit(f"{path}: the runner needs a spec whose planner gives it a workdir and blocks")
    return Flow(planner=module, spec=spec)


def read(path) -> dict:
    return json.loads(Path(path).read_text(encoding=UTF8))


def write(path, doc: dict) -> None:
    """Write a record whole or not at all: a temporary file of its own (two writers never share one), then a
    rename. The record is the group's where its folder lies on shared storage (:func:`write_text`): the driver
    that carries a flow on may be another account of the group than the one that began it."""
    write_text(path, json.dumps(doc, indent=1) + "\n")


def write_text(path, text: str) -> None:
    """Write a file whole or not at all, with the folders above it that are missing: a record, and a file of a
    few words (a job's exit code, a node's claim, a note for a person). On shared storage the file is the group's
    to write whatever the umask, and so are the folders made for it
    (:func:`~hyperloom_common.shared_storage.write_shared_bytes`). Anywhere else the file is what the umask
    leaves of ``664`` and a folder what it leaves of ``775``: a plain create's under any umask that takes the
    others' write bit, and never the others' to write under one that leaves it."""
    path = Path(path)
    make_shared_dirs(path.parent)
    write_shared_bytes(path, text.encode(UTF8))


def make_dirs(path) -> Path:
    """Make a folder of the record, with the folders above it that are missing: the group's on shared storage
    (:func:`~hyperloom_common.shared_storage.make_shared_dirs`), and anywhere else what the umask leaves of
    ``775`` (:func:`write_text` says what that is beside a plain create)."""
    return make_shared_dirs(Path(path))


def appending(path):
    """A file opened for appending, made when it is missing with the folders above it: the group's on shared
    storage (:func:`~hyperloom_common.shared_storage.open_shared_append`), so the next account of the group
    opens it too. A lock's file, and a file a job is told words in."""
    return os.fdopen(open_shared_append(Path(path), make_parents=True), "a", encoding=UTF8)


@contextlib.contextmanager
def locked(path: Path):
    """A lock the kernel releases when its holder dies. It holds between processes of one host: the steps all run
    where the driver runs. Its file is the group's on shared storage, so the next account can take the lock too."""
    with appending(path) as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def state_before(flow: Flow, k: int) -> Path:
    return flow.workdir / ("state0.json" if k == 0 else f"blocks/{k - 1}/state_after.json")


def state_after(flow: Flow, k: int) -> Path:
    return flow.workdir / f"blocks/{k}/state_after.json"


def plan_file(flow: Flow, k: int) -> Path:
    return flow.workdir / f"blocks/{k}/plan.json"


def pinned(flow: Flow, k: int) -> Path:
    return flow.workdir / f"blocks/{k}/plan.pinned.json"


def done_file(flow: Flow, jid: str) -> Path:
    return flow.workdir / "done" / f"{jid}.json"


def lock_file(flow: Flow) -> Path:
    """The lock the one driver of a run holds, in the run's workdir."""
    return flow.workdir / "driver.lock"


def block_of(jid: str) -> int:
    return int(jid.split("-")[0][1:])  # "s2-explore" -> 2: a job's id starts with its block's number


# ------------------------------------------------------------------------------------------------- starting a job
def launch_line(spec: dict, node: str, command: str) -> str:
    tmpl = (spec.get("launch_by_node") or {}).get(node) or spec.get("launch") or "{command}"
    return tmpl.format(node=node, command=command)


def spawn(spec: dict, node: str, command: str):
    """Start a job on a node: the spec's launch line, in a session of its own, so it outlives this step. Where
    the flow's folder is shared storage the line is started under the umask that leaves what a job makes there
    the group's too (:func:`~hyperloom_common.shared_storage.child_umask`). That reaches a job the line runs on
    this machine and under the umask it was given: not one it starts elsewhere, or under a umask of its own."""
    return subprocess.Popen(
        ["bash", "-c", launch_line(spec, node, command)],
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        umask=child_umask(Path(spec["_workdir"])),
    )


def ours(pid: int, out: Path) -> bool:
    """Whether ``pid`` still runs this job's launch line (Linux: its command line names the job's folder)."""
    try:
        return str(out) in Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return False


def alive(rec: dict, handle=None) -> bool:
    """Whether a stopped job's processes still run: its launch line (the handle), then, once it was signalled, its
    process group. A launch line runs in a session of its own, and a child that ignores SIGTERM keeps the group
    after the launch line has ended."""
    if handle is not None and handle.poll() is None:
        return True
    pid, killpg = rec.get("pid"), getattr(os, "killpg", None)
    if not (pid and killpg and rec.get("signalled")):
        return False
    try:
        killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop(flow: Flow, job: dict, rec: dict, handle=None) -> dict:
    """Stop a job past its bound, with SIGTERM only: a job that is killed cannot give back what it holds, so a job
    is never sent SIGKILL. The signal goes to the job's process group, or to its handle's ``terminate`` for
    another kind of launch; never to a launch line that has already exited, whose process group id may be
    another's by then. A job an earlier driver started is signalled only while its process is still its launch
    line. Then it waits up to ``STOP_GRACE_S`` for the job's processes to end. The launch record, with what was
    done in words (``stopping``)."""
    out = flow.planner.job_dir(flow.spec, job)
    pid = pid_of(handle) or rec.get("pid")
    killpg = getattr(os, "killpg", None)
    did = "not stopped: no process of this driver"
    if handle is not None and handle.poll() is not None:
        did = f"not signalled: its launch line had already exited ({handle.poll()})"
    elif pid and killpg and (handle is not None or ours(pid, out)):
        try:
            killpg(pid, signal.SIGTERM)
            rec = {**rec, "pid": pid, "signalled": True}
            did = f"SIGTERM to process group {pid}"
        except (ProcessLookupError, PermissionError) as exc:
            did = f"process group {pid}: {exc}"
    elif handle is not None and hasattr(handle, "terminate"):
        handle.terminate()
        did = "terminated"
    rec = {**rec, "stopping": did}
    end = time.monotonic() + STOP_GRACE_S
    while alive(rec, handle) and time.monotonic() < end:
        time.sleep(0.2)
    return rec


def past_bound(flow: Flow, job: dict, rec: dict, handle, hours) -> Looked:
    """A job past its bound: stopped once (``stop``), then booked failed (rc 124) when its processes are gone.
    While they still run, it stays running and keeps its node, so that no other job starts there; each look looks
    again, and the log says once why the node is held."""
    jdir = flow.planner.job_dir(flow.spec, job)
    started = jdir / STARTED
    if not rec.get("stopping"):
        rec = stop(flow, job, rec, handle)
        write(started, rec)
    if alive(rec, handle):
        if not rec.get("held"):
            rec = {**rec, "held": True}
            write(started, rec)
            event(
                flow,
                block_of(job["id"]),
                f"{job['id']}: still running after {rec['stopping']}; {rec['node']} "
                "stays held until its processes end (a job is never sent SIGKILL: a person stops them)",
            )
        return Looked(None, rec, handle)
    if not (jdir / "rc").exists():
        write_text(jdir / "rc", "124\n")
    return Looked({"rc": 124, "why": f"over its bound of {hours} h ({rec['stopping']})"}, rec, handle)


def failures(flow: Flow) -> dict:
    """Each node's count of failed launches in a row. A node at ``LAUNCH_TRIES`` is out: it gets no job until a
    driver is run again (``resumed``). A launch that worked sets its node's count back to 0."""
    f = nodes_dir(flow) / FAILURES
    return read(f) if f.is_file() else {}


def out_nodes(flow: Flow) -> list[str]:
    fails = failures(flow)
    return [n for n in flow.spec["nodes"] if fails.get(n, 0) >= LAUNCH_TRIES]


def tries(flow: Flow, job: dict) -> dict:
    """How often a job's launch failed, and on which nodes (``launches_failed``, ``failed_on``), how often it handed
    itself over (``handed_over``) and how often it was cut with its driver (``cut``); empty when never."""
    f = flow.planner.job_dir(flow.spec, job) / TRIES
    return read(f) if f.is_file() else {}


def events_file(flow: Flow, k: int) -> Path:
    return flow.workdir / f"blocks/{k}/events.json"


def events(flow: Flow, k: int) -> list[str]:
    """What happened to block ``k``'s jobs and nodes while it ran, as lines for the state's log."""
    f = events_file(flow, k)
    return read(f)["lines"] if f.is_file() else []


def event(flow: Flow, k: int, text: str) -> None:
    with locked(nodes_dir(flow) / POOL_LOCK):
        write(events_file(flow, k), {"lines": [*events(flow, k), f"{now()} {text}"]})
    print(text, file=sys.stderr)


def resumed(flow: Flow, k: int) -> None:
    """A new run of a driver gives every node its launches again: the counts of failed launches were of the last
    run (an outage, a node since fixed), and kept, they would leave a healthy resume with no node."""
    with locked(nodes_dir(flow) / POOL_LOCK):
        out = sorted(n for n, count in failures(flow).items() if count)
        if out:
            write(nodes_dir(flow) / FAILURES, {})
    if out:
        event(
            flow,
            k,
            f"a new run of the driver: {', '.join(out)} get jobs again (their failed launches were of the last run)",
        )


def stranded(flow: Flow, k: int) -> str | None:
    """Why block ``k`` cannot go on: every node is out, jobs wait for one, and no job runs. ``None`` while it can."""
    spec, p = flow.spec, flow.planner
    if len(out_nodes(flow)) < len(spec["nodes"]):
        return None
    waiting = 0
    for j in read(pinned(flow, k))["jobs"]:
        if done_file(flow, j["id"]).is_file():
            continue
        if (p.job_dir(spec, j) / STARTED).is_file():
            return None  # it runs: the block ends with why only once nothing does
        waiting += 1
    if not waiting:
        return None
    return (
        f"no node is left: {LAUNCH_TRIES} launches in a row failed on each of {', '.join(spec['nodes'])}, and "
        f"{waiting} job(s) wait. Fix the launch (the node, ssh), then run the driver again: it gives every node its "
        "launches again"
    )


def plan_of(flow: Flow, k: int) -> dict:
    """Block ``k``'s pinned plan."""
    return read(pinned(flow, k))


def holder(claim: Path) -> str:
    """The job a node's claim names, by the job's id. A claim holds that id. One written before claims did holds the
    job's folder, whose last part is the id, and is read as the same job's: by its id a job is the same job from
    wherever the flow's folder is reached, and by its folder it was another once the folder had another path."""
    return Path(claim.read_text(encoding=UTF8).strip()).name


def try_claim(flow: Flow, job: dict) -> str | None:
    """A free node for the job, held by a file until the job has ended: the node the job holds or could take now,
    else ``None``. A claim names its job by the job's id (:func:`holder`), so a run that reaches the flow's folder
    by another path than the run before it (a folder renamed or moved, storage mounted elsewhere) finds each node
    held by the job that held it.

    A node is not free again when its job's ``rc`` is there: it is free when the job has been finished
    (``finish``), which gives the node back to the pool and books the job. A claim whose job is booked (its
    ``done`` file is there) is taken over.

    A node that is out is not taken. Nor is one where this job's launch failed, while another node that could run
    it has not failed it: the job waits for that one."""
    spec = flow.spec
    pool, me = nodes_dir(flow), job["id"]
    failed_on = tries(flow, job).get("failed_on") or []

    with locked(pool / POOL_LOCK):
        fails = failures(flow)
        usable = [n for n in spec["nodes"] if fails.get(n, 0) < LAUNCH_TRIES]
        avoid = set(failed_on) if any(n not in failed_on for n in usable) else set()
        held = {}
        for n in spec["nodes"]:
            f = pool / f"{n}.claim"
            if not f.is_file():
                continue
            who = holder(f)
            if who != me and done_file(flow, who).is_file():
                f.unlink()
            else:
                held[n] = who
        mine = [n for n, who in held.items() if who == me]
        if mine:
            return mine[0] if mine[0] in usable else None
        for n in usable:
            if n not in held and n not in avoid:
                write_text(pool / f"{n}.claim", me)
                return n
    return None


def release(flow: Flow, node: str, me: str) -> None:
    """Give ``node`` back to the pool when the job ``me`` (its id) holds it."""
    pool = nodes_dir(flow)
    with locked(pool / POOL_LOCK):
        f = pool / f"{node}.claim"
        if f.is_file() and holder(f) == me:
            f.unlink()


def launch(flow: Flow, job: dict, state: dict, spawn_fn=None) -> tuple[dict, object]:
    """Launch a job on the node it holds (its ``ran_on``): its launch record first, then the launch, so that a step
    that dies between the two never launches it again. The record, and the handle of the launch (``spawn_fn(spec,
    node, command)`` gives it; the default runs the spec's launch line here). The caller holds the job's start
    lock."""
    spec, p = flow.spec, flow.planner
    node = job["ran_on"]
    started = p.job_dir(spec, job) / STARTED
    p.note_file(spec, job)
    rec = {
        "id": job["id"],
        "node": node,
        "started": now(),
        "started_s": time.time(),
        "command": p.command_of(spec, state, job),
    }
    write(started, rec)  # before the launch: a job is never launched twice
    handle = (spawn_fn or spawn)(spec, node, rec["command"])
    pid = pid_of(handle)
    if pid is not None:
        rec = {**rec, "pid": pid}
        write(started, rec)
    if getattr(handle, "awaited", False):  # it runs in this driver's own process, and is cut when the driver ends
        rec = {**rec, "awaited": True}
        write(started, rec)
    return rec, handle


# ------------------------------------------------------------------------------------------------- steps
def init(flow: Flow, out) -> int:
    write(out, flow.planner.new_state(flow.spec))
    return 0


def _unplaced(block: dict, jobs: list[dict]) -> list[dict]:
    """The jobs a planner gave for ``block``, refused when one names a node or another job (:data:`PLACED`). The
    runner would start such a job as any other, in the plan's order on a free node, and say nothing of it."""
    for job in jobs:
        named = [key for key in PLACED if job.get(key)]
        if named:
            raise SystemExit(
                f"block {block['id']}: the job {job.get('id')} names {', '.join(named)}. This runner places no job "
                "on a node and starts none after another job: each job of a block starts on a free node, in the "
                "plan's order"
            )
    return jobs


def plan(flow: Flow, k: int, out) -> int:
    spec, p = flow.spec, flow.planner
    b = flow.blocks[k]
    pin, digest = pinned(flow, k), p.block_hash(b)
    if pin.is_file():
        doc = read(pin)
        if doc["hash"] != digest:
            print(
                f"block {b['id']} (number {k + 1}) has started, and the spec changed it: put it back as it was, or "
                "start a new workdir",
                file=sys.stderr,
            )
            return EXIT_CHANGED
    else:
        state = read(state_before(flow, k))
        state["step"] = k
        had = len(state["log"])
        jobs = [] if state.get("ended_early") else _unplaced(b, p.plan_block(spec, state, k))
        doc = {
            "block": b["id"],
            "kind": b["block"],
            "hash": digest,
            "planned": now(),
            "jobs": jobs,
            "log": state["log"][had:],
        }
        write(pin, doc)
    write(out, doc)
    return 0


def launch_failed(flow: Flow, job: dict, rec: dict, code: int) -> dict:
    """A launch line that exited non-zero before the job wrote its ``rc``: nothing ran, so nothing was measured.
    The job is pending again (``AGAIN``), up to ``LAUNCH_TRIES`` launches; then it is booked failed, with no
    ``rc`` of its own, which teaches the planner nothing. Its node's count of failed launches in a row grows, and
    at ``LAUNCH_TRIES`` the node is out."""
    spec, node, k = flow.spec, rec["node"], block_of(job["id"])
    jdir = flow.planner.job_dir(spec, job)
    with locked(nodes_dir(flow) / POOL_LOCK):
        fails = failures(flow)
        fails[node] = fails.get(node, 0) + 1
        write(nodes_dir(flow) / FAILURES, fails)
    if fails[node] == LAUNCH_TRIES:
        event(
            flow,
            k,
            f"{node}: {LAUNCH_TRIES} launches in a row failed on it; it gets no job until the driver is run again",
        )
    had = tries(flow, job)
    count = int(had.get("launches_failed", 0)) + 1
    write(jdir / TRIES, {"launches_failed": count, "failed_on": [*(had.get("failed_on") or []), node]})
    if count >= LAUNCH_TRIES:
        return {"rc": code, "why": f"the launch line failed {count} times before the job wrote its rc"}
    os.replace(jdir / STARTED, jdir / f"launch-{count}.json")  # its launch record is set aside
    release(flow, node, job["id"])
    event(flow, k, f"{job['id']}: the launch on {node} failed (exit {code}); the job is pending again")
    return AGAIN


def handed_over(jdir: Path) -> bool:
    """Whether the job's ``rc`` says it handed itself over (``HANDED_OVER``)."""
    try:
        return (jdir / "rc").read_text(encoding=UTF8).strip() == str(HANDED_OVER)
    except OSError:
        return False


def most_handovers(flow: Flow) -> float:
    """How often one job of ``flow`` may hand itself over before it is booked failed: the planner's own number
    (``MAX_HANDOVERS``), else the runner's. The limit is for a job the runner launches again itself, in the same
    run: one that handed itself over for ever would never let that run end. A flow whose spec says
    ``"handover": "stop"`` ends its run at a hand-over, and what starts the next run decides how often there is
    one, so such a flow has no limit: a session of many legs may be one job of it."""
    if flow.spec.get("handover") == "stop":
        return math.inf
    return getattr(flow.planner, "MAX_HANDOVERS", MAX_HANDOVERS)


def handover(flow: Flow, job: dict, rec: dict) -> dict:
    """A job that handed itself over: it has not ended, so nothing is booked. Its launch record, its ``rc`` and
    what it printed are set aside, its node goes back to the pool, and it is pending again (``AGAIN``): its next
    launch carries it on. Past the flow's limit (:func:`most_handovers`) it is booked failed instead, with why and
    with a code of its own (``HANDED_OVER_TOO_OFTEN``), which its folder's ``rc`` says too: a job that is booked has
    ended."""
    spec, node, k = flow.spec, rec["node"], block_of(job["id"])
    jdir = flow.planner.job_dir(spec, job)
    had = tries(flow, job)
    count = int(had.get("handed_over", 0)) + 1
    write(jdir / TRIES, {**had, "handed_over": count, "handed_over_on": [*(had.get("handed_over_on") or []), node]})
    most = most_handovers(flow)
    if count > most:
        write_text(jdir / "rc", f"{HANDED_OVER_TOO_OFTEN}\n")
        return {"rc": HANDED_OVER_TOO_OFTEN, "why": f"it handed itself over {count} times, and {most} is the most"}
    os.replace(jdir / STARTED, jdir / f"handover-{count}.json")  # that launch's record is set aside
    os.replace(jdir / "rc", jdir / f"handover-{count}.rc")
    if (jdir / JOB_LOG).is_file():  # the next launch writes its log anew: this launch's is kept beside its record
        os.replace(jdir / JOB_LOG, jdir / f"handover-{count}.log")
    release(flow, node, job["id"])
    event(flow, k, f"{job['id']}: handed over on {node} (exit {HANDED_OVER}), not ended; its next launch carries it on")
    return AGAIN


def cut(flow: Flow, k: int) -> None:
    """Before a driver's first pass over block ``k``: a job that ran in an earlier driver's own process (its launch
    record says ``awaited``) and left no ``rc`` was cut when that driver ended. It has not ended, so nothing is
    booked: its launch record is set aside, its node goes back to the pool, and it is pending again."""
    if k >= len(flow.blocks) or not pinned(flow, k).is_file():
        return
    for job in plan_of(flow, k)["jobs"]:
        jdir = flow.planner.job_dir(flow.spec, job)
        if done_file(flow, job["id"]).is_file() or not (jdir / STARTED).is_file() or (jdir / "rc").is_file():
            continue
        rec = read(jdir / STARTED)
        if not rec.get("awaited"):
            continue
        had = tries(flow, job)
        count = int(had.get("cut", 0)) + 1
        write(jdir / TRIES, {**had, "cut": count})
        os.replace(jdir / STARTED, jdir / f"cut-{count}.json")  # that launch's record is set aside
        release(flow, rec["node"], job["id"])
        event(flow, k, f"{job['id']}: cut with the driver that awaited it, not ended; its next launch carries it on")


def good_launch(flow: Flow, node: str) -> None:
    """A launch that worked (its line exited 0, or the job wrote its ``rc``) ends its node's row of failed ones."""
    if failures(flow).get(node):
        with locked(nodes_dir(flow) / POOL_LOCK):
            write(nodes_dir(flow) / FAILURES, {**failures(flow), node: 0})


def look(flow: Flow, job: dict, rec: dict, handle, spawn_fn=None) -> Looked:
    """One look at a started job. What it left when it has ended (its ``rc`` is there, or this look ended it: a
    launch that failed for the last time, a launch that was lost, a job past its bound); ``AGAIN`` when its launch
    failed or it handed itself over, and it is pending again; else ``None``. With the launch record and the
    launch's handle, which a launch line run again (``reattach``) changes."""
    spec, p = flow.spec, flow.planner
    jdir = p.job_dir(spec, job)
    if (jdir / "rc").is_file():
        good_launch(flow, rec["node"])
        if handed_over(jdir):  # not ended: pending again, and its next launch carries it on
            got = handover(flow, job, rec)
            return Looked(got, rec, None if got is AGAIN else handle)
        return Looked(p.collect(spec, job), rec, handle)
    code = handle.poll() if handle is not None else None
    if code == 0:
        good_launch(flow, rec["node"])
    if (jdir / "rc").is_file():  # it ended while this look was made: the next look reads what it left
        if code in (None, 0) or handed_over(jdir):  # a hand-over's launch line may end with the job's 75
            return Looked(None, rec, handle)
        # its launch line failed, and the job itself had ended: no retry
        return Looked(p.collect(spec, job), rec, handle)
    return _without_rc(flow, job, Launch(rec, handle, code), spawn_fn)


def _without_rc(flow: Flow, job: dict, launch: Launch, spawn_fn=None) -> Looked:
    """The rest of a look, for a job that has left no ``rc``: its launch line is run again, or its launch failed,
    or was lost, or the job is past its bound; else it runs."""
    spec = flow.spec
    rec, handle, code = launch
    jdir = flow.planner.job_dir(spec, job)
    started = jdir / STARTED
    age = time.time() - rec["started_s"]
    hours = {**flow.constant("JOB_HOURS"), **((spec.get("measure") or {}).get("job_hours") or {})}
    bound = hours.get(job["kind"], DEFAULT_JOB_HOURS)
    if rec.get("stopping"):  # it was stopped at its bound, and its processes had not ended at the last look
        return past_bound(flow, job, rec, handle, bound)
    if code not in (None, 0) and spec.get("reattach") and int(rec.get("reattached", 0)) < MAX_REATTACH:
        # The spec says its launch line finds its job by the job's id: the line is run again on the same node,
        # and the job itself was not touched.
        handle = (spawn_fn or spawn)(spec, rec["node"], rec["command"])
        rec = {**rec, "pid": pid_of(handle), "reattached": int(rec.get("reattached", 0)) + 1}
        write(started, rec)
        return Looked(None, rec, handle)
    if code not in (None, 0):
        return Looked(launch_failed(flow, job, rec, code), rec, None)
    # A job this look ends itself has no result of its own: `book` then counts nothing of it, and the planner
    # learns nothing from it.
    if "pid" not in rec and handle is None and age > LAUNCH_GRACE_S and not (jdir / JOB_LOG).exists():
        if not (jdir / "rc").exists():
            write_text(jdir / "rc", "125\n")
        return Looked({"rc": 125, "why": "the launch was lost: a launch record, and no job"}, rec, handle)
    if age > 3600 * float(bound):
        return past_bound(flow, job, rec, handle, bound)
    return Looked(None, rec, handle)


def finish(flow: Flow, job: dict, ended: Ended) -> None:
    """Give an ended job's node back to the pool, and book what the job left as its ``done`` file."""
    rec, got = ended
    release(flow, rec["node"], job["id"])
    write(
        done_file(flow, job["id"]),
        {
            **job,
            **tries(flow, job),
            "state": flow.constant("ENDED") if got.get("rc", 1) == 0 else flow.failed_state,
            "ran_on": rec["node"],
            "started": rec["started"],
            "started_s": rec["started_s"],
            "command": rec["command"],
            "pid": rec.get("pid"),
            "result": got,
        },
    )


def book(flow: Flow, k: int, out) -> int:
    spec, p = flow.spec, flow.planner
    b = flow.blocks[k]
    doc = read(pinned(flow, k))
    state = read(state_before(flow, k))  # always from the state before: a booking run again counts once
    state["step"] = k
    if state.get("ended_early"):  # the run ended at an earlier block: this one had no job, and adds nothing
        state["step"] = k + 1
        write(out, state)
        return 0
    state["log"] += doc["log"] + [f"{doc['planned']} {b['id']}: {len(doc['jobs'])} job(s)"] + events(flow, k)
    state["launch_failures"] = failures(flow)
    state["flow"] = [{"id": x["id"], "hash": p.block_hash(x)} for x in flow.blocks]  # each block as the run found it
    for planned in doc["jobs"]:
        done = read(done_file(flow, planned["id"]))
        got = done.pop("result")
        state["jobs"].append(done)
        p.book(spec, state, done, got)  # its state, its end, its reading
    why = p.accept_merge(spec, state, k) if b["block"] == "merge" else ""  # a block is a merge when its kind says so
    if why:
        state["log"].append(f"{now()} {why}")
    p.learn(spec, state, k, b["id"], b["block"])
    p.write_lists(spec, state)
    p.notes(spec, state, k, why, b["id"])
    st = p.status(spec, state)
    state["log"].append(f"{now()} {b['id']} done: {st['booked']}/{st['of']} booked")
    until = flow.constant("UNTIL")
    if spec.get("until", until[0]) == until[0] and st["booked"] == st["of"]:
        state["ended_early"] = b["id"]
    state["step"] = k + 1
    write(out, state)
    return 0


def latest_state(flow: Flow) -> tuple[int, dict]:
    """The state after the last booked block, and how many blocks are booked."""
    for k in range(len(flow.blocks), -1, -1):
        if state_before(flow, k).is_file():
            return k, read(state_before(flow, k))
    return 0, flow.planner.new_state(flow.spec)


def status(flow: Flow, as_json: bool = False) -> int:
    spec, p = flow.spec, flow.planner
    k, state = latest_state(flow)
    state["step"] = k
    if as_json:
        print(json.dumps({"status": p.status(spec, state), "state": state}, indent=1))
        return 0
    print(p.render(p.status(spec, state), spec.get("name", "")))
    if k < len(flow.blocks) and pinned(flow, k).is_file():
        jobs = read(pinned(flow, k))["jobs"]
        done = [j for j in jobs if done_file(flow, j["id"]).is_file()]
        running = [
            j for j in jobs if (p.job_dir(spec, j) / STARTED).is_file() and not (p.job_dir(spec, j) / "rc").is_file()
        ]
        print(f"\nBlock {flow.blocks[k]['id']}: {len(done)}/{len(jobs)} jobs booked, {len(running)} running")
        for j in running:
            rec = read(p.job_dir(spec, j) / STARTED)
            print(f"- {j['id']} on {rec['node']} since {rec['started']}")
    return 0
