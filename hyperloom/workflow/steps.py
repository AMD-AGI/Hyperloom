# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The steps of a workflow's run. A driver decides which step runs next; a step does the work.

A workflow is a list of blocks. A block's jobs are known only when the block before it has been booked, so a block
is three steps: plan its jobs from the state before it, run each job, book what the jobs left into the state after
it. Each step is one call here, and reads and writes files only:

    init    a new run's state                                 -> <workdir>/state0.json
    gate    a person's go-ahead before a round                -> <workdir>/gates/round<r>.passed   (exit 3: waiting)
    plan    the jobs of a block, from the state before it     -> <workdir>/blocks/<k>/plan.json
    job     start one job on a node, wait for its end         -> <workdir>/done/<job id>.json
    book    the block's results into the state after it       -> <workdir>/blocks/<k>/state_after.json
    status  how far the run is, and what runs now

Every decision about the work is a call into the workflow's planner (``planner.py``).

**A job is launched at most once, whatever the driver does.** A driver may run a step again when it did not see it
end (it was killed, or its host went down), and may remove that step's output first. So the records that decide
are files no driver owns:

- ``blocks/<k>/plan.pinned.json``: a block's plan, written once. A second ``plan`` gives the same jobs, and refuses
  a block the spec changed since (exit 2).
- ``<job folder>/started.json``: written before the launch, under a lock. A second ``job`` for the same job
  launches nothing: it waits for the same ``rc`` file.
- ``nodes/<node>.claim``: which job holds a node, until that job's ``rc`` is there. It outlives the driver.

The job itself runs in a session of its own (``spawn``), so it outlives a killed driver too.

**Two keys of the spec are the runner's own** (a planner does not read them):

- ``go_ahead: true``: the first block of each later round waits for a person. The run stops (exit 3) and says
  which file to write; started again with the file there, it goes on, and the state's log keeps what the file
  said.
- ``reattach: true``: the spec's launch line finds its job by the job's id, so running it again starts nothing new
  (a queue's client, for example). Then a launch process that died without an ``rc`` is run again, by this step or
  by a driver started later, a few times at most. Without the key such a job is booked failed.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

from hyperloom.workflow import planner as planners

EXIT_CHANGED, EXIT_WAITING = 2, 3
#: A launch record without a pid and without a log this long after it was written: the launch itself was lost
#: (the step died between the record and the launch). The job is booked failed (rc 125), not waited for.
LAUNCH_GRACE_S = 120.0
#: How often a launch line that finds its job by id (``reattach: true``) is run again for one job.
MAX_REATTACH = 5
#: The bound of a job whose kind the planner gives none for, in hours.
DEFAULT_JOB_HOURS = 26.0


@dataclass(frozen=True)
class Flow:
    """One workflow: its spec as the planner loaded it, and the planner."""

    planner: ModuleType
    spec: dict

    @property
    def workdir(self) -> Path:
        return Path(self.spec["_workdir"])

    @property
    def fixed(self) -> bool:
        """Whether the spec names no blocks of its own, and the planner's fixed list of steps is run."""
        return "_flow" not in self.spec

    @property
    def blocks(self) -> list[dict]:
        """The spec's blocks; for a spec without any, the planner's fixed steps as blocks (its last name is the
        end, and no block)."""
        if not self.fixed:
            return self.spec["_flow"]
        rounds = getattr(self.planner, "ROUND", {})
        return [{"id": name, "block": name, "round": rounds.get(name, 0)} for name in self.planner.steps(self.spec)[:-1]]

    def constant(self, name: str):
        return planners.constant(self.planner, name)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------------------------------------- files
def load(path, planner: str | ModuleType | None = None) -> Flow:
    """The workflow the spec at ``path`` describes, read by its planner."""
    module = planner if isinstance(planner, ModuleType) else planners.load(planner)
    return flow_of(module, module.load_spec(path), path)


def flow_of(module: ModuleType, spec: dict, path="the spec") -> Flow:
    """The workflow of a spec its planner has loaded. A spec without blocks of its own runs the planner's fixed
    steps, when the planner has any (``steps``, ``plan``); a run that began under one list of steps goes on under
    it (the planner's ``check_steps``)."""
    fixed_steps = callable(getattr(module, "steps", None)) and callable(getattr(module, "plan", None))
    if "_workdir" not in spec or ("_flow" not in spec and not fixed_steps):
        raise SystemExit(f"{path}: the runner needs a spec whose planner gives it blocks and a workdir (a `flow:`)")
    flow = Flow(planner=module, spec=spec)
    if flow.fixed and callable(getattr(module, "check_steps", None)) and state_before(flow, 0).is_file():
        try:
            module.check_steps(spec, latest_state(flow)[1])
        except ValueError as exc:
            raise SystemExit(f"{path}: {exc}") from exc
    return flow


def read(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, doc: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def locked(path: Path):
    """A lock the kernel releases when its holder dies. It holds between processes of one host: the steps all run
    where the driver runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def settle(flow: Flow, out: Path) -> None:
    """Do not end a step before the clock has passed the time of every file a later step can take as input. A
    driver that compares file times (Snakemake) stamps a step's output with the time it is when the step ends, and
    ends the run when that is older than an input. A clock that steps back does that to a quick step. The wait is
    the step back, ten seconds at most."""
    w, out, newest = flow.workdir, out.resolve(), 0.0
    for pattern in ("state0.json", "blocks/*/plan.json", "blocks/*/state_after.json", "gates/*", "done/*.json"):
        for p in w.glob(pattern):
            with contextlib.suppress(OSError):
                if p.resolve() != out:
                    newest = max(newest, p.stat().st_mtime)
    until = time.time() + 10.0
    while time.time() <= newest + 0.05 and time.time() < until:
        time.sleep(0.05)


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


def gate_file(flow: Flow, rnd: int) -> Path:
    return flow.workdir / "gates" / f"round{rnd}.passed"


def block_of(jid: str) -> int:
    return int(jid.split("-")[0][1:])  # "s2-sweep-004-c8" -> 2: a job's id starts with its block's number


def gate_round(flow: Flow, k: int):
    """The round whose go-ahead block ``k`` waits for: it is the first block of a later round, and the spec asks."""
    blocks = flow.blocks
    if not flow.spec.get("go_ahead") or k == 0 or blocks[k]["round"] == blocks[k - 1]["round"]:
        return None
    return blocks[k]["round"]


def first_block(flow: Flow, rnd: int) -> int:
    return next(k for k in range(len(flow.blocks)) if gate_round(flow, k) == rnd)


def after(plan_path, jid: str) -> list[str]:
    """The jobs of the block that ``jid`` starts after: the jobs that wait for a ``prepare`` after it, and a job
    that closes another (``of``) after that one."""
    jobs = read(plan_path)["jobs"]
    job = next(j for j in jobs if j["id"] == jid)
    if job.get("of"):
        return [job["of"]]
    return [j["id"] for j in jobs if j["kind"] == "prepare"] if job.get("after") == "prepare" else []


# ------------------------------------------------------------------------------------------------- starting a job
def launch_line(spec: dict, node: str, command: str) -> str:
    tmpl = (spec.get("launch_by_node") or {}).get(node) or spec.get("launch") or "{command}"
    return tmpl.format(node=node, command=command)


def spawn(spec: dict, node: str, command: str):
    """Start a job on a node: the spec's launch line, in a session of its own, so it outlives this step."""
    return subprocess.Popen(
        ["bash", "-c", launch_line(spec, node, command)], stdin=subprocess.DEVNULL, start_new_session=True
    )


def ours(pid: int, out: Path) -> bool:
    """Whether ``pid`` still runs this job's launch line (Linux: its command line names the job's folder)."""
    try:
        return str(out) in Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return False


def stop(flow: Flow, job: dict, handle=None) -> str:
    """Stop a job past its bound: its launch line's process group, when that process is still this job's; then its
    ``rc`` (124) is written. What was done, in words."""
    out = flow.planner.job_dir(flow.spec, job)
    pid = getattr(handle, "pid", None) or job.get("pid")
    did = "not stopped: no process of this step"
    if pid and (handle is not None or ours(pid, out)):
        try:
            os.killpg(pid, signal.SIGTERM)
            did = f"process group {pid} stopped"
        except (ProcessLookupError, PermissionError) as exc:
            did = f"process group {pid}: {exc}"
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "rc").exists():
        (out / "rc").write_text("124\n")
    return did


def claim(flow: Flow, job: dict, poll: float, plan: dict) -> str:
    """A free node for the job (its own when the plan or the job it closes fixed one), held by a file until the
    job has ended. A claim names its job by the job's folder.

    A claim whose job has ended is taken over: its step died before the release. A job that another job closes is
    the exception: its node is not free when its ``rc`` is there, since its step hands the node to the closing job
    (``chain``). Its claim is taken over only when its step has finished (its ``done`` file is there)."""
    while True:
        node = try_claim(flow, job, plan)
        if node is not None:
            return node
        time.sleep(poll)


def try_claim(flow: Flow, job: dict, plan: dict) -> str | None:
    """One try of ``claim``: the node the job holds or could take now, else ``None``."""
    spec = flow.spec
    pool, me = flow.workdir / "nodes", str(flow.planner.job_dir(spec, job))
    want = [job["node"]] if job.get("node") else list(spec["nodes"])

    def ended(who: str) -> bool:
        name = Path(who).name
        if any(j.get("of") == name for j in plan["jobs"]):
            return done_file(flow, name).is_file()
        return (Path(who) / "rc").is_file()

    with locked(pool / "pool.lock"):
        held = {}
        for n in spec["nodes"]:
            f = pool / f"{n}.claim"
            if not f.is_file():
                continue
            who = f.read_text().strip()
            if who != me and ended(who):
                f.unlink()
            else:
                held[n] = who
        mine = [n for n, who in held.items() if who == me]
        if mine:
            return mine[0]
        for n in want:
            if n not in held:
                (pool / f"{n}.claim").write_text(me)
                return n
    return None


def release(flow: Flow, node: str, me: str) -> None:
    pool = flow.workdir / "nodes"
    with locked(pool / "pool.lock"):
        f = pool / f"{node}.claim"
        if f.is_file() and f.read_text().strip() == me:
            f.unlink()


def launch(flow: Flow, job: dict, state: dict, node: str, spawn_fn=None, note: bool = True) -> tuple[dict, object]:
    """Launch a job on the node it holds: its launch record first, then the launch, so that a step that dies
    between the two never launches it again. The record, and the handle of the launch (``spawn_fn(spec, node,
    command)`` gives it; the default runs the spec's launch line here). The caller holds the job's start lock."""
    spec, p = flow.spec, flow.planner
    started = p.job_dir(spec, job) / "started.json"
    if note:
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
    pid = getattr(handle, "pid", None)
    if pid is not None:
        rec = {**rec, "pid": pid}
        write(started, rec)
    return rec, handle


def chain(flow: Flow, state: dict, closing: dict, node: str, holder: str, spawn_fn=None):
    """Start the job that closes another on that job's node, before the node goes back to the pool. A closing job
    works on what its job left on the node (a reading of the tree a campaign kept there, say): another job that
    took the node first would change it. So the first job's step hands its claim to the closing job and starts it;
    the closing job's own step then finds it started, and only waits for it. The handle of its launch, or ``None``
    when it had been started before."""
    jdir = flow.planner.job_dir(flow.spec, closing)
    jdir.mkdir(parents=True, exist_ok=True)
    job = {**closing, "node": node, "ran_on": node}
    with locked(jdir / "start.lock"):
        if (jdir / "started.json").is_file():  # this step ran before: the closing job has its node, or had it
            release(flow, node, holder)
            return None
        pool = flow.workdir / "nodes"
        with locked(pool / "pool.lock"):
            (pool / f"{node}.claim").write_text(str(jdir))
        return launch(flow, job, state, node, spawn_fn, note=False)[1]


# ------------------------------------------------------------------------------------------------- steps
def init(flow: Flow, out) -> int:
    write(out, flow.planner.new_state(flow.spec))
    return 0


def gate(flow: Flow, rnd: int, out) -> int:
    w = flow.workdir
    go, waiting = w / "go" / f"round{rnd}", w / "WAITING"
    if go.is_file():
        write(out, {"round": rnd, "go": go.read_text(encoding="utf-8").strip(), "seen": now()})
        waiting.unlink(missing_ok=True)
        return 0
    st = flow.planner.status(flow.spec, read(state_before(flow, first_block(flow, rnd))))
    msg = (
        f"Round {rnd} waits for a go-ahead. {st['beaten_or_on_par']}/{st['of']} beaten or on par so far.\n"
        f"To go on: write {go} (who, and a word why), then run the flow again.\n"
    )
    waiting.parent.mkdir(parents=True, exist_ok=True)
    waiting.write_text(msg, encoding="utf-8")
    print(msg, file=sys.stderr)
    return EXIT_WAITING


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
        rnd = gate_round(flow, k)
        if rnd:
            passed = read(gate_file(flow, rnd))
            state["log"].append(f"{now()} round {rnd}: go-ahead: {passed['go']}")
        if state.get("ended_early"):
            jobs = []
        else:
            jobs = p.plan(spec, state, k) if flow.fixed else p.plan_block(spec, state, k)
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


def ready(flow: Flow, doc: dict, job: dict, state: dict) -> dict | None:
    """Whether a job whose earlier jobs have ended can start. It can: ``None``, and ``job`` and ``state`` now hold
    what its command needs (the node of the job it closes, a merge's candidate tree). It cannot: what it is booked
    as, failed, without a launch."""
    ended_well, failed_state = flow.constant("ENDED"), flow.constant("FAILED")

    def failed(why: str) -> dict:
        return {**job, "state": failed_state, "ended": now(), "result": {"rc": 1, "why": why}}

    if job.get("of"):  # a closing job: on the node of the job it closes, and failed with it
        first = read(done_file(flow, job["of"]))
        if first.get("state") != ended_well:
            return failed(f"the job it closes ({job['of']}) {first.get('state')}")
        job["node"] = first.get("ran_on")  # what the first job left is in that node's workspace
    if job.get("after") == "prepare":  # the candidate tree is the prepare's result, when it ended well
        prep = read(done_file(flow, next(j for j in doc["jobs"] if j["kind"] == "prepare")["id"]))
        tree = (prep.get("result") or {}).get("tree") if prep.get("state") == ended_well else None
        if not tree:
            return failed("the merge's prepare gave no tree")
        state["candidate"] = tree
    return None


def look(flow: Flow, job: dict, rec: dict, handle, spawn_fn=None) -> tuple[dict | None, dict, object]:
    """One look at a started job. What it left when it has ended (its ``rc`` is there, or this look ended it: a
    launch line that failed, a launch that was lost, a job past its bound), else ``None``; with the launch record
    and the launch's handle, which a launch line run again (``reattach``) changes."""
    spec, p = flow.spec, flow.planner
    jdir = p.job_dir(spec, job)
    started = jdir / "started.json"
    if (jdir / "rc").is_file():
        return p.collect(spec, job), rec, handle
    code = handle.poll() if handle is not None else None
    if (jdir / "rc").is_file():  # it ended while this look was made: the next look reads what it left
        if code in (None, 0):
            return None, rec, handle
        return p.collect(spec, job), rec, handle  # its launch line failed, and the job itself had ended: no retry
    age = time.time() - rec["started_s"]
    hours = {**flow.constant("JOB_HOURS"), **((spec.get("measure") or {}).get("job_hours") or {})}
    bound = hours.get(job["kind"], DEFAULT_JOB_HOURS)
    if code not in (None, 0) and spec.get("reattach") and int(rec.get("reattached", 0)) < MAX_REATTACH:
        # The launch's process died and left no rc (it was killed: its command writes an rc for every other
        # end). It is run again; the job itself was not touched.
        handle = (spawn_fn or spawn)(spec, rec["node"], rec["command"])
        rec = {**rec, "pid": getattr(handle, "pid", None), "reattached": int(rec.get("reattached", 0)) + 1}
        write(started, rec)
        return None, rec, handle
    if code not in (None, 0):
        got = {"rc": code, "why": "the launch line failed before the job wrote its rc"}
    elif "pid" not in rec and handle is None and age > LAUNCH_GRACE_S and not (jdir / "job.log").exists():
        got = {"rc": 125, "why": "the launch was lost: a launch record, and no job"}
    elif age > 3600 * float(bound):
        did = stop(flow, {**job, "pid": rec.get("pid")}, handle)
        got = {"rc": 124, "why": f"over its bound of {bound} h ({did})"}
    else:
        return None, rec, handle
    if not (jdir / "rc").exists():
        (jdir / "rc").write_text(f"{got['rc']}\n")
    # A job this look ended itself has no result of its own: `book` then counts nothing of it, and the planner
    # learns nothing from it.
    return got, rec, handle


def finish(flow: Flow, doc: dict, job: dict, state: dict, rec: dict, got: dict, out, spawn_fn=None):
    """Book what an ended job left as its ``done`` file, and give its node on: to the job that closes it, started
    here, when it ended well, else back to the pool. The closing job's id and the handle of its launch, when one
    was started."""
    spec, p = flow.spec, flow.planner
    jid, jdir = job["id"], p.job_dir(spec, job)
    closing = next((j for j in doc["jobs"] if j.get("of") == jid), None)
    chained = None
    if closing and got.get("rc", 1) == 0:
        handle = chain(flow, state, closing, rec["node"], str(jdir), spawn_fn)  # it takes the node from this job
        chained = (closing["id"], handle) if handle is not None else None
    else:
        release(flow, rec["node"], str(jdir))
    write(
        out,
        {
            **job,
            "state": flow.constant("ENDED") if got.get("rc", 1) == 0 else flow.constant("FAILED"),
            "ran_on": rec["node"],
            "started": rec["started"],
            "started_s": rec["started_s"],
            "command": rec["command"],
            "pid": rec.get("pid"),
            "result": got,
        },
    )
    return chained


def job(flow: Flow, jid: str, out, poll: float = 30.0, spawn_fn=None) -> int:
    """One job, from its start to its end, in one call: for a driver that runs a step a job (Snakemake). The
    built-in driver starts and looks at every job of a block itself (``driver.py``)."""
    spec, p = flow.spec, flow.planner
    k = block_of(jid)
    doc = read(pinned(flow, k))
    job = dict(next(j for j in doc["jobs"] if j["id"] == jid))
    jdir = p.job_dir(spec, job)
    jdir.mkdir(parents=True, exist_ok=True)
    state = read(state_before(flow, k))
    cannot = ready(flow, doc, job, state)
    if cannot is not None:
        write(out, cannot)
        return 0
    started, handle = jdir / "started.json", None
    with locked(jdir / "start.lock"):
        if not started.is_file():
            node = claim(flow, job, poll, doc)
            job["ran_on"] = node
            rec, handle = launch(flow, job, state, node, spawn_fn)
        elif spec.get("reattach") and not (jdir / "rc").is_file():
            # The launch's own process is gone and left no rc (the host of an earlier driver went down with it):
            # the launch line is run again, and finds its job.
            rec = read(started)
            if not ("pid" in rec and ours(rec["pid"], jdir)):
                handle = (spawn_fn or spawn)(spec, rec["node"], rec["command"])
                write(started, {**rec, "pid": handle.pid, "reattached": int(rec.get("reattached", 0)) + 1})
    rec = read(started)
    while True:
        got, rec, handle = look(flow, job, rec, handle, spawn_fn)
        if got is not None:
            break
        time.sleep(poll)
    finish(flow, doc, job, state, rec, got, out, spawn_fn)
    return 0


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
    state["log"] += doc["log"] + [f"{doc['planned']} {b['id']}: {len(doc['jobs'])} job(s)"]
    for planned in doc["jobs"]:
        done = read(done_file(flow, planned["id"]))
        got = done.pop("result")
        state["jobs"].append(done)
        p.book(spec, state, done, got)  # its state, its end, its reading, a prepare's candidate tree
    # A block is a merge when its kind says so. A fixed step has no kind: it is one when it planned a prepare job.
    merge = any(j["kind"] == "prepare" for j in doc["jobs"]) if flow.fixed else b["block"] == "merge"
    why = p.accept_merge(spec, state, k) if merge else ""
    if why:
        state["log"].append(f"{now()} {why}")
    if flow.fixed:
        p.learn(spec, state, k)
        p.write_lists(spec, state)
        p.notes(spec, state, k, why)
    else:
        p.learn(spec, state, k, b["id"], b["block"])
        p.write_lists(spec, state)
        p.notes(spec, state, k, why, b["id"])
    st = p.status(spec, state)
    state["log"].append(f"{now()} {b['id']} done: {st['beaten_or_on_par']}/{st['of']} beaten or on par")
    until = flow.constant("UNTIL")
    if (flow.fixed or spec.get("until", until[0]) == until[0]) and st["beaten_or_on_par"] == st["of"]:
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


def live_state(flow: Flow) -> dict:
    """The run as one state, now: the state after the last booked block and, for the block in work, each of its
    jobs as it stands. A job that ended is booked into the view as the block's booking will book it; one that was
    started is running, on its node; the others are pending. A run that ended early is at its end."""
    spec, p = flow.spec, flow.planner
    k, state = latest_state(flow)
    state["step"] = len(flow.blocks) if state.get("ended_early") else k
    if state.get("ended_early") or k >= len(flow.blocks) or not pinned(flow, k).is_file():
        return state
    doc = read(pinned(flow, k))
    state["log"] += doc["log"] + [f"{doc['planned']} {flow.blocks[k]['id']}: {len(doc['jobs'])} job(s)"]
    for planned in doc["jobs"]:
        done, started = done_file(flow, planned["id"]), p.job_dir(spec, planned) / "started.json"
        if done.is_file():
            job = read(done)
            got = job.pop("result")
            state["jobs"].append(job)
            p.book(spec, state, job, got)
            continue
        job = dict(planned)
        state["jobs"].append(job)
        if not started.is_file():
            job["state"] = flow.constant("PENDING")
            continue
        rec = read(started)
        job.update(
            state=flow.constant("RUNNING"),
            ran_on=rec["node"],
            started=rec["started"],
            started_s=rec["started_s"],
            command=rec["command"],
            pid=rec.get("pid"),
        )
        if (p.job_dir(spec, planned) / "rc").is_file():  # it has ended, and its step has not booked it yet
            p.book(spec, state, job, p.collect(spec, job))
    return state


def status(flow: Flow, as_json: bool = False) -> int:
    spec, p, w = flow.spec, flow.planner, flow.workdir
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
            j
            for j in jobs
            if (p.job_dir(spec, j) / "started.json").is_file() and not (p.job_dir(spec, j) / "rc").is_file()
        ]
        print(f"\nBlock {flow.blocks[k]['id']}: {len(done)}/{len(jobs)} jobs booked, {len(running)} running")
        for j in running:
            rec = read(p.job_dir(spec, j) / "started.json")
            print(f"- {j['id']} on {rec['node']} since {rec['started']}")
    if (w / "WAITING").is_file():
        print("\n" + (w / "WAITING").read_text(encoding="utf-8").strip())
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--planner", default=None, help=f"a module name or a .py path; else ${planners.ENV}")
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("init", "gate", "plan", "job", "book", "status", "workdir"):
        p = sub.add_parser(name)
        if name in ("init", "gate", "plan", "job", "book"):
            p.add_argument("--out", required=True)
        if name in ("plan", "book"):
            p.add_argument("--block", type=int, required=True)
        if name == "gate":
            p.add_argument("--round", type=int, required=True)
        if name == "job":
            p.add_argument("--id", required=True)
            p.add_argument("--poll", type=float, default=30.0)
        if name == "status":
            p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    flow = load(a.spec, a.planner)
    if a.step == "workdir":
        print(flow.workdir)
        return 0
    if a.step == "init":
        rc = init(flow, a.out)
    elif a.step == "gate":
        rc = gate(flow, a.round, a.out)
    elif a.step == "plan":
        rc = plan(flow, a.block, a.out)
    elif a.step == "job":
        rc = job(flow, a.id, a.out, a.poll)
    elif a.step == "book":
        rc = book(flow, a.block, a.out)
    else:
        rc = status(flow, a.json)
    if rc == 0 and getattr(a, "out", None) and Path(a.out).is_file():
        settle(flow, Path(a.out))
    return rc


if __name__ == "__main__":
    sys.exit(main())
