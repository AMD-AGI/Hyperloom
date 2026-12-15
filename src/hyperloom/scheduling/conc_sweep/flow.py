# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One run of the conc sweep as a workflow (:mod:`hyperloom.workflow`): its tests are the jobs of one block.

The sweep decides what it measures: which arms, which points, which of them an earlier run already measured. What is
left is a list of tests (:class:`SweepTest`), and this module runs that list as a flow: the runner starts each test
once, as many at once as the sweep allows, keeps the record of the run, and ends when every test has ended or one was
cut. Nothing about a test changes: a job calls the sweep's own test, which measures what it measured and writes the
report it wrote.

This module is the flow's planner (:mod:`hyperloom.workflow.planner`): the runner asks it which jobs the block has,
where a job's folder is and how a job ended.

- **One block, a job a test.** The jobs are planned in the order the sweep lists its tests, and the runner starts
  them in that order.
- **A slot is a node.** The flow's nodes are as many slots as tests may run at once. A job holds a slot while its test
  runs, so the runner starts the next test when one ends. The tests themselves run where the session's toolbox runs
  them.
- **A job is a task of the caller's loop** (:func:`run_tests`), not a launch line: a test is a call on the session's
  own toolbox, in the session's process. The task leaves the job's ``rc`` when the test has ended, and the job's
  launch record says that the driver awaits it (``awaited``).
- **How a job ends.** 0: every point of the test was measured. 1: the test ended and a point was not (it failed, was
  refused, or would have ended past the sweep's deadline); what the sweep recorded of each point is in the job's
  ``result.json``. 75: the test was cut by a stop before it ended. The runner books nothing for a job that was cut,
  and the run of the flow ends there (the spec's ``handover: stop``).
- **A flow is one run's record.** The sweep carries on from its own report: a later run measures the points that
  report lacks, which is another list of tests, and so another flow (``run-<n>``, beside the earlier ones). The
  runner's own state says how each test of a run ended:
  ``python -m hyperloom.workflow status --planner hyperloom.scheduling.conc_sweep.flow <run>/spec.json``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shlex
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.workflow import driver, steps
from hyperloom.workflow.steps import Flow
from hyperloom_common.shared_storage import make_shared_dirs

logger = logging.getLogger(__name__)

MODULE = "hyperloom.scheduling.conc_sweep.flow"
#: The words of the runner's state for a job, as this planner books it.
ENDED, FAILED = "ended", "failed"
#: The kind of every job of the flow, and the name of its one block.
TEST, BLOCK = "test", "sweep"
#: The spec of a run, in the run's folder: what ``status`` is given.
SPEC_FILE = "spec.json"
#: What a job leaves in its folder beside its ``rc``: what the sweep recorded of each of its points.
RESULT = "result.json"
#: A test is bounded by the toolbox that runs it, and a task of the loop is nothing the runner could stop: the
#: runner's own bound of a job is set where it never comes first. The runner reads it from its planner by this name.
JOB_HOURS = {TEST: 24.0 * 365}
#: How long the drive waits for a job to end before it looks again anyway, in seconds.
LOOK_AGAIN_S = steps.POLL_S
UTF8 = "utf-8"


@dataclass(frozen=True)
class SweepTest:
    """One test of a sweep: ``arm`` measured on ``commit`` at ``concs``, on one server."""

    arm: str
    commit: str
    concs: tuple[int, ...]

    @property
    def name(self) -> str:
        """The test's name in the flow: its arm and its points."""
        return f"{self.arm}-c{'-'.join(map(str, self.concs))}"

    def to_document(self) -> dict[str, Any]:
        return {"arm": self.arm, "commit": self.commit, "concs": list(self.concs)}

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> SweepTest:
        return cls(str(document["arm"]), str(document["commit"]), tuple(int(conc) for conc in document["concs"]))


#: What runs one test: what the sweep recorded of each of its points (:data:`RESULT`), ``rc`` among it, or ``None``
#: when the test was cut before it ended.
RunTest = Callable[[SweepTest], Awaitable[Mapping[str, Any] | None]]


# --------------------------------------------------------------------------------------------- the planner
def load_spec(path: str | os.PathLike[str]) -> dict[str, Any]:
    spec: dict[str, Any] = json.loads(Path(path).read_text(encoding=UTF8))
    return spec


def new_state(spec: dict[str, Any]) -> dict[str, Any]:
    return {"step": 0, "jobs": [], "log": [], "candidate": None, "tests": {}}


def plan_block(spec: dict[str, Any], state: dict[str, Any], k: int) -> list[dict[str, Any]]:
    block = spec["_flow"][k]
    return [
        {"id": f"s{k}-{test['name']}", "kind": TEST, "point": test["name"], "round": block["round"], "test": test}
        for test in block["tests"]
    ]


def block_hash(block: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()[:16]


def job_dir(spec: dict[str, Any], job: dict[str, Any]) -> Path:
    return Path(spec["_workdir"]) / "run" / job["id"]


def note_file(spec: dict[str, Any], job: dict[str, Any]) -> None:
    """What a job is handed before it starts: its test, as a file in its folder."""
    out = job_dir(spec, job)
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.json").write_text(json.dumps(job["test"], indent=2) + "\n", encoding=UTF8)


def command_of(spec: dict[str, Any], state: dict[str, Any], job: dict[str, Any]) -> str:
    """A job's command, for the record of its launch: the job is a task of the session's loop
    (:func:`run_tests`), which finds its test by the job's folder, the command's last word."""
    return " ".join(shlex.quote(word) for word in (MODULE, TEST, str(job_dir(spec, job))))


def collect(spec: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    out = job_dir(spec, job)
    if not (out / "rc").is_file():
        return {}
    got: dict[str, Any] = {"rc": int((out / "rc").read_text(encoding=UTF8).strip() or 1)}
    if (out / RESULT).is_file():
        try:
            got.update(json.loads((out / RESULT).read_text(encoding=UTF8)))
        except ValueError:
            # A result that does not read is left out: the job's exit code says how the test ended, and what it
            # measured is in the sweep's own report.
            pass
    return got


def book(spec: dict[str, Any], state: dict[str, Any], job: dict[str, Any], got: dict[str, Any]) -> None:
    """How a test ended, in short; what the sweep measured is in its report."""
    code = got.get("rc", 1)
    job["state"] = ENDED if code == 0 else FAILED
    job["result"] = {"rc": code, "points": got.get("points", {})}
    state["tests"][job["point"]] = {**job["result"], "out": str(job_dir(spec, job))}


def accept_merge(spec: dict[str, Any], state: dict[str, Any], k: int) -> str:
    return ""  # a sweep merges nothing


def learn(
    spec: dict[str, Any], state: dict[str, Any], k: int, name: str | None = None, kind: str | None = None
) -> None:
    return None  # and learns nothing: its tests are given


def write_lists(spec: dict[str, Any], state: dict[str, Any]) -> None:
    return None


def notes(spec: dict[str, Any], state: dict[str, Any], k: int, extra: str = "", name: str | None = None) -> None:
    return None


def status(spec: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """How far the run is: how many of its tests are booked, and how each ended."""
    booked = state.get("tests") or {}
    names = [test["name"] for block in spec["_flow"] for test in block["tests"]]
    return {"of": len(names), "booked": len(booked), "tests": {name: booked.get(name) for name in names}}


def render(st: dict[str, Any], title: str = "") -> str:
    lines = [f"{title}: {st['booked']} of {st['of']} tests booked".lstrip(": ")]
    for name, how in st["tests"].items():
        if how is None:
            said = "not ended"
        else:
            points = ", ".join(f"{conc}: {status}" for conc, status in how["points"].items())
            said = f"exit {how['rc']}" + (f" ({points})" if points else "")
        lines.append(f"  {name}: {said}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- a run
def new_flow(runs: Path, tests: Sequence[SweepTest], at_once: int) -> Flow:
    """The flow of one run of a sweep, in a new folder ``run-<n>`` of ``runs``: ``tests`` in their order, ``at_once``
    of them at a time. Its spec is written there. Blocks."""
    make_shared_dirs(runs)
    made = [int(path.name[4:]) for path in runs.glob("run-*") if path.name[4:].isdigit()]
    run = runs / f"run-{max(made, default=0) + 1}"
    run.mkdir()
    spec = {
        "name": "conc sweep",
        "_workdir": str(run / "work"),
        "_flow": [
            {"id": BLOCK, "block": BLOCK, "round": 1, "tests": [{"name": t.name, **t.to_document()} for t in tests]}
        ],
        "nodes": [f"slot-{n}" for n in range(1, max(1, at_once) + 1)],
        "launch": "{command}",
        "handover": "stop",
    }
    steps.write(run / SPEC_FILE, spec)
    return steps.flow_of(sys.modules[__name__], spec, run / SPEC_FILE)


class _Task:
    """The handle of a job that runs as a task of the loop: its launch is over when the task is."""

    pid = None
    #: The test runs in the driver's own process, and the launch record says so. A job whose process died with
    #: its test left no ``rc``: a driver that starts on the run again finds it pending, and waits for no launch.
    awaited = True

    def __init__(self, task: asyncio.Task[None]) -> None:
        self.task = task

    def poll(self) -> int | None:
        return 0 if self.task.done() else None


class _Passes:
    """The passes of one drive over a flow's jobs, each made where it is asked for.

    A job asks for a pass in the turn of the loop its test ended in (:func:`_job`), so the test that ended is booked
    and the next one started in that same turn: a slot is handed straight on, as a semaphore hands it. What else
    the loop has ready then, a stop of the sweep among it, comes after the start and not before it, whatever order
    the loop wakes its waiters in.
    """

    def __init__(self) -> None:
        self.more: Callable[[], int | None] | None = None
        self.code: int | None = None
        self.failure: Exception | None = None
        self.over = asyncio.Event()

    def make(self) -> None:
        """Make a pass, unless the drive is over or not begun; it is over once a pass gives the driver's exit code,
        or fails."""
        if self.more is None or self.over.is_set():
            return
        try:
            self.code = self.more()
        except Exception as failure:  # raised by the drive's own task (run_tests), not in the job that asked
            logger.exception("conc_sweep: the flow's driver failed")
            self.failure = failure
        if self.code is not None or self.failure is not None:
            self.over.set()


async def run_tests(flow: Flow, run_test: RunTest) -> int:
    """Drive ``flow`` on the caller's loop until every test has ended or one was cut, each job a task that awaits
    ``run_test`` for its test; the driver's exit code (:func:`hyperloom.workflow.driver.run`): 0 when every test
    ended, 75 when one was cut.

    A pass over the jobs is made when a job ends, in that turn of the loop (:class:`_Passes`), and every
    :data:`LOOK_AGAIN_S` anyway. When it returns, no task of it is left: a cancelled drive takes its tests' tasks
    with it, and each leaves the ``rc`` of a job that was cut.
    """

    passes = _Passes()
    tasks: set[asyncio.Task[None]] = set()

    def start(spec: dict[str, Any], node: str, command: str) -> _Task:
        out = Path(shlex.split(command)[-1])
        test = SweepTest.from_document(json.loads((out / "test.json").read_text(encoding=UTF8)))
        task = asyncio.get_running_loop().create_task(_job(out, test, run_test, passes.make))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return _Task(task)

    try:
        with driver.driving(flow, start) as more:
            passes.more = more
            passes.make()
            while not passes.over.is_set():
                try:
                    await asyncio.wait_for(passes.over.wait(), LOOK_AGAIN_S)
                except asyncio.TimeoutError:
                    passes.make()
        if passes.failure is not None:
            raise passes.failure
        return int(passes.code or 0)
    except BaseException:  # the drive was cancelled, or failed: its tests end with it
        for task in list(tasks):
            task.cancel()
        raise
    finally:
        passes.more = None  # a test that ends from here on asks for no pass: the drive is over
        await asyncio.gather(*list(tasks), return_exceptions=True)


async def _job(out: Path, test: SweepTest, run_test: RunTest, ended: Callable[[], None]) -> None:
    """One job: the test, then what it leaves in its folder, then ``ended``, which makes the drive's next pass. The
    ``rc`` is left however the test ends, since a job without one is a job that still runs."""
    code = 1
    try:
        result = await run_test(test)
        if result is None:
            code = steps.HANDED_OVER
        else:
            code = int(result.get("rc", 1))
            steps.write(out / RESULT, {key: value for key, value in result.items() if key != "rc"})
    except asyncio.CancelledError:
        code = steps.HANDED_OVER
        raise
    except Exception:
        logger.exception("conc_sweep: the test %s failed in the sweep itself", test.name)
    finally:
        tmp = out / "rc.tmp"
        tmp.write_text(f"{code}\n", encoding=UTF8)
        os.replace(tmp, out / "rc")
        ended()


#: ``ENDED``, ``FAILED`` and ``JOB_HOURS`` are the planner's constants: the runner reads them from this module by name.
__all__ = [
    "BLOCK",
    "ENDED",
    "FAILED",
    "JOB_HOURS",
    "MODULE",
    "RESULT",
    "SPEC_FILE",
    "TEST",
    "RunTest",
    "SweepTest",
    "new_flow",
    "run_tests",
]
