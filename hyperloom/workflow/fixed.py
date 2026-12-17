# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A planner of the tree's own: a flow is the steps its spec lists, each one job, in their order.

The runner decides nothing about the work (``planner.py``); this is the least planner that lets it run something
real. It plans no search and learns nothing: a spec says which jobs to run, the runner runs each once, and the
record of the run says how each ended. It is what runs the steps that follow a campaign (``after.py``).

The spec is a JSON file:

    {"workdir": "run",
     "nodes": ["here"],
     "launch": "{command}",
     "steps": [{"id": "accuracy", "kind": "accuracy", "config": {"session_dir": "/sessions/s1"}},
               {"id": "sweep", "kind": "sweep", "config": {"session_dir": "/sessions/s1", "concs": [16, 128]}}]}

- **A step** is one job of ``python -m hyperloom.workflow.job``: its ``kind`` is one of that command's (a
  campaign, a reading, a sweep, an accuracy check), and its ``config`` is that job's config.
- **The steps run in their order,** one after the other, each a block of one job. A step that failed does not
  stop the ones after it: each stands for itself, and the run's state says how each ended (``steps``).
- **A step may need earlier ones** (``needs``, a step's ``id`` or a list of them): when one of them did not end
  with 0, the step does not run. Its job leaves the result of the first such step as its own, and ends with
  that step's exit code. So the parts of one piece of work, listed as steps, end together when the first of
  them is refused.
- **A step that was started is not changed:** the runner refuses a spec whose started step has another kind or
  config. Start a new workdir for another request.
- **A step may hand itself over** (exit 75), as any job of the runner may: it is launched again and goes on.

``inline`` runs a step in the caller's own process in place of the spec's launch line.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import sys
from pathlib import Path

from hyperloom.frontdoor import packages

ENDED, FAILED = "ended", "failed"
#: The jobs a step may be: the kinds of ``python -m hyperloom.workflow.job``.
KINDS = ("campaign", "reading", "sweep", "accuracy")
#: The bound of each kind of job, in hours; a spec's ``measure.job_hours`` says otherwise.
JOB_HOURS = {"campaign": 26.0, "reading": 2.0, "sweep": 26.0, "accuracy": 6.0}
MODULE = "hyperloom.workflow.job"


def needed(step: dict) -> list[str]:
    """The ids of the steps a step needs, in the order it names them: ``needs`` is one id or a list of them."""
    needs = step.get("needs")
    if needs is None:
        return []
    return [needs] if isinstance(needs, str) else list(needs)


def load_spec(path) -> dict:
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    listed = spec.get("steps")
    if not isinstance(listed, list) or not listed:
        raise SystemExit(f"{path}: a flow of fixed steps lists them (`steps`)")
    ids = [str(step.get("id") or "") for step in listed if isinstance(step, dict)]
    if len(ids) != len(listed) or "" in ids or len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: each step has an `id` of its own")
    for step in listed:
        if step.get("kind") not in KINDS:
            raise SystemExit(
                f"{path}: step {step['id']} is of kind {step.get('kind')!r}; a step is one of {', '.join(KINDS)}"
            )
        if not isinstance(step.get("config"), dict):
            raise SystemExit(f"{path}: step {step['id']} has no `config`, the config of its job")
        needs = step.get("needs")
        if not (needs is None or isinstance(needs, str) or (isinstance(needs, list) and needs)):
            raise SystemExit(f"{path}: step {step['id']} names what it needs as a step's `id` or a list of them")
        for one in needed(step):
            if one not in ids[: ids.index(step["id"])]:
                raise SystemExit(f"{path}: step {step['id']} needs {one!r}, which is no step before it")
    spec["_workdir"] = str((path.parent / spec.get("workdir", "run")).resolve())
    spec["_flow"] = [
        {
            "id": step["id"],
            "block": step["kind"],
            "round": 1,
            "config": step["config"],
            **({"needs": step["needs"]} if "needs" in step else {}),
        }
        for step in listed
    ]
    return spec


def new_state(spec: dict) -> dict:
    return {"run": "run", "step": 0, "jobs": [], "log": [], "candidate": None, "steps": {}}


def plan_block(spec: dict, state: dict, k: int) -> list[dict]:
    block = spec["_flow"][k]
    return [
        {"id": f"s{k}-{block['id']}", "kind": block["block"], "point": block["id"], "name": block["id"], "round": 1}
    ]


def block_hash(block: dict) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()[:16]


def job_dir(spec: dict, job: dict) -> Path:
    return Path(spec["_workdir"]) / "run" / job["id"]


def note_file(spec: dict, job: dict) -> None:
    """What a step is handed before it starts: its job's config, as a file in its folder. For a step that needs
    another, the config also names that one's folder (``_needs``), where its job finds how it ended; for a step
    that names a list, the folders as a list."""
    out = job_dir(spec, job)
    out.mkdir(parents=True, exist_ok=True)
    ids = [block["id"] for block in spec["_flow"]]
    block = spec["_flow"][ids.index(job["point"])]
    config = dict(block["config"])
    folders = [str(Path(spec["_workdir"]) / "run" / f"s{ids.index(one)}-{one}") for one in needed(block)]
    if folders:
        config["_needs"] = folders[0] if isinstance(block["needs"], str) else folders
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def argv_of(spec: dict, job: dict) -> list[str]:
    """The arguments of a step's job, after ``python -m hyperloom.workflow.job``."""
    out = job_dir(spec, job)
    return [job["kind"], "--config", str(out / "config.json"), "--out", str(out)]


def command_of(spec: dict, state: dict, job: dict) -> str:
    """A step's command: its job, by the Python that runs this and from this tree, its output in the step's
    ``job.log`` and its exit code in ``rc``.

    The shell that runs it outlives SIGTERM and SIGINT: a stop is sent to the step's whole process group, and a
    job that ends in its own way (a sweep reads its point to the end and stops its server) must still have its
    code written. A shell with a handler runs it only once its command has ended, and the job is the shell's own
    command, with no shell between them that the signal would end."""
    q = shlex.quote(str(job_dir(spec, job)))
    root = shlex.quote(packages.joined())
    words = " ".join(shlex.quote(word) for word in (sys.executable, "-m", MODULE, *argv_of(spec, job)))
    run = f"PYTHONPATH={root}${{PYTHONPATH:+:$PYTHONPATH}} {words}"
    return (
        f"trap : TERM INT; mkdir -p {q} && {{ {run} ; }} > {q}/job.log 2>&1; "
        f"echo $? > {q}/rc.tmp && mv {q}/rc.tmp {q}/rc"
    )


def collect(spec: dict, job: dict) -> dict:
    out = job_dir(spec, job)
    if not (out / "rc").is_file():
        return {}
    got = {"rc": int((out / "rc").read_text().strip() or 1)}
    if (out / "result.json").is_file():
        try:
            got.update(json.loads((out / "result.json").read_text(encoding="utf-8")))
        except ValueError:
            pass
    return got


def book(spec: dict, state: dict, job: dict, got: dict) -> None:
    """How a step ended, in short. What it left in full stays in its folder (``result.json``)."""
    code = got.get("rc", 1)
    job["state"] = ENDED if code == 0 else FAILED
    short = {
        key: got[key] for key in ("status", "passed", "finished", "measured", "report", "session_dir") if key in got
    }
    job["result"] = {"rc": code, **short}
    state["steps"][job["point"]] = {"rc": code, **short, "out": str(job_dir(spec, job))}


def accept_merge(spec: dict, state: dict, k: int) -> str:
    return ""  # a flow of fixed steps merges nothing


def learn(spec: dict, state: dict, k: int, name: str | None = None, kind: str | None = None) -> None:
    return None  # and learns nothing: its steps are given


def write_lists(spec: dict, state: dict) -> None:
    return None


def notes(spec: dict, state: dict, k: int, extra: str = "", name: str | None = None) -> None:
    return None


def status(spec: dict, state: dict) -> dict:
    """How far the run is: how many of its steps are booked. The run is over when all are."""
    booked = state.get("steps") or {}
    return {
        "of": len(spec["_flow"]),
        "beaten_or_on_par": len(booked),
        "steps": {block["id"]: booked.get(block["id"]) for block in spec["_flow"]},
    }


def render(st: dict, title: str = "") -> str:
    lines = [f"{title}: {st['beaten_or_on_par']} of {st['of']} steps booked".lstrip(": ")]
    for name, how in st["steps"].items():
        said = (
            "not run yet" if how is None else f"exit {how['rc']}" + (f", {how['status']}" if how.get("status") else "")
        )
        lines.append(f"  {name}: {said}")
    return "\n".join(lines)


class _Ran:
    """The handle of a step that ran in this process: it is over."""

    pid = None

    def poll(self) -> int:
        return 0


def inline(spec: dict, node: str, command: str) -> _Ran:
    """Run a step's job in this process, in place of the spec's launch line: ``driver.run(flow, spawn_fn=inline)``.
    The step is over when this returns, and its exit code is in its ``rc``, as the launch line leaves it. For a
    caller whose steps must share its process."""
    from hyperloom.workflow import job

    words = shlex.split(command)
    at = words.index(MODULE)
    argv = [words[at + 1], "--config", words[words.index("--config") + 1], "--out", words[words.index("--out") + 1]]
    out = Path(argv[-1])
    out.mkdir(parents=True, exist_ok=True)
    try:
        code = job.main(argv)
    except SystemExit as stopped:
        code = stopped.code if isinstance(stopped.code, int) else 1
    (out / "rc").write_text(f"{code}\n", encoding="utf-8")
    return _Ran()
