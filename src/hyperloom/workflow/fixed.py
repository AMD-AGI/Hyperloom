# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A planner of the tree's own: a flow is the steps its spec lists, each one job, in their order.

The runner decides nothing about the work (``planner.py``); this is the least planner that lets it run something
real. It plans no search and learns nothing: a spec says which jobs to run, the runner runs each once, and the
record of the run says how each ended.

The spec is a JSON file:

    {"workdir": "run",
     "nodes": ["here"],
     "launch": "{command}",
     "job": "package.module",
     "steps": [{"id": "check", "kind": "check", "config": {"of": "/data/a"}},
               {"id": "report", "kind": "report", "config": {"of": "/data/a"}, "needs": "check"}]}

- **The job** is a module the spec names (``job``), importable where a step runs. Its ``main(argv)`` takes
  ``<kind> --config FILE --out DIR``, does the step's work, may leave a ``result.json`` in ``DIR``, and returns
  the step's exit code. This planner has no job of its own: a spec that names none runs the tree's own kinds
  (``hyperloom.workflow.kinds``).
- **A step** is one call of that job: its ``kind`` is a word the job knows, and its ``config`` is what the job is
  handed, as the file.
- **The steps run in their order,** one after the other, each a block of one job. A step that failed does not
  stop the ones after it: each stands for itself, and the run's state says how each ended (``steps``).
- **A step may need an earlier one** (``needs``, that step's ``id``): when that one did not end with 0, the step
  does not run. It is left the needed step's result as its own, with ``not_run`` saying why, and it ends with
  that step's exit code. So the parts of one piece of work, listed as steps, end together when the first of them
  is refused. The config of a step that runs names the needed step's folder (``_needs``).
- **What the state keeps of a step** is its exit code, its folder, and the keys of its result that the spec lists
  (``keep``; ``status`` when it lists none). What the step left in full stays in its folder.
- **A step that was started is not changed:** the runner refuses a spec whose started step has another job, kind
  or config. Start a new workdir for another request.
- **A step may hand itself over** (exit 75), as any job of the runner may: it has not ended. The run ends there,
  with 75, and the next run of the flow launches the step again, which goes on. A step of a flow is a command of
  its own, and one that hands itself over does so because its time is up or it waits for a person: launching it
  again at once is never right. A spec that wants the runner's own way says ``"handover": "again"``: the step is
  then launched again in the same run, up to the runner's limit.

A step's command is this module's own (``python -m hyperloom.workflow.fixed <job> <kind> --config FILE --out
DIR``), which holds ``needs`` and then calls the job. ``inline`` runs a step in the caller's own process in place
of the spec's launch line. ``code_of`` is the flow's own exit code, for a command that ends with one.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import shlex
import sys
from pathlib import Path

from hyperloom.workflow.steps import HANDED_OVER
from hyperloom_common.checkout import import_roots

ENDED, FAILED = "ended", "failed"
#: The keys of a step's result that the run's state keeps, for a spec that lists none (``keep``).
KEEP = ("status",)
MODULE = "hyperloom.workflow.fixed"
UTF8 = "utf-8"
#: What a step's job may leave in the step's folder: its result, as a JSON file.
RESULT = "result.json"
#: The module that runs the steps of a spec that names none: the tree's own job kinds.
DEFAULT_JOB = "hyperloom.workflow.kinds"
_MODULE_NAME = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")


def load_spec(path) -> dict:
    path = Path(path)
    spec = json.loads(path.read_text(encoding=UTF8))
    job = spec.setdefault("job", DEFAULT_JOB)
    if not isinstance(job, str) or not _MODULE_NAME.fullmatch(job):
        raise SystemExit(f"{path}: a flow of fixed steps names the module that runs its steps (`job`)")
    keep = spec.get("keep", list(KEEP))
    if not isinstance(keep, list) or not all(isinstance(key, str) for key in keep):
        raise SystemExit(f"{path}: `keep` lists the keys of a step's result that the run's state keeps")
    spec.setdefault("handover", "stop")  # a run ends where a step hands itself over, unless the spec says otherwise
    spec["_workdir"] = str((path.parent / spec.get("workdir", "run")).resolve())
    spec["_flow"] = [
        {
            "id": step["id"],
            "block": step["kind"],
            "round": 1,
            "job": job,
            "config": step["config"],
            **({"needs": step["needs"]} if "needs" in step else {}),
        }
        for step in _listed(path, spec.get("steps"))
    ]
    return spec


def _listed(path: Path, listed) -> list[dict]:
    """The steps a spec lists, checked: each with an ``id`` of its own, a ``kind``, a ``config``, and a ``needs``
    that names a step before it."""
    if not isinstance(listed, list) or not listed:
        raise SystemExit(f"{path}: a flow of fixed steps lists them (`steps`)")
    ids = [str(step.get("id") or "") for step in listed if isinstance(step, dict)]
    if len(ids) != len(listed) or "" in ids or len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: each step has an `id` of its own")
    for step in listed:
        if not isinstance(step.get("kind"), str) or not step["kind"]:
            raise SystemExit(f"{path}: step {step['id']} has no `kind`, the word its job is called with")
        if not isinstance(step.get("config"), dict):
            raise SystemExit(f"{path}: step {step['id']} has no `config`, the config of its job")
        if "needs" in step and step["needs"] not in ids[: ids.index(step["id"])]:
            raise SystemExit(f"{path}: step {step['id']} needs {step['needs']!r}, which is no step before it")
    return listed


def new_state(spec: dict) -> dict:
    return {"step": 0, "jobs": [], "log": [], "candidate": None, "steps": {}}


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
    another, the config also names that one's folder (``_needs``), where the step finds how it ended."""
    out = job_dir(spec, job)
    out.mkdir(parents=True, exist_ok=True)
    ids = [block["id"] for block in spec["_flow"]]
    block = spec["_flow"][ids.index(job["point"])]
    config = dict(block["config"])
    if "needs" in block:
        config["_needs"] = str(job_dir(spec, {"id": f"s{ids.index(block['needs'])}-{block['needs']}"}))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding=UTF8)


def argv_of(spec: dict, job: dict) -> list[str]:
    """The arguments of a step, after ``python -m hyperloom.workflow.fixed``: the job's module, then what the job
    itself is called with."""
    out = job_dir(spec, job)
    return [spec["job"], job["kind"], *_for_job(out / "config.json", out)]


def _for_job(config, out) -> list[str]:
    """What a job is called with after its kind: the step's config, and the step's folder."""
    return ["--config", str(config), "--out", str(out)]


def command_of(spec: dict, state: dict, job: dict) -> str:
    """A step's command: its job, by the Python that runs this and from this tree, its output in the step's
    ``job.log`` and its exit code in ``rc``.

    From this tree: the job imports every package of the app, so its path begins with each folder this tree holds
    them in, this package's own first (:func:`~hyperloom_common.checkout.import_roots`), ahead of the path the
    step's shell has.

    The shell that runs it outlives SIGTERM and SIGINT: a stop is sent to the step's whole process group, and a
    job that ends in its own way (it ends the round it is in, and stops what it started) must still have its code
    written. A shell with a handler runs it only once its command has ended, and the job is the shell's own
    command, with no shell between them that the signal would end."""
    q = shlex.quote(str(job_dir(spec, job)))
    roots = shlex.quote(":".join(str(root) for root in import_roots(Path(__file__).resolve().parents[1])))
    words = " ".join(shlex.quote(word) for word in (sys.executable, "-m", MODULE, *argv_of(spec, job)))
    run = f"PYTHONPATH={roots}${{PYTHONPATH:+:$PYTHONPATH}} {words}"
    return (
        f"trap : TERM INT; mkdir -p {q} && {{ {run} ; }} > {q}/job.log 2>&1; "
        f"echo $? > {q}/rc.tmp && mv {q}/rc.tmp {q}/rc"
    )


def collect(spec: dict, job: dict) -> dict:
    out = job_dir(spec, job)
    if not (out / "rc").is_file():
        return {}
    got = {"rc": int((out / "rc").read_text().strip() or 1)}
    if (out / RESULT).is_file():
        try:
            got.update(json.loads((out / RESULT).read_text(encoding=UTF8)))
        except ValueError:
            pass
    return got


def book(spec: dict, state: dict, job: dict, got: dict) -> None:
    """How a step ended, in short. What it left in full stays in its folder (``result.json``)."""
    code = got.get("rc", 1)
    job["state"] = ENDED if code == 0 else FAILED
    short = {key: got[key] for key in spec.get("keep", KEEP) if key in got}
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
        "booked": len(booked),
        "steps": {block["id"]: booked.get(block["id"]) for block in spec["_flow"]},
    }


def code_of(spec: dict, state: dict) -> int:
    """The flow's own exit code: that of the first step, in the flow's order, that did not end with 0, and 0 when
    every booked step did. A step that did not run for the step it needs ended with that step's code."""
    booked = state.get("steps") or {}
    codes = (booked[block["id"]]["rc"] for block in spec["_flow"] if block["id"] in booked)
    return next((code for code in codes if code != 0), 0)


def render(st: dict, title: str = "") -> str:
    lines = [f"{title}: {st['booked']} of {st['of']} steps booked".lstrip(": ")]
    for name, how in st["steps"].items():
        said = (
            "not run yet" if how is None else f"exit {how['rc']}" + (f", {how['status']}" if how.get("status") else "")
        )
        lines.append(f"  {name}: {said}")
    return "\n".join(lines)


def unmet(needs: Path, out: Path) -> int | None:
    """For a step that needs another: ``None`` when that one ended with 0. Else this step does not run: that one's
    result is left as this one's, with ``not_run`` saying why, and its exit code is returned. A needed step that
    handed itself over has not ended: this step ends with 1, never with the code that means "carry me on"."""
    try:
        code = int((needs / "rc").read_text(encoding=UTF8).strip())
    except (OSError, ValueError):
        code = 1  # it has not ended, or left no code
    if code == 0:
        return None
    why = f"the step it needs ({needs.name}) ended with {code}"
    if code == HANDED_OVER:
        code, why = 1, f"the step it needs ({needs.name}) has not ended: it handed itself over"
    try:
        result = json.loads((needs / RESULT).read_text(encoding=UTF8))
    except (OSError, ValueError):
        result = {}
    result = result if isinstance(result, dict) else {}
    (out / RESULT).write_text(json.dumps({**result, "not_run": why}, indent=2) + "\n", encoding=UTF8)
    print(f"not run: {why}", file=sys.stderr)
    return code


def main(argv=None) -> int:
    """Run one step: the job the spec names, unless the step it needs did not end with 0."""
    ap = argparse.ArgumentParser(prog=f"python -m {MODULE}", description=main.__doc__)
    ap.add_argument("job", help="the module whose main(argv) does the step's work")
    ap.add_argument("kind", help="the word the job is called with")
    ap.add_argument("--config", required=True, help="the step's config, a JSON file")
    ap.add_argument("--out", required=True, help="the step's folder")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    needs = json.loads(Path(a.config).read_text(encoding=UTF8)).get("_needs")
    code = unmet(Path(str(needs)), out) if needs is not None else None
    if code is not None:
        return code
    try:
        job = importlib.import_module(a.job)
    except ImportError as exc:
        print(f"the job {a.job} does not load: {exc}", file=sys.stderr)
        return 2
    return int(job.main([a.kind, *_for_job(a.config, a.out)]) or 0)


class _Ran:
    """The handle of a step that ran in this process: it is over."""

    pid = None

    def poll(self) -> int:
        return 0


def inline(spec: dict, node: str, command: str) -> _Ran:
    """Run a step in this process, in place of the spec's launch line: ``driver.run(flow, spawn_fn=inline)``.
    The step is over when this returns, and its exit code is in its ``rc``, as the launch line leaves it. For a
    caller whose steps must share its process."""
    words = shlex.split(command)
    at = words.index(MODULE)
    argv = words[at + 1 : at + 7]  # the job's module, the kind, and the two options with their values
    out = Path(argv[-1])
    out.mkdir(parents=True, exist_ok=True)
    try:
        code = main(argv)
    except SystemExit as stopped:
        code = stopped.code if isinstance(stopped.code, int) else 1
    (out / "rc").write_text(f"{code}\n", encoding=UTF8)
    return _Ran()


if __name__ == "__main__":
    sys.exit(main())
