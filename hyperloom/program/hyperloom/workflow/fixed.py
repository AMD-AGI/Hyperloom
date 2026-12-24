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
  the step's exit code. The result is a JSON object: a file that is none adds nothing to what the step left, and
  the step is booked by its exit code. This planner has no job of its own: a spec that names none runs the tree's
  own kinds (``hyperloom.workflow.kinds``).
- **The nodes** (``nodes``) are a list of names, one at least: a spec that gives none, or something else, is
  refused when it is loaded.
- **A step** has a unique ``id``, a non-empty string that names one folder. Its ``kind`` is a word the job knows,
  and its ``config`` is what the job is handed, as the file.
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

A step's command is ``bash`` and a script in the step's folder (``step.sh``): one simple command, which a launch
line can put after anything. The script runs this module's own (``python -m hyperloom.workflow.fixed <job> <kind>
--config FILE --out DIR``), which holds ``needs`` and then calls the job. ``code_of`` is the flow's own exit code,
for a command that ends with one.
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
from string import Formatter

from hyperloom.workflow.steps import HANDED_OVER, make_dirs, write_text
from hyperloom_common.checkout import import_roots
from hyperloom_common.jsonio import read_json_strict
from hyperloom_common.shared_storage import child_umask, write_shared_bytes

ENDED, FAILED = "ended", "failed"
#: The keys of a step's result that the run's state keeps, for a spec that lists none (``keep``).
KEEP = ("status",)
MODULE = "hyperloom.workflow.fixed"
UTF8 = "utf-8"
#: What a step's job may leave in the step's folder: its result, as a JSON file.
RESULT = "result.json"
#: What a step's command runs, in the step's folder: the step as a shell script.
SCRIPT = "step.sh"
#: The script's mode on shared storage: whoever runs the step reads it, and the next account that launches the
#: step replaces it whole. It is executed, so it is never the group's to write. Anywhere else the umask masks it.
SCRIPT_MODE = 0o644
#: The module that runs the steps of a spec that names none: the tree's own job kinds.
DEFAULT_JOB = "hyperloom.workflow.kinds"
_MODULE_NAME = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")


def load_spec(path: str | Path) -> dict:
    path = Path(path)
    try:
        spec = read_json_strict(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path}: cannot read the flow as JSON: {exc}") from exc
    if not isinstance(spec, dict):
        raise SystemExit(f"{path}: a flow of fixed steps is a JSON object, with its steps under `steps`")
    job = spec.setdefault("job", DEFAULT_JOB)
    if not isinstance(job, str) or not _MODULE_NAME.fullmatch(job):
        raise SystemExit(f"{path}: a flow of fixed steps names the module that runs its steps (`job`)")
    keep = spec.get("keep", list(KEEP))
    if not isinstance(keep, list) or not all(isinstance(key, str) for key in keep):
        raise SystemExit(f"{path}: `keep` lists the keys of a step's result that the run's state keeps")
    _check_launches(path, spec)
    _check_job_hours(path, spec.get("measure", {}))
    if spec.setdefault("handover", "stop") not in ("stop", "again"):
        raise SystemExit(f"{path}: `handover` must be 'stop' or 'again'")
    workdir = spec.get("workdir", "run")
    if not isinstance(workdir, str) or not workdir.strip():
        raise SystemExit(f"{path}: `workdir` must be a non-empty path string")
    try:
        spec["_workdir"] = str((path.parent / workdir).resolve())
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"{path}: cannot resolve `workdir`: {exc}") from exc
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


def _record_name(value: object) -> bool:
    """Nodes and step IDs go into filenames; the driver strips whitespace when it reads a claim's job ID."""
    return isinstance(value, str) and bool(value) and value == value.strip() and "/" not in value and "\0" not in value


def _check_launches(path: Path, spec: dict) -> None:
    nodes = spec.get("nodes")
    if not isinstance(nodes, list) or not nodes or not all(_record_name(node) for node in nodes):
        raise SystemExit(f"{path}: a flow names the nodes its steps may run on (`nodes`), a list of names without '/'")
    if "launch" in spec:
        _check_line(path, "launch", spec["launch"])
    overrides = spec.get("launch_by_node", {})
    if not isinstance(overrides, dict):
        raise SystemExit(f"{path}: `launch_by_node` maps node names to launch lines")
    for node, line in overrides.items():
        _check_line(path, f"launch_by_node.{node}", line)


def _check_line(path: Path, key: str, line: object) -> None:
    why = f"{path}: `{key}` must be a launch line with {{command}} and optionally {{node}}"
    if not isinstance(line, str) or "\0" in line:
        raise SystemExit(why)
    has_command = False
    try:
        for _, field, fmt, conversion in Formatter().parse(line):
            if field is None:
                continue
            if field not in ("command", "node") or fmt or conversion:
                raise SystemExit(why)
            if field == "command":
                has_command = True
    except ValueError as exc:
        raise SystemExit(f"{why}: {exc}") from exc
    if not has_command:
        raise SystemExit(why)


def _check_job_hours(path: Path, measure: object) -> None:
    if not isinstance(measure, dict):
        raise SystemExit(f"{path}: `measure` must be a JSON object")
    hours = measure.get("job_hours", {})
    if not isinstance(hours, dict) or not all(
        type(limit) in (int, float) and 0 < limit <= sys.float_info.max for limit in hours.values()
    ):
        raise SystemExit(f"{path}: `measure.job_hours` maps step kinds to positive, finite numbers of hours")


def _listed(path: Path, listed: object) -> list[dict]:
    """The steps a spec lists, checked: each with an ``id`` of its own, a ``kind``, a ``config``, and a ``needs``
    that names a step before it."""
    if not isinstance(listed, list) or not listed:
        raise SystemExit(f"{path}: a flow of fixed steps lists them (`steps`)")
    earlier: set[str] = set()
    for index, step in enumerate(listed):
        if not isinstance(step, dict):
            raise SystemExit(f"{path}: steps[{index}] must be a JSON object")
        step_id = step.get("id")
        if not _record_name(step_id) or step_id in earlier:
            raise SystemExit(f"{path}: steps[{index}] must have an `id` of its own, a non-empty string without '/'")
        if not isinstance(step.get("kind"), str) or not step["kind"].strip():
            raise SystemExit(f"{path}: step {step_id} has no `kind`, the word its job is called with")
        if not isinstance(step.get("config"), dict):
            raise SystemExit(f"{path}: step {step_id} has no `config`, the config of its job")
        if "needs" in step and (not isinstance(step["needs"], str) or step["needs"] not in earlier):
            raise SystemExit(f"{path}: step {step_id} needs {step['needs']!r}, which is no step before it")
        earlier.add(step_id)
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
    """What a step is handed before it starts: its job's config, as a file in its folder, and the script its
    command runs (:data:`SCRIPT`). For a step that needs another, the config also names that one's folder
    (``_needs``), where the step finds how it ended."""
    out = job_dir(spec, job)
    make_dirs(out)
    ids = [block["id"] for block in spec["_flow"]]
    block = spec["_flow"][ids.index(job["point"])]
    config = dict(block["config"])
    if "needs" in block:
        config["_needs"] = str(job_dir(spec, {"id": f"s{ids.index(block['needs'])}-{block['needs']}"}))
    write_text(out / "config.json", json.dumps(config, indent=2) + "\n")
    write_shared_bytes(out / SCRIPT, _script(spec, job).encode(UTF8), mode=SCRIPT_MODE)


def argv_of(spec: dict, job: dict) -> list[str]:
    """The arguments of a step, after ``python -m hyperloom.workflow.fixed``: the job's module, then what the job
    itself is called with."""
    out = job_dir(spec, job)
    return [spec["job"], job["kind"], *_for_job(out / "config.json", out)]


def _for_job(config, out) -> list[str]:
    """What a job is called with after its kind: the step's config, and the step's folder."""
    return ["--config", str(config), "--out", str(out)]


def command_of(spec: dict, state: dict, job: dict) -> str:
    """A step's command: ``bash`` and the step's script (:data:`SCRIPT`, which :func:`note_file` left in the
    step's folder).

    It is one simple command, so a launch line may put anything before it: with ``ssh {node} {command}`` or a
    queue's client the whole step runs where the line takes it. A command of several parts, pasted into such a
    line, would be cut at its first ``;``: the line's program would get the first part, and the rest would run on
    the machine that launched it."""
    return f"bash {shlex.quote(str(job_dir(spec, job) / SCRIPT))}"


def _script(spec: dict, job: dict) -> str:
    """A step's script: its job, by the Python that runs this and from this tree, its output in the step's
    ``job.log`` and its exit code in ``rc``.

    From this tree: the job imports every package of the app, so its path begins with each folder this tree holds
    them in, this package's own first (:func:`~hyperloom_common.checkout.import_roots`), ahead of the path the
    step's shell has.

    The shell that runs it outlives SIGTERM and SIGINT: a stop is sent to the step's whole process group, and a
    job that ends in its own way (it ends the round it is in, and stops what it started) must still have its code
    written. A shell with a handler runs it only once its command has ended, and the job is the shell's own
    command, with no shell between them that the signal would end.

    Where the step's folder is shared storage the script sets the umask that leaves what the step makes there the
    group's: the launch line may start it on another machine, under an account's own umask."""
    out = job_dir(spec, job)
    q = shlex.quote(str(out))
    roots = shlex.quote(":".join(str(root) for root in import_roots(Path(__file__).resolve().parents[1])))
    words = " ".join(shlex.quote(word) for word in (sys.executable, "-m", MODULE, *argv_of(spec, job)))
    shared = child_umask(out)
    lines = [
        *([f"umask {shared:04o}"] if shared >= 0 else []),
        "trap : TERM INT",
        f"{{ PYTHONPATH={roots}${{PYTHONPATH:+:$PYTHONPATH}} {words} ; }} > {q}/job.log 2>&1",
        f"echo $? > {q}/rc.tmp && mv {q}/rc.tmp {q}/rc",
    ]
    return "\n".join(lines) + "\n"


def collect(spec: dict, job: dict) -> dict:
    out = job_dir(spec, job)
    if not (out / "rc").is_file():
        return {}
    got = {"rc": int((out / "rc").read_text().strip() or 1)}
    if (out / RESULT).is_file():
        try:
            left = json.loads((out / RESULT).read_text(encoding=UTF8))
        except ValueError:
            left = None  # a result that does not read as JSON adds nothing: the step is booked by its exit code
        if isinstance(left, dict):  # and so does one that is JSON and no object
            got.update(left)
    return got


def book(spec: dict, state: dict, job: dict, got: dict) -> None:
    """How a step ended, in short. What it left in full stays in its folder (``result.json``)."""
    code = got.get("rc", 1)
    job["state"] = ENDED if code == 0 else FAILED
    short = {key: got[key] for key in spec.get("keep", KEEP) if key in got}
    job["result"] = {"rc": code, **short}
    state["steps"][job["point"]] = {"rc": code, **short, "out": str(job_dir(spec, job))}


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
    write_text(out / RESULT, json.dumps({**result, "not_run": why}, indent=2) + "\n")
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
    make_dirs(out)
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


if __name__ == "__main__":
    sys.exit(main())
