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
  campaign, a reading, a sweep, an accuracy check, a merge), and its ``config`` is that job's config.
- **The steps run in their order,** one after the other, each a block of one job. A step that failed does not
  stop the ones after it: each stands for itself, and the run's state says how each ended (``steps``).
- **A step may need earlier ones** (``needs``, a step's ``id`` or a list of them): when one of them did not end
  with 0, the step does not run. Its job leaves the result of the first such step as its own, and ends with
  that step's exit code. So the parts of one piece of work, listed as steps, end together when the first of
  them is refused.
- **A step that was started is not changed:** the runner refuses a spec whose started step has another kind or
  config. Start a new workdir for another request.
- **A step may hand itself over** (exit 75), as any job of the runner may: it is launched again and goes on.
- **A merge** adds what one campaign kept (``add``, its session) onto what another kept (``onto``), in a session
  of its own (``session_dir``), which later steps name: a campaign as its ``start``, the next merge as its base.
  The flow is held to these when it is loaded (:func:`merges`), a session's name taken with its spelling made
  one and no file read:

  - the merge's two sessions are those of campaigns or merges before it, each campaign among them says what it
    starts from (``start``: ``installed``, or a session), and the merge needs the last step on each; the point
    it names, where it names one, is whole numbers of 1 or more;
  - the two started from the same tree, a merge's session counting as started where its base started, and
    neither started from the other;
  - a campaign that starts from a session of this flow needs the last step on it, which is before it;
  - a session that another step builds on (a campaign that starts from it, a merge that names it) is not carried
    on by a later campaign step, and a merge's own session is no campaign's.

  The merge's job is handed that start with its config.

``inline`` runs a step in the caller's own process in place of the spec's launch line.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import shlex
import sys
from pathlib import Path

from hyperloom.frontdoor import packages

ENDED, FAILED = "ended", "failed"
#: The jobs a step may be: the kinds of ``python -m hyperloom.workflow.job``.
KINDS = ("campaign", "reading", "sweep", "accuracy", "merge")
#: The bound of each kind of job, in hours; a spec's ``measure.job_hours`` says otherwise.
JOB_HOURS = {"campaign": 26.0, "reading": 2.0, "sweep": 26.0, "accuracy": 6.0, "merge": 4.0}
MODULE = "hyperloom.workflow.job"
#: What a campaign that begins on the tree as installed says as its ``start``.
INSTALLED = "installed"


def needed(step: dict) -> list[str]:
    """The ids of the steps a step needs, in the order it names them: ``needs`` is one id or a list of them."""
    needs = step.get("needs")
    if needs is None:
        return []
    return [needs] if isinstance(needs, str) else list(needs)


def _where(word: object) -> str | None:
    """A session as a flow file names it, its spelling made one (``/s/c8/`` is ``/s/c8``); ``None`` for what is no
    name. No file is read: a flow is held to what it says."""
    return posixpath.normpath(word) if isinstance(word, str) and word else None


class _Built:
    """What the steps of a flow make and build on, as far as the file says it: the sessions of its campaigns and
    its merges, taken step by step in the file's order. A refusal is a SystemExit that names the file and the step.
    """

    def __init__(self, path: Path, listed: list[dict]) -> None:
        self.path = path
        made = (_where(step["config"].get("session_dir")) for step in listed if step["kind"] in ("campaign", "merge"))
        #: Every session a step of the flow makes, wherever the step stands in the file.
        self.made = {session for session in made if session is not None}
        #: The first and the last step on each session so far, and what the session started from (``None``: not
        #: said).
        self.first: dict[str, str] = {}
        self.last: dict[str, str] = {}
        self.start: dict[str, str | None] = {}
        #: The step that built on a session first: a campaign that starts from it, or a merge that names it.
        self.used: dict[str, str] = {}
        self.merged: set[str] = set()

    def no(self, step: dict, why: str) -> SystemExit:
        return SystemExit(f"{self.path}: step {step['id']} {why}")

    def _said(self, step: dict) -> str | None:
        """What a campaign step says it starts from: the word for the tree as installed, a session, or ``None``."""
        if "start" not in step["config"]:
            return None
        said = step["config"]["start"]
        if not isinstance(said, str) or not said:
            raise self.no(step, f'names what it starts from as "{INSTALLED}" or a session')
        return said if said == INSTALLED else _where(said)

    def _starts_from(self, step: dict, said: str | None) -> None:
        """Hold a campaign that begins to the session it starts from, when a step of this flow makes that session:
        the last step on it is before the campaign and among what it needs. A session no step makes is from
        outside the flow."""
        if said in (None, INSTALLED):
            return
        if said in self.last:
            if self.last[said] not in needed(step):
                raise self.no(step, f"starts from what step {self.last[said]} leaves: name it in `needs`")
            self.used.setdefault(said, step["id"])
        elif said in self.made:
            raise self.no(step, f"starts from {said}, which a later step makes")

    def campaign(self, step: dict) -> None:
        """A campaign step: it begins a session, or carries on the one an earlier step began."""
        session, said = _where(step["config"].get("session_dir")), self._said(step)
        if session is None:
            return
        if session in self.merged:
            raise self.no(step, f"names {session}, a merge's session: a campaign has a session of its own")
        if said == session:
            raise self.no(step, "starts from its own session")
        if session not in self.last:
            self.first[session], self.start[session] = step["id"], said
            self._starts_from(step, said)
        elif session in self.used:
            raise self.no(
                step,
                f"carries on the campaign in {session}, which step {self.used[session]} builds on: "
                "a session that another step builds on is not carried on",
            )
        elif said not in (None, self.start[session]):
            raise self.no(
                step,
                f"carries on the campaign in {session}, which step {self.first[session]} began: "
                "it cannot name another `start`",
            )
        self.last[session] = step["id"]

    def _point(self, step: dict) -> None:
        """A merge's point, where the file gives one: ``conc``, ``isl`` and ``osl`` are whole numbers of 1 or more,
        which is what the front door takes; a quoted number would end the step when it starts."""
        for key in ("conc", "isl", "osl"):
            value = step["config"].get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise self.no(step, f"names `{key}` as {value!r}: a merge's point is whole numbers of 1 or more")

    def _same_start(self, step: dict, onto: str, add: str) -> None:
        if self.start[add] == onto or self.start[onto] == add:
            later, earlier = (add, onto) if self.start[add] == onto else (onto, add)
            raise self.no(
                step, f"merges {later} with {earlier}, which it started from and so holds already: build on {later}"
            )
        if self.start[onto] != self.start[add]:
            raise self.no(
                step,
                f"adds {add}, which started from {self.start[add]}, onto {onto}, which started from "
                f"{self.start[onto]}: a merge's two sessions start from the same tree",
            )

    def merge(self, step: dict) -> str:
        """A merge step; what it starts from, which is what its base started from."""
        config = step["config"]
        onto, add, own = (_where(config.get(key)) for key in ("onto", "add", "session_dir"))
        if onto is None or add is None or own is None or "start" in config:
            raise self.no(
                step,
                "is a merge: it names its base (`onto`), what it adds (`add`) and its own session (`session_dir`), "
                "a session each, and no `start`, which is its base's",
            )
        for key, session in (("onto", onto), ("add", add)):
            if session not in self.last:
                raise self.no(step, f"names {session} as its `{key}`: no campaign or merge before it")
            if self.start[session] is None:
                raise self.no(
                    step,
                    f"merges the campaign in {session}, which does not say what it starts from: "
                    f'give step {self.first[session]} a `start`, "{INSTALLED}" or a session',
                )
            if self.last[session] not in needed(step):
                raise self.no(step, f"merges what step {self.last[session]} leaves: name it in `needs`")
        if onto == add:
            raise self.no(step, f"adds {add} onto itself: a merge's base and what it adds differ")
        if own in self.last:
            raise self.no(
                step, f"names {own} as its own session, which step {self.last[own]} has: a merge's session is its own"
            )
        self._point(step)
        self._same_start(step, onto, add)
        for session in (onto, add):
            self.used.setdefault(session, step["id"])
        self.merged.add(own)
        self.first[own] = self.last[own] = step["id"]
        self.start[own] = self.start[onto]
        return str(self.start[onto])


def merges(path: Path, listed: list[dict]) -> dict[str, str]:
    """Hold a flow's campaigns and merges to each other, and return what each merge starts from, by its step's id.

    A session is made by a campaign or by a merge. A campaign's is carried on by a later campaign step on the same
    ``session_dir``, until another step builds on it. SystemExit with why, as :func:`load_spec` raises."""
    built, found = _Built(path, listed), {}
    for step in listed:
        if step["kind"] == "merge":
            found[step["id"]] = built.merge(step)
        elif step["kind"] == "campaign":
            built.campaign(step)
    return found


def _a_step(path: Path, step: dict, before: list[str]) -> None:
    """SystemExit with why for a listed step that is none: its kind, its config, and what it needs, which is among
    ``before``, the ids of the steps before it."""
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
        if one not in before:
            raise SystemExit(f"{path}: step {step['id']} needs {one!r}, which is no step before it")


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
        _a_step(path, step, ids[: ids.index(step["id"])])
    starts = merges(path, listed)
    spec["_workdir"] = str((path.parent / spec.get("workdir", "run")).resolve())
    spec["_flow"] = [
        {
            "id": step["id"],
            "block": step["kind"],
            "round": 1,
            "config": {**step["config"], "start": starts[step["id"]]} if step["id"] in starts else step["config"],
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
    }  # a merge's ``status`` is its addition's outcome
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
