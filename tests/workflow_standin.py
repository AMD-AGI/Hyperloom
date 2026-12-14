# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A stand-in planner for the runner's tests: the least a planner can be (``hyperloom/workflow/planner.py``).

Its spec is JSON. A block names its points; each point gets one ``work`` job, and with ``close: true`` a ``close``
job after it, on its node. A ``merge`` block is a ``prepare`` job, then one ``work`` job a point after it. A job
leaves ``{"value": x}``; a point is done when a job read it at the spec's ``target`` or above.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

ENDED, FAILED = "ended", "failed"
JOB_HOURS = {"work": 1.0, "close": 1.0, "prepare": 1.0}


def load_spec(path) -> dict:
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["_workdir"] = str((path.parent / spec.get("workdir", "runs")).resolve())
    if "state" in spec:  # a planner that keeps a state file of its own names it
        spec["_state"] = str(path.parent / spec["state"])
    if "flow" not in spec:  # no blocks of its own: the fixed steps, ``steps`` and ``plan``
        return spec
    rnd, flow = 1, []
    for block in spec["flow"]:
        rnd = block.get("round", rnd)
        flow.append({**block, "round": rnd})
    spec["_flow"] = flow
    return spec


#: The fixed steps' rounds. A spec without ``flow`` names the points of each fixed step: ``fixed: {ONE: [...]}``.
ROUND = {"ONE": 1, "TWO": 2}


def steps(spec: dict) -> tuple[str, ...]:
    return (*spec["fixed"], "DONE")


def plan(spec: dict, state: dict, k: int) -> list[dict]:
    name = steps(spec)[k]
    return [
        {
            "id": f"s{k}-{name.lower()}-{i:03d}-{point}",
            "kind": "work",
            "point": point,
            "name": name,
            "round": ROUND.get(name, 0),
        }
        for i, point in enumerate(spec["fixed"][name])
    ]


def new_state(spec: dict) -> dict:
    return {
        "run": "run",
        "step": 0,
        "jobs": [],
        "readings": [],
        "log": [],
        "tree": None,
        "candidate": None,
        "learned": [],
    }


def block_hash(block: dict) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()[:16]


def job_dir(spec: dict, job: dict) -> Path:
    return Path(spec["_workdir"]) / "run" / job["id"]


def plan_block(spec: dict, state: dict, k: int) -> list[dict]:
    block, jobs = spec["_flow"][k], []

    def add(kind: str, point: str, **more) -> str:
        jobs.append(
            {
                "id": f"s{k}-{block['id']}-{len(jobs):03d}-{point}",
                "kind": kind,
                "point": point,
                "name": block["id"],
                "round": block["round"],
                **more,
            }
        )
        return jobs[-1]["id"]

    if block["block"] == "merge":
        add("prepare", "all")
        for point in block["points"]:
            add("work", point, after="prepare")
        return jobs
    for point in block["points"]:  # a block may name its jobs' kind, and so their command: ``kind``
        first = add(block.get("kind", "work"), point, **({"node": block["node"]} if block.get("node") else {}))
        if block.get("close"):
            add("close", point, of=first)
    return jobs


def note_file(spec: dict, job: dict) -> None:
    out = job_dir(spec, job)
    out.mkdir(parents=True, exist_ok=True)
    (out / "note.json").write_text(json.dumps({"for": job["id"]}))


def command_of(spec: dict, state: dict, job: dict) -> str:
    out = job_dir(spec, job)
    q = shlex.quote(str(out))
    cmd = spec["commands"][job["kind"]].format(out=out, point=job["point"], tree=state.get("candidate") or "")
    return f"mkdir -p {q} && ( {cmd} ) > {q}/job.log 2>&1; echo $? > {q}/rc.tmp && mv {q}/rc.tmp {q}/rc"


def collect(spec: dict, job: dict) -> dict:
    out = job_dir(spec, job)
    if not (out / "rc").is_file():
        return {}
    got = {"rc": int((out / "rc").read_text().strip() or 1)}
    if (out / "result.json").is_file():
        got.update(json.loads((out / "result.json").read_text()))
    return got


def book(spec: dict, state: dict, job: dict, got: dict) -> None:
    job["state"] = ENDED if got.get("rc", 1) == 0 else FAILED
    job["result"] = got
    if job["state"] != ENDED:
        return
    if job["kind"] == "prepare":
        state["candidate"] = got.get("tree")
    elif "value" in got or "total" in got:  # a fake job's value, or a reading's first number
        value = got["value"] if "value" in got else got["total"]
        state["readings"].append({"job": job["id"], "point": job["point"], "value": value})


def accept_merge(spec: dict, state: dict, k: int) -> str:
    block = spec["_flow"][k]
    bad = [
        j["point"] for j in state["jobs"] if j["name"] == block["id"] and j["kind"] == "work" and j["state"] != ENDED
    ]
    if bad or not state.get("candidate"):
        return f"merge {block['id']} rejected: {', '.join(bad) or 'no tree'}"
    state["tree"] = state["candidate"]
    return ""


def learn(spec: dict, state: dict, k: int, name: str | None = None, kind: str | None = None) -> None:
    state["learned"].append(name or steps(spec)[k])  # a fixed step is known by its number


def write_lists(spec: dict, state: dict) -> None:
    (Path(spec["_workdir"]) / "learned.md").write_text("\n".join(state["learned"]) + "\n")


def notes(spec: dict, state: dict, k: int, extra: str = "", name: str | None = None) -> None:
    (Path(spec["_workdir"]) / f"notes-{k}.md").write_text(f"## {name}\n{extra}\n")


def status(spec: dict, state: dict) -> dict:
    lists = [b.get("points", []) for b in spec["_flow"]] if "_flow" in spec else list(spec["fixed"].values())
    points = sorted({p for one in lists for p in one})
    done = {r["point"] for r in state["readings"] if r["value"] >= spec.get("target", 2.0)}
    return {"of": len(points), "beaten_or_on_par": len(done & set(points)), "points": points}


def render(st: dict, title: str = "") -> str:
    return f"{title}: {st['beaten_or_on_par']}/{st['of']} points done"
