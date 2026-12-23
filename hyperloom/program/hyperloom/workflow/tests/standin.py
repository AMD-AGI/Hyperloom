# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A stand-in planner for the runner's tests: the least a planner can be (``hyperloom/workflow/planner.py``).

Its spec is JSON. A block names its points, and each point gets one ``work`` job. A job leaves ``{"value": x}``; a
point is done when a job read it at the spec's ``target`` or above. A ``merge`` block's tree is taken when each of
its jobs ended well.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

ENDED, FAILED = "ended", "failed"
JOB_HOURS = {"work": 1.0}


def load_spec(path) -> dict:
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["_workdir"] = str((path.parent / spec.get("workdir", "runs")).resolve())
    spec["_flow"] = list(spec["flow"])
    return spec


def new_state(spec: dict) -> dict:
    return {"run": "run", "step": 0, "jobs": [], "readings": [], "log": [], "tree": None, "learned": []}


def block_hash(block: dict) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()[:16]


def job_dir(spec: dict, job: dict) -> Path:
    return Path(spec["_workdir"]) / "run" / job["id"]


def plan_block(spec: dict, state: dict, k: int) -> list[dict]:
    block = spec["_flow"][k]
    return [
        {"id": f"s{k}-{block['id']}-{i:03d}-{point}", "kind": "work", "point": point, "name": block["id"]}
        for i, point in enumerate(block["points"])
    ]


def note_file(spec: dict, job: dict) -> None:
    out = job_dir(spec, job)
    out.mkdir(parents=True, exist_ok=True)
    (out / "note.json").write_text(json.dumps({"for": job["id"]}))


def command_of(spec: dict, state: dict, job: dict) -> str:
    out = job_dir(spec, job)
    q = shlex.quote(str(out))
    cmd = spec["commands"][job["kind"]].format(out=out, point=job["point"])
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
    if job["state"] == ENDED and "value" in got:  # what a fake job of these tests leaves
        state["readings"].append({"job": job["id"], "point": job["point"], "value": got["value"]})


def accept_merge(spec: dict, state: dict, k: int) -> str:
    block = spec["_flow"][k]
    bad = [j["point"] for j in state["jobs"] if j["name"] == block["id"] and j["state"] != ENDED]
    if bad:
        return f"merge {block['id']} rejected: {', '.join(bad)}"
    state["tree"] = "merged"
    return ""


def learn(spec: dict, state: dict, k: int, name: str, kind: str) -> None:
    state["learned"].append(name)


def write_lists(spec: dict, state: dict) -> None:
    (Path(spec["_workdir"]) / "learned.md").write_text("\n".join(state["learned"]) + "\n")


def notes(spec: dict, state: dict, k: int, extra: str, name: str) -> None:
    (Path(spec["_workdir"]) / f"notes-{k}.md").write_text(f"## {name}\n{extra}\n")


def status(spec: dict, state: dict) -> dict:
    points = sorted({p for block in spec["_flow"] for p in block.get("points", [])})
    done = {r["point"] for r in state["readings"] if r["value"] >= spec.get("target", 2.0)}
    return {"of": len(points), "booked": len(done & set(points)), "points": points}


def render(st: dict, title: str = "") -> str:
    return f"{title}: {st['booked']}/{st['of']} points done"
