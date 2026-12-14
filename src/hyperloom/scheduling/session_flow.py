# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session as a flow: its phases are the blocks of a workflow (:mod:`hyperloom.workflow`), each one job that the
session awaits in its own process.

The runner keeps the record, in the session's directory (:attr:`SessionLayout.flow
<hyperloom.session.layout.SessionLayout.flow>`): which phase the session is in, and how each one ended. It decides
nothing about a session. This module is the flow's planner: one job a phase, in the phases' order, and no job for
the phases after the one that ended the session. A phase ends the session by leaving the stop reason as its result
(:func:`leave_ending`): a failed PRELUDE, a map that was asked for alone or was rejected, an EXPLORE with no card
left to measure on, and FINAL. A phase that a stop or an error cut has not ended: the record says it started, and
the runner would launch it again.

The PHASE rows of the decision log stay the session's own log: each phase writes its row itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from hyperloom.workflow import awaited, steps

PRELUDE, MAP, EXPLORE, FINAL = "prelude", "map", "explore", "final"
#: The phases a session's flow runs, in their order. CLOSE is not among them: it ends every run of the session's
#: process, whichever phase that run reached.
PHASES = (PRELUDE, MAP, EXPLORE, FINAL)
#: The flow's spec, in the folder of its record.
SPEC_FILE = "flow.json"
#: The one node of a session's flow: the session's own process.
NODE = "session"
#: What a phase that ended the session leaves in its folder: the stop reason, and the error when it has one.
RESULT = "result.json"
ENDED, FAILED = "ended", "failed"
#: A session bounds its phases itself, by its deadline: the runner stops none of them.
JOB_HOURS = dict.fromkeys(PHASES, math.inf)
_UTF8 = "utf-8"


def open_flow(directory: Path) -> steps.Flow:
    """The flow of the session whose record is, or is to be, in ``directory``. Its spec is written there once."""
    spec = directory / SPEC_FILE
    if not spec.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        spec.write_text(json.dumps({"phases": list(PHASES), "nodes": [NODE]}, indent=1) + "\n", encoding=_UTF8)
    return steps.load(spec, sys.modules[__name__])


def leave_ending(out: Path, reason: str, error: str = "") -> None:
    """Leave in a phase's folder that the phase ended the session, for ``reason`` (a stop reason's value)."""
    (out / RESULT).write_text(json.dumps({"ending": reason, "error": error}) + "\n", encoding=_UTF8)


def load_spec(path) -> dict:
    path = Path(path)
    spec = json.loads(path.read_text(encoding=_UTF8))
    spec["_workdir"] = str(path.parent.resolve())
    spec["_flow"] = [{"id": name, "block": name, "round": 1} for name in spec["phases"]]
    return spec


def new_state(spec: dict) -> dict:
    return {"step": 0, "jobs": [], "log": [], "candidate": None, "phases": {}, "ending": None}


def plan_block(spec: dict, state: dict, k: int) -> list[dict]:
    name = spec["_flow"][k]["id"]
    return [{"id": f"s{k}-{name}", "kind": name, "point": name, "name": name, "round": 1}]


def block_hash(block: dict) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()[:16]


def job_dir(spec: dict, job: dict) -> Path:
    return Path(spec["_workdir"]) / "phases" / job["id"]


def note_file(spec: dict, job: dict) -> None:
    job_dir(spec, job).mkdir(parents=True, exist_ok=True)  # a phase is handed nothing: it starts from the directory


def command_of(spec: dict, state: dict, job: dict) -> str:
    return awaited.command(job["kind"], job_dir(spec, job))


def collect(spec: dict, job: dict) -> dict:
    out = job_dir(spec, job)
    if not (out / awaited.RC).is_file():
        return {}
    got = {"rc": int((out / awaited.RC).read_text(encoding=_UTF8).strip() or 1)}
    if (out / RESULT).is_file():
        got.update(json.loads((out / RESULT).read_text(encoding=_UTF8)))
    return got


def book(spec: dict, state: dict, job: dict, got: dict) -> None:
    """How a phase ended. One that left an ending, or that failed, ended the session: the phases after it get no
    job."""
    code = got.get("rc", 1)
    how = {"rc": code, **{key: got[key] for key in ("ending", "error") if key in got}}
    job["state"] = ENDED if code == 0 else FAILED
    job["result"] = how
    state["phases"][job["point"]] = how
    if code != 0 or "ending" in got:
        state["ending"] = {"phase": job["point"], **how}


def accept_merge(spec: dict, state: dict, k: int) -> str:
    return ""  # a session's flow has no merge block: its merges are EXPLORE's own


def learn(spec: dict, state: dict, k: int, name: str | None = None, kind: str | None = None) -> None:
    return None


def write_lists(spec: dict, state: dict) -> None:
    return None


def notes(spec: dict, state: dict, k: int, extra: str = "", name: str | None = None) -> None:
    return None


def status(spec: dict, state: dict) -> dict:
    """How far the session is. The run is over once a phase ended the session: the runner then plans no job for
    the phases after it."""
    return {
        "of": 1,
        "beaten_or_on_par": 1 if state.get("ending") else 0,
        "phases": {name: (state.get("phases") or {}).get(name) for name in spec["phases"]},
        "ending": state.get("ending"),
    }


def render(st: dict, title: str = "") -> str:
    lines = [title] if title else []
    for name, how in st["phases"].items():
        lines.append(f"  {name}: " + ("not ended" if how is None else how.get("ending") or f"exit {how['rc']}"))
    ending = st["ending"]
    lines.append("the session has not ended" if ending is None else f"ended in {ending['phase']}")
    return "\n".join(lines)


__all__ = [
    "EXPLORE",
    "FINAL",
    "MAP",
    "PHASES",
    "PRELUDE",
    "leave_ending",
    "open_flow",
]
