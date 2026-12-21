# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session as a flow: its phases are the blocks of a workflow (:mod:`hyperloom.workflow`), each one job that the
session awaits in its own process.

The runner keeps the record, in the session's directory (:attr:`SessionLayout.flow
<hyperloom.session.layout.SessionLayout.flow>`): which phase the session is in, and how each one ended. It decides
nothing about a session. This module is the flow's planner.

- **A round** is the phases a run of the session goes through: PRELUDE, the map, EXPLORE and FINAL in the first,
  and the map, EXPLORE and FINAL in each round after it. One job a phase, in the phases' order.
- **A phase ends the session** by leaving the stop reason as its result (:func:`leave_ending`): a failed PRELUDE, a
  map that was asked for alone or was rejected, an EXPLORE with no card left to measure on, and FINAL. The phases
  after it in its round get no job, and the round is over.
- **A phase that a stop or an error cut has not ended.** The record says it started, and the session's next run
  goes on with it (:func:`standing`): the runner launches it again.
- **A phase that the end of a leg's time ended has not ended either.** Its job hands itself over, and the drive
  ends there (the spec says ``handover: stop``); the next leg's run launches it again. A session may run in any
  number of legs.
- **A session taken up again after its last round was over** runs the map, EXPLORE and FINAL again, as a round of
  their own (:func:`add_round`). So the record holds the session's whole course, however many runs it took.
- **A session that is to be swept** has one block more at the end of each round: its conc sweep (:data:`SWEEP`).
  It is not a phase: the session's own drive ends before it (:func:`sweep_is_next`), the session closes, and the
  command that ran the session runs the sweep over the closed session, as that block's job. A sweep that left
  points for want of time hands itself over, so the block stays pending and the next run goes on with it alone.
- **A close is booked too**, once CLOSE has written its report (:func:`leave_closed`): how the session ended,
  whether FINAL chose, and where the flow stood then. A run that goes on from a close withdraws it before it does
  anything else (:func:`withdraw_closed`), and its own CLOSE books the next. So a run that is killed inside CLOSE
  leaves no close of where the flow stands (:func:`closed`), whatever report an earlier run left beside it: the
  session did not close.

The PHASE rows of the decision log stay the session's own log: each phase writes its row itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

from hyperloom.workflow import awaited, steps

PRELUDE, MAP, EXPLORE, FINAL = "prelude", "map", "explore", "final"
#: The phases of a session's first round, in their order. CLOSE is not among them: it ends every run of the
#: session's process, whichever phase that run reached.
PHASES = (PRELUDE, MAP, EXPLORE, FINAL)
#: The phases of each round after the first: PRELUDE is the session's, once.
LATER = (MAP, EXPLORE, FINAL)
#: The block after a round's phases in a session that is to be swept: its conc sweep, run once the session closed.
#: Also the spec's key that says the session is to be swept.
SWEEP = "sweep"
#: The flow's spec, in the folder of its record.
SPEC_FILE = "flow.json"
#: The one node of a session's flow: the session's own process.
NODE = "session"
#: What a phase leaves in its folder: that it ended the session, or why EXPLORE ended.
RESULT = "result.json"
#: What CLOSE leaves in the folder of the flow's record once it has written its report (:func:`leave_closed`).
CLOSED = "closed.json"
ENDED, FAILED = "ended", "failed"
#: The bound of each kind of job, which the runner reads from its planner by this name. A session bounds its phases
#: itself, by its deadline, and a sweep its points: the runner stops none of them.
JOB_HOURS = dict.fromkeys((*PHASES, SWEEP), math.inf)
#: How often a job may hand itself over, which the runner reads from its planner by this name. A phase hands itself
#: over once a leg, and a session has as many legs as its time takes.
MAX_HANDOVERS = math.inf
#: The keys of a block's result that the flow's state keeps: of a phase, and of the sweep (how its report ended,
#: and how many points it left for want of time).
_KEPT = ("ending", "error", "explored", "swept", "left")
_UTF8 = "utf-8"


class Standing(NamedTuple):
    """Where a session's flow stands, for a run that takes the session up again: the phase that is next (``None``
    once the last round is over), and why EXPLORE of that round ended (``None`` while it has not)."""

    next: str | None
    explored: str | None


class Closed(NamedTuple):
    """A close of the session as CLOSE booked it in the flow: how many of the flow's blocks were booked when it
    wrote its report, which says where the flow stood then; the stop reason the report gives (its value); and
    whether FINAL chose."""

    booked: int
    ended: str
    chose: bool


def open_flow(directory: Path, swept: bool = False) -> steps.Flow:
    """The flow of the session whose record is, or is to be, in ``directory``. Its spec is written there once, with
    one round; ``swept`` says then whether the session is to be swept once it closed, which a later run reads from
    the spec."""
    spec = directory / SPEC_FILE
    if not spec.is_file():
        steps.make_dirs(directory)
        steps.write(spec, {"rounds": 1, "nodes": [NODE], "handover": "stop", **({SWEEP: True} if swept else {})})
    return steps.load(spec, sys.modules[__name__])


def add_round(flow: steps.Flow) -> steps.Flow:
    """``flow`` with one round more, for a session taken up again after its last round was over."""
    spec = flow.workdir / SPEC_FILE
    steps.write(spec, {**json.loads(spec.read_text(encoding=_UTF8)), "rounds": flow.spec["rounds"] + 1})
    return steps.load(spec, sys.modules[__name__])


def standing(flow: steps.Flow) -> Standing:
    """Where ``flow`` stands (:class:`Standing`), read from its record. A round that is over and has its sweep
    still to run stands at the sweep (:data:`SWEEP`)."""
    booked, state = steps.latest_state(flow)
    blocks = flow.blocks
    if booked < len(blocks) and blocks[booked]["block"] == SWEEP:
        return Standing(SWEEP, None)
    if booked >= len(blocks) or _over(state, blocks, blocks[booked]["round"]):
        return Standing(None, None)
    block = blocks[booked]
    explore = state["phases"].get(_block_id(EXPLORE, block["round"])) or {}
    return Standing(block["block"], explore.get("explored"))


def sweep_is_next(flow: steps.Flow) -> bool:
    """Whether the block ``flow`` goes on with is a sweep: the session's own drive ends there."""
    return standing(flow).next == SWEEP


def final_is_next(directory: Path) -> bool:
    """Whether the flow whose record is in ``directory`` stands at FINAL with its EXPLORE over: a run that takes the
    session up enters at FINAL alone, and a run that finishes the session runs that block's job. ``False`` where no
    flow is recorded there. Reads only."""
    if not (directory / SPEC_FILE).is_file():
        return False
    at = standing(open_flow(directory))
    return at.next == FINAL and at.explored is not None


def leave_ending(out: Path, reason: str, error: str = "") -> None:
    """Leave in a phase's folder that the phase ended the session, for ``reason`` (a stop reason's value)."""
    steps.write_text(out / RESULT, json.dumps({"ending": reason, "error": error}) + "\n")


def leave_explored(out: Path, reason: str) -> None:
    """Leave in EXPLORE's folder why EXPLORE ended (a stop reason's value), for a FINAL that a later run of the
    session's process runs."""
    steps.write_text(out / RESULT, json.dumps({"explored": reason}) + "\n")


def leave_swept(out: Path, status: str, left: int = 0) -> None:
    """Leave in the sweep's folder how a run of the sweep ended (its report's status, or why it did not run), and
    how many points it ``left`` for want of time."""
    steps.write_text(out / RESULT, json.dumps({"swept": status, "left": left}) + "\n")


def leave_closed(directory: Path, ended: str, chose: bool) -> None:
    """Book in the flow whose record is in ``directory`` that the session closed as the flow stands now: CLOSE has
    written its report, of a session that ended for ``ended`` (a stop reason's value) and whose FINAL chose, or
    did not. Each close replaces the one before it. Where no flow is recorded there, nothing is booked."""
    if (directory / SPEC_FILE).is_file():
        booked = steps.latest_state(open_flow(directory))[0]
        steps.write(directory / CLOSED, {"booked": booked, "ended": ended, "chose": chose})


def withdraw_closed(directory: Path) -> None:
    """Withdraw the close booked in the flow whose record is in ``directory``: a run of the session goes on from
    it, so the session is not closed again until that run's own CLOSE has booked the next.

    Not every run that goes on books a block before its CLOSE: a ``final-only`` over a round that ended with
    nothing chosen runs FINAL again, and the flow stands where it stood. The count of blocks a close holds would
    not tell that run's kill inside CLOSE from the close before it; the withdrawal does."""
    (directory / CLOSED).unlink(missing_ok=True)


def closed(flow: steps.Flow) -> Closed | None:
    """The close booked in ``flow``, when it is the close of where the flow stands now (:func:`leave_closed`).

    ``None`` where no close is booked: none was yet, or a run went on from it (:func:`withdraw_closed`) and wrote
    no report of its own. ``None`` too where the record cannot be read, and where a block was booked after it. The
    session is then not closed as it stands. Reads only."""
    try:
        record = steps.read(flow.workdir / CLOSED)
        close = Closed(int(record["booked"]), str(record["ended"]), bool(record["chose"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return close if close.booked == steps.latest_state(flow)[0] else None


def _block_id(name: str, number: int) -> str:
    return name if number == 1 else f"{name}-{number}"


def _job_id(k: int, block: dict) -> str:
    """The one job of block number ``k``."""
    return f"s{k}-{block['id']}"


def _ends(how: dict | None) -> bool:
    """Whether a phase that ended as ``how`` ended the session: it left an ending, or it failed."""
    return how is not None and (how["rc"] != 0 or "ending" in how)


def _over(state: dict, blocks: list[dict], number: int) -> bool:
    """Whether round ``number`` is over: a phase of it ended the session."""
    phases = state.get("phases") or {}
    return any(_ends(phases.get(block["id"])) for block in blocks if block["round"] == number)


def load_spec(path) -> dict:
    path = Path(path)
    spec = json.loads(path.read_text(encoding=_UTF8))
    spec["_workdir"] = str(path.parent.resolve())
    after = (SWEEP,) if spec.get(SWEEP) else ()
    spec["_flow"] = [
        {"id": _block_id(name, number), "block": name, "round": number}
        for number in range(1, int(spec["rounds"]) + 1)
        for name in (*(PHASES if number == 1 else LATER), *after)
    ]
    return spec


def new_state(spec: dict) -> dict:
    return {"step": 0, "jobs": [], "log": [], "candidate": None, "phases": {}}


def plan_block(spec: dict, state: dict, k: int) -> list[dict]:
    """The one job of block ``k``. A phase gets none once a phase before it ended the session; the sweep's turn
    comes only when its round is over, so it always has its job."""
    block = spec["_flow"][k]
    if block["block"] != SWEEP and _over(state, spec["_flow"], block["round"]):
        return []
    return [
        {
            "id": _job_id(k, block),
            "kind": block["block"],
            "point": block["id"],
            "name": block["id"],
            "round": block["round"],
        }
    ]


def block_hash(block: dict) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()[:16]


def job_dir(spec: dict, job: dict) -> Path:
    return Path(spec["_workdir"]) / "phases" / job["id"]


def note_file(spec: dict, job: dict) -> None:
    steps.make_dirs(job_dir(spec, job))  # a phase is handed nothing: it starts from the directory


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
    """How a phase ended, by its block's name."""
    code = got.get("rc", 1)
    how = {"rc": code, **{key: got[key] for key in _KEPT if key in got}}
    job["state"] = ENDED if code == 0 else FAILED
    job["result"] = how
    state["phases"][job["point"]] = how


def accept_merge(spec: dict, state: dict, k: int) -> str:
    return ""  # a session's flow has no merge block: its merges are EXPLORE's own


def learn(spec: dict, state: dict, k: int, name: str | None = None, kind: str | None = None) -> None:
    return None


def write_lists(spec: dict, state: dict) -> None:
    return None


def notes(spec: dict, state: dict, k: int, extra: str = "", name: str | None = None) -> None:
    return None


def status(spec: dict, state: dict) -> dict:
    """How far the session is: how each phase ended, and the phase that ended its last round, when one did. For
    the runner the flow is never over before its last block: a session taken up again may go on, or add a round."""
    phases, blocks = state.get("phases") or {}, spec["_flow"]
    last = [block["id"] for block in blocks if block["round"] == blocks[-1]["round"]]
    ended = next((name for name in last if _ends(phases.get(name))), None)
    return {
        "of": 1,
        "booked": 0,
        "phases": {block["id"]: phases.get(block["id"]) for block in blocks},
        "ending": None if ended is None else {"phase": ended, **phases[ended]},
    }


def render(st: dict, title: str = "") -> str:
    lines = [title] if title else []
    for name, how in st["phases"].items():
        told = None if how is None else how.get("ending") or how.get("explored") or how.get("swept")
        said = "not ended" if how is None else told or f"exit {how['rc']}"
        lines.append(f"  {name}: {said}")
    ending = st["ending"]
    lines.append("the session has not ended" if ending is None else f"ended in {ending['phase']}")
    return "\n".join(lines)


__all__ = [
    "CLOSED",
    "EXPLORE",
    "FINAL",
    "JOB_HOURS",
    "MAP",
    "MAX_HANDOVERS",
    "PHASES",
    "PRELUDE",
    "SWEEP",
    "Closed",
    "Standing",
    "add_round",
    "closed",
    "final_is_next",
    "leave_closed",
    "leave_ending",
    "leave_explored",
    "leave_swept",
    "open_flow",
    "standing",
    "sweep_is_next",
    "withdraw_closed",
]
