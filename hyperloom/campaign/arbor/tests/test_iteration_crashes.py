# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An iteration that is stopped part-way, and what the session holds once the run goes on.

Through the real driver, as arbor/tests/test_iteration_exits.py runs it: each kind of iteration (a KEEP, a REVERT, one
not measured, one whose agent changed nothing) is stopped once after each of its steps (the commit, the bench, the
booking, the tree), each way a run stops (Arbor's own code raises and the driver goes on; the process dies and is
started again; under a host, a SIGTERM and a new start). One more iteration then runs, and the session is held to what
must be true whenever nothing is in flight:

- **I1** the workspace is the kept tree;
- **I2** the kept tree holds no change that no KEEP booked;
- **I3** every attempt that committed a candidate has a row;
- **I4** no row is decided on another attempt's evidence;
- **I5** no iteration number is booked twice;
- **I6** every NOT MEASURED candidate is in the revisit queue.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor import component
from arbor.execute import kept
from arbor.policy import claude_loop
from arbor.tests.test_iteration_exits import Turn, _git, rows, run, state, stub, world

KINDS = {
    "keep": dict(edit="x = 2", bench={"tput": 110.0}, bench_out="METRIC: 110"),
    "revert": dict(edit="x = 2", bench={"tput": 90.0}, bench_out="METRIC: 90"),
    "not_measured": dict(edit="x = 2", bench=None, bench_out="METRIC: 101"),
    "no_change": dict(edit=None),
}
STEPS = ("commit", "bench", "book", "tree")
HOWS = ("raise", "death", "sigterm")
AFTER = Turn(edit="x = 9", bench={"tput": 80.0}, bench_out="METRIC: 80")  # the iteration after: a measured REVERT


class Died(BaseException):
    """The process dies here: no handler of the driver's runs for it."""


def _stopper(how: str):
    return {"raise": RuntimeError("Arbor's own code raised here"), "death": Died(), "sigterm": component.Terminated()}[
        how
    ]


def _trip(monkeypatch, cur: dict, step: str, how: str) -> None:
    """Stop the first iteration once, after ``step``: at the seam the harness goes through next."""
    fired: list = []

    def once(real):
        def seam(*a, **k):
            if cur["n"] == 1 and not fired:
                fired.append(1)
                raise _stopper(how)
            return real(*a, **k)

        return seam

    if step == "commit":  # the lease read before the server starts: the change is committed, nothing served
        # Each part's own name is wrapped: it is the stub's stand-in there, and the package's entry holds the real one.
        monkeypatch.setattr(
            claude_loop.restarts, "_lease_held_after_stop", once(claude_loop.restarts._lease_held_after_stop)
        )
        monkeypatch.setattr(claude_loop.serve, "_lease_held_after_stop", once(claude_loop.serve._lease_held_after_stop))
    elif step == "bench":  # the correctness check: the bench has written its output
        from arbor.execute import bench as bench_mod

        monkeypatch.setattr(bench_mod, "run_correctness", once(bench_mod.run_correctness))
    elif step == "book":  # the row is saved; the tree is not yet what the verdict says
        monkeypatch.setattr(claude_loop.booking, "_safe_revert", once(claude_loop.booking._safe_revert))
        monkeypatch.setattr(claude_loop.judge, "_safe_revert", once(claude_loop.judge._safe_revert))
        monkeypatch.setattr(kept, "after_pass", once(kept.after_pass))
    else:  # the tree is done; the pass's last bookkeeping is not
        from arbor.directions import revisit

        monkeypatch.setattr(revisit, "close", once(revisit.close))


def _invariants(session: Path, ws: Path, turns: dict[str, Turn]) -> list[str]:
    """What the session breaks of I1-I6. ``turns``: each attempt's script by the change it made (``x = N``)."""
    bad = []
    gate = [r for r in state(session)["lessons"] if r.get("verdict")]
    point = kept.load(session) or {}
    tree = (ws / "serve.py").read_text().strip()
    kept_tree = _git(ws, "show", f"{point.get('workspace')}:serve.py").strip()
    if tree != kept_tree or _git(ws, "status", "--porcelain", "--", "serve.py").strip():
        bad.append(f"I1 the workspace ({tree}) is not the kept tree ({kept_tree})")
    keeps = [r["change"] for r in gate if r["decision"] == "KEEP"]
    if kept_tree != (keeps[-1] if keeps else "x = 1"):
        bad.append(f"I2 the kept tree holds {kept_tree}, and the KEEPs are {keeps}")
    committed = {
        line.split(": ", 1)[1]
        for line in _git(ws, "log", "--format=%s").splitlines()
        if line.startswith("iter-") and ": " in line
    }
    booked = {r["change"] for r in gate}
    if committed - booked:
        bad.append(f"I3 committed and never booked: {sorted(committed - booked)}")
    for r in gate:
        own = turns.get(r["change"])
        if (
            r["decision"] in ("KEEP", "REVERT")
            and r.get("metric")
            and own is not None
            and r["metric"] != (own.bench or {}).get("tput")
        ):
            bad.append(
                f"I4 iteration {r['iteration']} ({r['change']}) is booked {r['metric']}, not its own bench's "
                f"{(own.bench or {}).get('tput')}"
            )
    numbers = [r["iteration"] for r in gate]
    if len(numbers) != len(set(numbers)):
        bad.append(f"I5 an iteration number is booked twice: {numbers}")
    try:
        queue = {e["iteration"] for e in json.loads((session / "invalids.json").read_text())}
    except (OSError, ValueError):
        queue = set()
    unqueued = [
        r["iteration"]
        for r in gate
        if r["verdict"] == "NOT_MEASURED" and r["change"] in committed and r["iteration"] not in queue
    ]
    if unqueued:
        bad.append(f"I6 NOT MEASURED candidates not in the revisit queue: iterations {unqueued}")
    return bad


CASES = [
    (kind, step, how)
    for kind in KINDS
    for step in STEPS
    for how in HOWS
    if not (kind == "no_change" and step in ("commit", "bench"))
]


@pytest.mark.parametrize("kind,step,how", CASES, ids=[f"{k}-{s}-{h}" for k, s, h in CASES])
def test_a_stopped_iteration_leaves_a_session_the_run_can_go_on_from(tmp_path, monkeypatch, kind, step, how):
    cfg, session, ws = world(tmp_path, component_mode=how == "sigterm")
    first = Turn(**KINDS[kind])
    # A stop the driver survives (``raise``) may run the first iteration's number again: its retry is a clean one.
    retry = Turn(edit="x = 5", bench={"tput": 70.0}, bench_out="METRIC: 70")
    cur = stub(monkeypatch, ws, session, [first, retry, AFTER, Turn(edit="x = 8")])
    _trip(monkeypatch, cur, step, how)

    turns = {t.edit: t for t in (first, retry, AFTER) if t.edit}
    if how == "raise":  # the driver lives: it books what it can and runs the next pass
        assert run(cfg, 2) == 0
    else:
        if how == "death":
            with pytest.raises(Died):
                run(cfg, 2)
        else:
            assert run(cfg, 2) == 0
        # The next start's recovery alone (no pass fits): the session is whole before anything else runs.
        assert run(cfg, 1) == 0
        assert _invariants(session, ws, turns) == [], "after the recovery"
    done = max((r["iteration"] for r in rows_all(session)), default=0)
    assert run(cfg, done + 1) == 0, "the run goes on from what the stop left"

    assert _invariants(session, ws, turns) == []
    numbers = [r["iteration"] for r in rows_all(session)]
    assert numbers == sorted(set(numbers)) and numbers[0] == 1, "each number once, none skipped at the start"


def rows_all(session: Path) -> list[dict]:
    return [r for n in range(1, 9) for r in rows(session, n)]
