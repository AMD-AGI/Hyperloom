# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a workflow, look at it, or give a round its go-ahead.

    python -m hyperloom.workflow run    <spec> [--planner P] [--poll SECONDS]     drive it; start it again to resume
    python -m hyperloom.workflow status <spec> [--planner P] [--json]             how far it is, and what runs now
    python -m hyperloom.workflow go     <spec> <round> <who and why...>           a round's go-ahead

``run`` exits 0 when the workflow is done, and then prints where it stands; 2 when a started block was changed,
3 when it waits for a go-ahead, 4 when another driver holds the workdir and 6 when no node is left for the jobs
that wait. The planner is a module name or the path of a ``.py`` file; without ``--planner`` it is what
``HYPERLOOM_WORKFLOW_PLANNER`` names.
"""

from __future__ import annotations

import argparse
import sys

from hyperloom.workflow import driver, planner, steps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hyperloom.workflow", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "status", "go"):
        p = sub.add_parser(name)
        p.add_argument("spec")
        p.add_argument("--planner", default=None, help=f"a module name or a .py path; else ${planner.ENV}")
        if name == "run":
            p.add_argument("--poll", type=float, default=30.0, help="seconds between two looks at a running job")
        if name == "status":
            p.add_argument("--json", action="store_true")
        if name == "go":
            p.add_argument("round", type=int)
            p.add_argument("words", nargs="+", help="who gives the go-ahead, and a word why")
    a = ap.parse_args(argv)
    flow = steps.load(a.spec, a.planner)
    if a.command == "run":
        code = driver.run(flow, a.poll)
        if code == 0:  # a stop on the way says why; the end says where the workflow stands
            print(f"The workflow is done: {len(flow.blocks)} block(s) booked.")
            print()
            steps.status(flow)
        return code
    if a.command == "status":
        return steps.status(flow, a.json)
    go = flow.workdir / "go" / f"round{a.round}"
    go.parent.mkdir(parents=True, exist_ok=True)
    go.write_text(f"{steps.now()} {' '.join(a.words)}\n", encoding="utf-8")
    print(f"round {a.round}: go-ahead written ({go})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
