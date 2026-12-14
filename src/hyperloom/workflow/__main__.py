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


def _run(flow: steps.Flow, a: argparse.Namespace) -> int:
    code = driver.run(flow, a.poll)
    if code == 0:  # a stop on the way says why; the end says where the workflow stands
        print(f"The workflow is done: {len(flow.blocks)} block(s) booked.")
        print()
        steps.status(flow)
    return code


def _go(flow: steps.Flow, a: argparse.Namespace) -> int:
    go = flow.workdir / "go" / f"round{a.round}"
    go.parent.mkdir(parents=True, exist_ok=True)
    go.write_text(f"{steps.now()} {' '.join(a.words)}\n", encoding=steps.UTF8)
    print(f"round {a.round}: go-ahead written ({go})")
    return 0


#: The commands: the arguments of each after the spec, and how it is run from them.
_COMMANDS = {
    "run": (
        [("--poll", {"type": float, "default": steps.POLL_S, "help": "seconds between two looks at a running job"})],
        _run,
    ),
    "status": ([("--json", {"action": "store_true"})], lambda flow, a: steps.status(flow, a.json)),
    "go": (
        [("round", {"type": int}), ("words", {"nargs": "+", "help": "who gives the go-ahead, and a word why"})],
        _go,
    ),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hyperloom.workflow", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, (arguments, _) in _COMMANDS.items():
        p = sub.add_parser(name)
        p.add_argument("spec")
        p.add_argument("--planner", default=None, help=f"a module name or a .py path; else ${planner.ENV}")
        for argument, how in arguments:
            p.add_argument(argument, **how)
    a = ap.parse_args(argv)
    return _COMMANDS[a.command][1](steps.load(a.spec, a.planner), a)


if __name__ == "__main__":
    sys.exit(main())
