# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a workflow, or look at it.

    python -m hyperloom.workflow run    <spec> --planner P [--poll SECONDS]     drive it; start it again to resume
    python -m hyperloom.workflow status <spec> --planner P [--json]             how far it is, and what runs now

``run`` exits 0 when the workflow is done, and then prints where it stands; 2 when a started block was changed,
3 when only the program that wrote the record can drive the flow (a session's is one: ``hyperloom run --resume``),
4 when another driver holds the workdir and 6 when no node is left for the jobs that wait. The planner is named
by its module (``hyperloom.scheduling.session_flow`` for a session's flow).
"""

from __future__ import annotations

import argparse
import sys

from hyperloom.workflow import driver, steps


def _run(flow: steps.Flow, a: argparse.Namespace) -> int:
    code = driver.run(flow, a.poll)
    if code == 0:  # a stop on the way says why; the end says where the workflow stands
        print(f"The workflow is done: {len(flow.blocks)} block(s) booked.")
        print()
        steps.status(flow)
    return code


#: The commands: the arguments of each after the spec, and how it is run from them.
_COMMANDS = {
    "run": (
        [("--poll", {"type": float, "default": steps.POLL_S, "help": "seconds between two looks at a running job"})],
        _run,
    ),
    "status": ([("--json", {"action": "store_true"})], lambda flow, a: steps.status(flow, a.json)),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hyperloom.workflow", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, (arguments, _) in _COMMANDS.items():
        p = sub.add_parser(name)
        p.add_argument("spec")
        p.add_argument("--planner", required=True, help="the module that is the workflow's planner")
        for argument, how in arguments:
            p.add_argument(argument, **how)
    a = ap.parse_args(argv)
    return _COMMANDS[a.command][1](steps.load(a.spec, a.planner), a)


if __name__ == "__main__":
    sys.exit(main())
