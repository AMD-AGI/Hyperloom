# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom workflow``: run a flow of steps, look at one, or give a round its go-ahead.

    hyperloom workflow run    FLOW [--poll SECONDS] [--planner P]    run the steps; start it again to carry it on
    hyperloom workflow status FLOW [--json] [--planner P]            how far it is, and what runs now
    hyperloom workflow go     FLOW ROUND WHO AND WHY...              a round's go-ahead, for a flow that waits for one

``FLOW`` is a JSON file that lists steps, each one Hyperloom command (``kinds.py`` says what a step of each kind
takes and leaves). A session that starts from an enablement's base launch, and is swept after it closed:

    {"workdir": "run",
     "nodes": ["here"],
     "launch": "{command}",
     "steps": [
       {"id": "repair", "kind": "enablement",
        "config": {"argv": ["--model", "/models/m"], "enablement_out": "/data/repair"}},
       {"id": "session", "kind": "session", "needs": "repair",
        "config": {"argv": ["--model", "/models/m", "--reference-script", "/data/repair/handover/base_launch.json"]}},
       {"id": "sweep", "kind": "sweep", "needs": "session", "config": {}}]}

- **The steps run in their order,** each once, on the nodes the flow names, each by the flow's launch line. A step
  that ``needs`` an earlier one does not run when that one failed.
- **A run is carried on, not begun again:** ``run`` on a flow that was cut finds every step's record. A step that
  ended is not run again, and one that was running is looked at.
- **A step that hands itself over ends the run:** a session whose job's time is up, or that waits for a person,
  ends its part with 75, and ``run`` ends there with 75. The flow has not ended: ``run`` again, in the next job,
  launches that step again and it goes on. A flow file that says ``"handover": "again"`` has the step launched
  again in the same run instead.
- **The flow's record** is the folder ``workdir`` names, beside the flow file: each step's folder holds its
  config, its log and what it left (``result.json``).

**Exit codes of ``run``.** 0: every step ended with 0. Otherwise the exit code of the first step that did not,
which is its command's own. The runner's own, when it stops before the flow has ended: 2 a started step was
changed in the flow file, 3 the flow waits for a go-ahead, 4 another ``run`` holds the workdir, 6 no node is left
for the steps that wait, 75 a step handed itself over and the flow has not ended. ``status`` says which step
ended how.

Without ``--planner`` a flow is one of fixed steps (``fixed.py``). The option names another planner, a module or
the path of a ``.py`` file, for a flow whose blocks are planned as it runs.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from hyperloom.workflow import __main__ as runner
from hyperloom.workflow import driver, fixed, steps

_PLANNER = "--planner"


def _planned(args: argparse.Namespace) -> steps.Flow:
    return steps.load(args.flow, args.planner or fixed.MODULE)


def _run(args: argparse.Namespace) -> int:
    """Drive the flow to its end, or to where it stops; the exit code is the flow's (the module's own page)."""
    flow = _planned(args)
    code = driver.run(flow, args.poll)
    if code:  # the runner stopped on the way, and said why
        return code
    steps.status(flow)
    # The flow's own exit code is its planner's to say: the planner of fixed steps gives the first failed step's.
    code_of = getattr(flow.planner, "code_of", None)
    return code_of(flow.spec, steps.latest_state(flow)[1]) if callable(code_of) else 0


def _passed_on(args: argparse.Namespace) -> int:
    """``status`` and ``go`` are the runner's own commands, with the planner of fixed steps unless one is named."""
    words = [args.command, args.flow, *args.rest]
    return runner.main([*words, _PLANNER, args.planner or fixed.MODULE])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hyperloom workflow", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run the flow's steps in their order; start it again to carry it on.")
    run.add_argument("--poll", type=float, default=steps.POLL_S, help="seconds between two looks at a running step")
    run.set_defaults(handler=_run)
    for name, said in (("status", "How far the flow is, and what runs now."), ("go", "Give a round its go-ahead.")):
        commands.add_parser(name, help=said + " The runner's own options follow the flow.").set_defaults(
            handler=_passed_on
        )
    for one in commands.choices.values():
        one.add_argument("flow", help="the flow, a JSON file")
        one.add_argument(_PLANNER, default=None, help="another planner than the one of fixed steps")
    # What this command does not know goes to the runner's own command, in its order: the planner is taken out
    # wherever it stands, before the flow or after it.
    args, rest = parser.parse_known_args(argv)
    if rest and args.handler is _run:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    args.rest = rest
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
