# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``hyperloom <command>`` entry point: a table of commands, each a module's ``main(argv)``.

The table has the commands of Hyperloom 1.x. A command 2.0 has runs its module; one 2.0 will carry and has not
built, and one it leaves out, answer with one line and exit code 2 (``hyperloom.frontdoor.not_carried``).
"""

from __future__ import annotations

import importlib
import sys

from hyperloom import __version__
from hyperloom.frontdoor import not_carried

# command -> (module whose ``main(argv)`` runs it, one-line help)
_COMMANDS: dict[str, tuple[str, str]] = {
    "setup": ("hyperloom.frontdoor.setup", "Make this host ready: packages, the bench's tools, what a run needs"),
    "check": ("hyperloom.frontdoor.check", "Check host readiness for a model before optimizing"),
    "optimize": ("hyperloom.frontdoor.optimize", "Run an optimization campaign on the engine"),
    "recover": ("hyperloom.frontdoor.recover", "Write a session's reports again after a run that ended badly"),
    "conc-sweep": ("hyperloom.frontdoor.sweep", "Sweep a finished session's two launches over concurrencies"),
    "quantize": ("hyperloom.quantization.cli", "Quantize a model with AMD Quark, from a request in plain words"),
    # Not a command of 1.x: the engine's own command line, with the engine found and set up as a campaign's is.
    "engine": ("hyperloom.frontdoor.passthrough", "Run a command of the engine's own (its check, status, pause, ...)"),
}

# Commands of 1.x that 2.0 will have, and that are not built in this tree yet: command -> one-line help.
# `run` is one: 2.0 runs several branches of work as a flow of the workflow, not as 1.x's session of branches,
# which 1.x starts with `hyperloom-multibranch run`.
_LATER: dict[str, str] = {"run": "Run several branches of work at once, as a flow of the workflow"}

# Commands of 1.x that 2.0 leaves out. `final-only` and `review` are `hyperloom-multibranch`'s in 1.x; the answer
# of each gives 1.x's name for it (``not_carried.IN_ONE_X``). `multi-node` operates the cluster of a session that
# runs on several nodes, which 2.0 has no form of.
_NOT_CARRIED: tuple[str, ...] = ("final-only", "review", "hosted", "multi-node")

# ``hyperloom session <command>``: the same three cases.
_SESSION_COMMANDS: dict[str, tuple[str, str]] = {
    "breakdown": ("hyperloom.frontdoor.deliver", "Write session_breakdown.json and the reports of a session"),
    "state": ("hyperloom.frontdoor.state", "Summarize where a session stands, from the engine's records"),
    "events": ("hyperloom.frontdoor.events", "Count what a session's journal holds, as one JSON object"),
}
# Hyperloom 1.x has four. One is left out: `backfill` replays a session's trace into a tracing service, and 2.0
# writes to none.
_SESSION_NOT_CARRIED: tuple[str, ...] = ("backfill",)


def _usage() -> str:
    lines = ["usage: hyperloom <command> [args...]", "", "commands:"]
    lines += [f"  {name:<12}{help_}" for name, (_, help_) in _COMMANDS.items()]
    lines += [f"  {name:<12}{help_} (not in 2.0 yet)" for name, help_ in _LATER.items()]
    lines.append(f"  {'session':<12}Inspect a session: {', '.join(_SESSION_COMMANDS)}")
    lines += ["", "Run 'hyperloom <command> --help' for the options of a command."]
    left_out = [
        f"{name} (1.x: {one_x})" if (one_x := not_carried.IN_ONE_X.get(f"hyperloom {name}")) else name
        for name in _NOT_CARRIED
    ]
    left_out += [f"session {name}" for name in _SESSION_NOT_CARRIED]
    lines += ["", f"Commands of Hyperloom 1.x that 2.0 does not have: {', '.join(left_out)}."]
    return "\n".join(lines)


def _session(rest: list[str]) -> int:
    if rest and rest[0] in ("-h", "--help"):
        print(_usage())
        return 0
    if rest and rest[0] in _SESSION_COMMANDS:
        return importlib.import_module(_SESSION_COMMANDS[rest[0]][0]).main(rest[1:])
    if rest and rest[0] in _SESSION_NOT_CARRIED:
        return not_carried.answer(f"hyperloom session {rest[0]}")
    print(_usage(), file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(_usage())
        return 0
    if args and args[0] == "--version":
        print(f"hyperloom {__version__}")
        return 0
    if not args:
        print(_usage(), file=sys.stderr)
        return 2
    command, rest = args[0], args[1:]
    if command in _COMMANDS:
        return importlib.import_module(_COMMANDS[command][0]).main(rest)
    if command == "session":
        return _session(rest)
    if command in _LATER:
        return not_carried.answer(f"hyperloom {command}", yet=True)
    if command in _NOT_CARRIED:
        return not_carried.answer(f"hyperloom {command}")
    print(_usage(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
