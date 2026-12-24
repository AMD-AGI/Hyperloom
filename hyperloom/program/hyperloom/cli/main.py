# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unified ``hyperloom <command>`` entry point.

``run``, ``final-only``, ``review``, ``inspect``, ``enablement`` and ``conc-sweep`` are the session command's
(:mod:`hyperloom.cli.session`), run in this process.
"""

from __future__ import annotations

import importlib
import sys

from hyperloom.common.python_module import put_interpreter_first_on_path
from hyperloom.host_setup import parse_host_args

_SESSION = "hyperloom.cli.session"

# command -> (module running it, argv prefix, one-line help)
COMMANDS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "setup": ("hyperloom.host_setup.setup", (), "Install and configure Hyperloom on this host"),
    "check": ("hyperloom.host_setup.check", (), "Check host readiness for a model before optimizing"),
    "run": (_SESSION, ("run",), "Run a multi-branch session, one branch by default ('run --resume' continues one)"),
    "final-only": (_SESSION, ("final-only",), "Finish a multi-branch session that ended before FINAL"),
    "review": (_SESSION, ("review",), "Show a multi-branch session's review, or approve or reject its agent map"),
    "inspect": (_SESSION, ("inspect",), "Serve a read-only web view of a live or finished multi-branch session"),
    "enablement": (_SESSION, ("enablement",), "Repair a combo whose baseline does not serve, and hand it over"),
    "conc-sweep": (
        _SESSION,
        ("conc-sweep",),
        "Sweep a closed multi-branch session's root and FINAL's choice over CONC",
    ),
    "quantize": ("hyperloom.agents.quantization.cli", (), "Quantize a model with AMD Quark"),
    "workflow": ("hyperloom.workflow.command", (), "Run a flow of steps, each a Hyperloom command, or look at one"),
}


def _usage() -> str:
    lines = ["usage: hyperloom <command> [args...]", "", "commands:"]
    lines += [f"  {name:<12}{help_}" for name, (_, _, help_) in COMMANDS.items()]
    lines += ["", "Run 'hyperloom <command> --help' for the options of a command."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(_usage())
        return 0
    if not args or args[0] not in COMMANDS:
        print(_usage(), file=sys.stderr)
        return 2
    module, prefix, _ = COMMANDS[args[0]]
    command = [*prefix, *args[1:]]
    if module == _SESSION:
        put_interpreter_first_on_path()
        from hyperloom.cli.options import build_parser

        # Help and syntax errors need only the parser, even on a host without the Linux session runtime.
        parser = build_parser()
        parsed = parse_host_args(parser, command)
        return importlib.import_module(module).execute(parser, parsed)
    return importlib.import_module(module).main(command)
