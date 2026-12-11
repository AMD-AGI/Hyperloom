# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unified ``hyperloom <command>`` entry point; forwards the remaining argv to each command's ``main``."""

from __future__ import annotations

import importlib
import sys

_MULTIBRANCH = "hyperloom.multibranch_entry"

# command -> (module whose ``main(argv)`` runs it, argv prefix, one-line help)
COMMANDS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "setup": ("hyperloom.host_setup.setup", (), "Install and configure Hyperloom on this host"),
    "check": ("hyperloom.host_setup.check", (), "Check host readiness for a model before optimizing"),
    "run": (_MULTIBRANCH, ("run",), "Run a multi-branch session, one branch by default ('run --resume' continues one)"),
    "final-only": (_MULTIBRANCH, ("final-only",), "Finish a multi-branch session that ended before FINAL"),
    "review": (_MULTIBRANCH, ("review",), "Show a multi-branch session's review, or approve or reject its agent map"),
    "inspect": (_MULTIBRANCH, ("inspect",), "Serve a read-only web view of a live or finished multi-branch session"),
    "enablement": (_MULTIBRANCH, ("enablement",), "Repair a combo whose baseline does not serve, and hand it over"),
    "conc-sweep": (
        _MULTIBRANCH,
        ("conc-sweep",),
        "Sweep a closed multi-branch session's root and FINAL's choice over CONC",
    ),
    "quantize": ("hyperloom.agents.quantization.cli", (), "Quantize a model with AMD Quark"),
    "hosted": ("hyperloom.hosted.entry", (), "Run a campaign that a hosting platform handed over ('hosted run')"),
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
    return importlib.import_module(module).main([*prefix, *args[1:]])
