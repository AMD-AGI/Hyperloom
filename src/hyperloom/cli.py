# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unified ``hyperloom <command>`` entry point; forwards the remaining argv to each command's ``main``.

``session breakdown`` over a directory that holds no ``hyperloom optimize`` session is handed, options as given, to
``hyperloom-multibranch rebuild-reports``, which rebuilds a multi-branch session's breakdown offline and refuses any
other directory.
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

_IO = "hyperloom.inference_optimizer"

# command -> (module whose ``main(argv)`` runs it, argv prefix, one-line help)
_COMMANDS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "setup": (f"{_IO}.setup", (), "Install and configure Hyperloom on this host"),
    "check": (f"{_IO}.tools.preflight_optimizer", (), "Check host readiness for a model before optimizing"),
    "optimize": (f"{_IO}.cli", ("optimize",), "Run a multi-agent optimization session"),
    "recover": (f"{_IO}.cli", ("recover",), "Rebuild a crashed session's artifacts, or confirm cleanup for a resume"),
    "conc-sweep": (
        "hyperloom.orchestrator.conc_sweep.cli",
        (),
        "Sweep a finished session's baseline and optimized launch over CONC",
    ),
    "quantize": ("hyperloom.agents.quantization.cli", (), "Quantize a model with AMD Quark"),
    "multi-node": (f"{_IO}.multi_node.cli", (), "Operate the multi-node cluster of a session"),
    "hosted": ("hyperloom.hosted.entry", (), "Run a campaign that a hosting platform handed over ('hosted run')"),
}

#: The console script of the multi-branch package, which this module runs and never imports: hosted code is not
#: importable from here.
_MULTIBRANCH_COMMAND = "hyperloom-multibranch"
#: The ``hyperloom-multibranch`` command that rebuilds a multi-branch session's breakdown from its directory.
_MULTIBRANCH_REBUILD = "rebuild-reports"

_SESSION_COMMANDS: dict[str, tuple[str, str]] = {
    "breakdown": (
        f"{_IO}.tools.dump_session_breakdown",
        "Write session_breakdown.json for a session, a multi-branch one included",
    ),
    "backfill": (f"{_IO}.tools.backfill_langfuse", "Replay a session's trace into Langfuse"),
    "events": (f"{_IO}.tools.event_counts", "Count coordinator events of a session"),
    "state": (f"{_IO}.tools.read_optimizer_state", "Summarize a session's state.json"),
}


def _usage() -> str:
    lines = ["usage: hyperloom <command> [args...]", "", "commands:"]
    lines += [f"  {name:<12}{help_}" for name, (_, _, help_) in _COMMANDS.items()]
    lines.append(f"  {'session':<12}Inspect a session: {', '.join(_SESSION_COMMANDS)}")
    lines += ["", "Run 'hyperloom <command> --help' for the options of a command."]
    return "\n".join(lines)


def _session_usage() -> str:
    lines = ["usage: hyperloom session <command> [args...]", "", "commands:"]
    lines += [f"  {name:<12}{help_}" for name, (_, help_) in _SESSION_COMMANDS.items()]
    return "\n".join(lines)


def _run(module: str, argv: list[str]) -> int:
    return importlib.import_module(module).main(argv)


def _opens_a_ledger(command: str, rest: list[str]) -> bool:
    """Whether the command opens a session's coordinator database: ``optimize``, ``recover`` and ``session events``."""
    return command in ("optimize", "recover") or (command == "session" and rest[:1] == ["events"])


def _ledger_dir_error(command: str, rest: list[str]) -> str | None:
    """The one-line error for a ``HYPERLOOM_LEDGER_DIR`` that is not an absolute path, for the commands that open a
    session's coordinator database; ``None`` otherwise."""
    if not _opens_a_ledger(command, rest):
        return None
    from hyperloom.inference_optimizer.session.paths import named_ledger_dir

    try:
        named_ledger_dir()
    except ValueError as exc:
        return f"ERROR: {exc}"
    return None


def _ledger_refusals(command: str, rest: list[str]) -> tuple[type[Exception], ...]:
    """What a command that opens a session's coordinator database may refuse with from deep inside a run: a resume
    that has no ledger to inspect (``ResumeBlocked``), ended with one line and exit code 2, as the guard does at the
    start of a resume; nothing for the other commands."""
    if not _opens_a_ledger(command, rest):
        return ()
    from hyperloom.inference_optimizer.session.resume_guard import ResumeBlocked

    return (ResumeBlocked,)


def _names_no_optimize_session(argv: list[str]) -> bool:
    """Whether ``--session-dir`` in ``argv`` names a directory that holds neither the state nor the manifest of a
    ``hyperloom optimize`` session, which is all this package can say of a directory that may be a multi-branch
    session's."""
    from hyperloom.inference_optimizer.session.session_paths import manifest_path, state_path

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--session-dir", type=Path)
    named = parser.parse_known_args(argv)[0].session_dir
    return named is not None and named.is_dir() and not (state_path(named).exists() or manifest_path(named).exists())


def _run_multibranch(argv: list[str]) -> int:
    """Run ``hyperloom-multibranch`` with ``argv`` and return its exit code; 2 when it is not installed."""

    if shutil.which(_MULTIBRANCH_COMMAND) is None:
        print(
            f"ERROR: the directory holds no hyperloom optimize session, and a multi-branch session's breakdown needs"
            f" the {_MULTIBRANCH_COMMAND} command, which is not installed",
            file=sys.stderr,
        )
        return 2
    return subprocess.run([_MULTIBRANCH_COMMAND, *argv], check=False).returncode


def _dispatch(command: str, rest: list[str]) -> int:
    if command != "session":
        module, prefix, _ = _COMMANDS[command]
        return _run(module, [*prefix, *rest])
    if rest and rest[0] in ("-h", "--help"):
        print(_session_usage())
        return 0
    if not rest or rest[0] not in _SESSION_COMMANDS:
        print(_usage(), file=sys.stderr)
        return 2
    if rest[0] == "breakdown" and _names_no_optimize_session(rest[1:]):
        return _run_multibranch([_MULTIBRANCH_REBUILD, *rest[1:]])
    return _run(_SESSION_COMMANDS[rest[0]][0], rest[1:])


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(_usage())
        return 0
    if not args or (args[0] not in _COMMANDS and args[0] != "session"):
        print(_usage(), file=sys.stderr)
        return 2
    command, rest = args[0], args[1:]
    if (error := _ledger_dir_error(command, rest)) is not None:
        print(error, file=sys.stderr)
        return 2
    try:
        return _dispatch(command, rest)
    except _ledger_refusals(command, rest) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
