# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom enablement``: establish a model's baseline, repair it when it cannot be established, and stop.

The command runs the session ``hyperloom optimize`` runs, with both optimization phases, the warm replay, the
research scout, the static recon, the recipe KB and the closing concurrency sweep switched off, so the session is a
baseline and, when that fails to boot or misses its accuracy floor, the enablement lane. It takes a subset of the
``optimize`` flags under their ``optimize`` meaning and refuses the rest. Every run that reaches its end leaves the
handover directory (:mod:`hyperloom.contracts.enablement_handover`), and the exit code is read from that handover's
verdict.

The Coordinator still drives the session: ``hyperloom optimize --enablement`` stays the same lane inside an
optimization session, and this command retires its use of the Coordinator when the lane gets a driver of its own.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from hyperloom.contracts.enablement_handover import ORIGIN_NONE, Handover, HandoverError, read_handover
from hyperloom.inference_optimizer.breakdown.stop_reasons import SUPERVISOR_RESTART_REASON
from hyperloom.inference_optimizer.cli import SessionEnd, optimize_args, run_session, settle_process_environment
from hyperloom.inference_optimizer.cli.parser import (
    RedactingArgumentParser,
    add_optimize_arguments,
    add_verbose_argument,
)

from .handover.writer import HandoverNotWritten, write_session_handover
from .lane import host_admits_enablement

#: The handover says the combo is enabled.
EXIT_ENABLED = 0
#: The combo was not enabled, the run was interrupted, or no handover could be written.
EXIT_NOT_ENABLED = 1
#: The combo is enabled in this environment, which holds a runtime or a native build no handover carries.
EXIT_ENABLED_NOT_HANDED_OVER = 5

_RUNTIME_NOT_CARRIED = "active_runtime"

#: The ``optimize`` flags this command takes, each with its ``optimize`` meaning.
EXPOSED_FLAGS = frozenset(
    {
        "--model",
        "--framework",
        "--gpu-type",
        "--tp",
        "--ep",
        "--conc",
        "--isl",
        "--osl",
        "--precision",
        "--max-model-len",
        "--framework-path",
        "--framework-version",
        "--reference-script",
        "--inferencex-commit",
        "--server-args",
        "--extra-env",
        "--max-hours",
        "--session-dir",
        "--launch-info-file",
        "--claude-model",
        "--codex-model",
        "--specialist-model",
        "--resume-from",
    }
)

#: What the session never does, as the ``optimize`` flags that switch it off.
FIXED_OPTIMIZE_ARGV = (
    "--no-framework-agent",
    "--no-kernel",
    "--no-warm-replay",
    "--no-enable-conc-sweep",
    "--degraded-kb",
    "--no-research-scout",
    "--no-static-recon",
    "--no-recipe-sediment",
)


class _ExposedFlags:
    """Stands in for a parser while the ``optimize`` flags are added, and keeps only :data:`EXPOSED_FLAGS`."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        self._parser = parser

    def add_argument(self, *flags: str, **spec: object) -> None:
        if EXPOSED_FLAGS.intersection(flags):
            self._parser.add_argument(*flags, **spec)  # type: ignore[arg-type]

    def add_mutually_exclusive_group(self, **_spec: object) -> _ExposedFlags:
        return self


def build_parser() -> argparse.ArgumentParser:
    """The parser of ``hyperloom enablement``."""
    parser = RedactingArgumentParser(
        prog="hyperloom enablement",
        description="Establish a model's baseline, repair it when it does not boot or misses its accuracy floor, "
        "and leave a handover directory for the session that continues from it. Runs no optimization.",
        allow_abbrev=False,
    )
    add_verbose_argument(parser)
    add_optimize_arguments(cast(argparse.ArgumentParser, _ExposedFlags(parser)))
    parser.add_argument(
        "--enablement",
        choices=["launch", "eval", "all"],
        default="all",
        help="What to repair: 'launch' a baseline that fails to boot, 'eval' one that boots but misses the accuracy "
        "floor, 'all' (default) both.",
    )
    return parser


def session_args(args: argparse.Namespace) -> argparse.Namespace:
    """The ``optimize`` arguments of the session ``args`` asks for: every flag this command does not take at its
    ``optimize`` default, except the ones :data:`FIXED_OPTIMIZE_ARGV` sets."""
    session = optimize_args(FIXED_OPTIMIZE_ARGV)
    vars(session).update(vars(args))
    return session


def exit_code(handover: Handover) -> int:
    """The exit code a run that left ``handover`` ends with."""
    if not handover.verdict.enabled:
        return EXIT_NOT_ENABLED
    if any(entry.partition(":")[0] == _RUNTIME_NOT_CARRIED for entry in handover.unexpressed):
        return EXIT_ENABLED_NOT_HANDED_OVER
    return EXIT_ENABLED


def _handover_of(end: SessionEnd) -> tuple[Path, Handover]:
    """The handover the session left, written now when its lane wrote none.

    Raises:
        HandoverNotWritten, HandoverError, OSError, ValueError: The session has no handover and none can be written.
    """
    recorded = end.state.enablement.handover_dir
    directory = end.session_dir / recorded if recorded else write_session_handover(end.session_dir, end.state)
    return directory, read_handover(directory)


def _print_conclusion(directory: Path, handover: Handover) -> None:
    verdict = handover.verdict
    code = exit_code(handover)
    print(f"Handover          : {directory.resolve()}")
    if code == EXIT_NOT_ENABLED:
        print(f"Verdict           : not enabled (stop_reason={verdict.stop_reason})")
        return
    accuracy = "not graded" if verdict.accuracy is None else f"{verdict.accuracy:g}"
    repaired = "nothing to repair" if verdict.origin == ORIGIN_NONE else f"repaired from a failing {verdict.origin}"
    print(f"Verdict           : enabled ({repaired}); baseline {verdict.baseline_throughput:g}, accuracy {accuracy}")
    print(f"Rebuild           : {verdict.rebuild.value} ({verdict.rebuild_reason})")
    for entry in handover.unexpressed:
        print(f"Unexpressed       : {entry}")
    if code == EXIT_ENABLED_NOT_HANDED_OVER:
        print(
            "Next step         : the repair provisioned a runtime or a native build the handover does not carry; "
            "continue with 'hyperloom optimize' in this environment"
        )
    else:
        print(f"Next step         : hyperloom-multibranch run --enablement-handover {directory.resolve()} ...")


def conclude(end: SessionEnd) -> int:
    """Leave the session's handover, print where it is and what it says, and return the exit code it stands for."""
    if end.stop_reason == SUPERVISOR_RESTART_REASON:
        # A watchdog restart ends a leg of the session, which the next leg concludes.
        return EXIT_NOT_ENABLED
    try:
        directory, handover = _handover_of(end)
    except (HandoverNotWritten, HandoverError, OSError, ValueError) as exc:
        print(f"ERROR: the session left no handover: {exc}", file=sys.stderr)
        print(f"Session           : {end.session_dir} (stop_reason={end.stop_reason})", file=sys.stderr)
        return EXIT_NOT_ENABLED
    _print_conclusion(directory, handover)
    return exit_code(handover)


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``hyperloom enablement``."""
    settle_process_environment()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not host_admits_enablement():
        parser.error(
            "hyperloom enablement does not support a multi-node cluster: the enablement lane does not open on one. "
            "Run it on a single node."
        )
    return conclude(run_session(session_args(args), parser.error))
