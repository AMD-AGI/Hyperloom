# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What keeps an operator's client command (``HYPERLOOM_CLIENT_COMMAND``) from measuring a command's session."""

from __future__ import annotations

import argparse
import os
import shlex
from collections.abc import Mapping

from hyperloom.common.benchmark_config import CLIENT_COMMAND_ENV, DATASET_PATH_ENV
from hyperloom.common.env_safety import credential_arg_indices
from hyperloom.contracts.toolbox import WorkloadKind


def client_command(env: Mapping[str, str]) -> str:
    """The ``HYPERLOOM_CLIENT_COMMAND`` line of ``env``; ``""`` for none."""

    return env.get(CLIENT_COMMAND_ENV, "").strip()


def enablement_errors(env: Mapping[str, str]) -> list[str]:
    """Enablement measures with InferenceX's client, so it refuses a ``HYPERLOOM_CLIENT_COMMAND``."""

    if client_command(env):
        return [f"enablement measures with InferenceX's client; unset {CLIENT_COMMAND_ENV}"]
    return []


def client_command_errors(args: argparse.Namespace, env: Mapping[str, str]) -> list[str]:
    """What keeps the ``HYPERLOOM_CLIENT_COMMAND`` of ``env`` from measuring the run: a line that names no executable
    file by its absolute path or holds a credential (the session records it as given), a workload or prompt dataset it
    cannot measure, an agent or dev lease, which measure with InferenceX's client, and conc sweep concurrencies, which
    a session it grades at its one ``--conc`` never sweeps; none when it names no command."""

    line = client_command(env)
    if not line:
        return []
    try:
        words = shlex.split(line)
        program = words[0]
    except (ValueError, IndexError) as exc:
        return [f"{CLIENT_COMMAND_ENV} names no program: {exc or 'it is empty'}"]
    held = credential_arg_indices(words)
    checks = (
        (
            not held,
            f"{CLIENT_COMMAND_ENV} holds a credential in its word {', '.join(map(str, held))}, and the session records"
            " the line as given: let the program read it from its environment",
        ),
        (os.path.isabs(program), f"{CLIENT_COMMAND_ENV} names its program {program!r} by no absolute path"),
        (
            os.path.isfile(program) and os.access(program, os.X_OK),
            f"{CLIENT_COMMAND_ENV} {program} is no executable file",
        ),
        (
            WorkloadKind(args.workload) is WorkloadKind.INFERENCEX,
            f"{CLIENT_COMMAND_ENV} measures an inferencex workload; --workload {args.workload} runs its own harness",
        ),
        (
            not env.get(DATASET_PATH_ENV, "").strip(),
            f"{CLIENT_COMMAND_ENV} sends its own prompts, not {DATASET_PATH_ENV}'s",
        ),
        (not args.agents, f"{CLIENT_COMMAND_ENV} is not taken with --autonomous-agent, which measures with InferenceX"),
        (args.dev_leases <= 0, f"{CLIENT_COMMAND_ENV} is not taken with --dev-leases, which measure with InferenceX"),
        (
            not args.conc_sweep_concs,
            f"{CLIENT_COMMAND_ENV} grades the session at its one --conc, so --conc-sweep-concs would sweep nothing",
        ),
    )
    return [message for holds, message in checks if not holds]


__all__ = ["client_command", "client_command_errors", "enablement_errors"]
