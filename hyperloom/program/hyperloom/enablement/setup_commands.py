# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run the setup commands a round's specialist recorded, in this environment, before the round is tested.

The specialist's session cannot install into the environment its tests run in, so the driver does: every command of
the round is held to the install-only allowlist before the first one runs, and one refused command runs none. A
command that fails ends the round's setup there. What ran stays installed whatever becomes of the round, so each
attempt is written to the ledger as it ends, and no file holds a command verbatim.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from hyperloom.enablement.bringup.credentials import sanitize_command_text
from hyperloom.enablement.bringup.setup_allowlist import is_allowlisted_setup_command
from hyperloom.enablement.bringup.setup_ledger import CMD_SANITIZED_CHARS, SetupExecution, build_execution_row
from hyperloom.enablement.bringup.boot_observation import redact
from hyperloom_common.child_env import without_control_plane_credentials

log = logging.getLogger(__name__)

SETUP_COMMAND_TIMEOUT_SEC = 1800
LEDGER_FILE = "setup_executions.jsonl"
OUTPUT_FILE = "setup_commands.log"
_APPLIED, _FAILED = "applied", "failed"
#: The ledger's name for a command of the round's own deliverable.
_PROPOSED = "proposed"

#: Runs one command line through the shell and returns its exit code and its output.
RunCommand = Callable[[str, dict[str, str]], tuple[int, str]]


@dataclass(frozen=True)
class SetupRun:
    """What became of a round's setup commands: how many ran to exit 0, and why the round's setup did not complete
    (a command the allowlist refuses, or one that failed), empty when it did."""

    applied: int = 0
    failure: str = ""


def run_in_shell(command: str, env: dict[str, str]) -> tuple[int, str]:
    """``command`` run through the shell with ``env``: its exit code and combined output; a command that outruns
    :data:`SETUP_COMMAND_TIMEOUT_SEC` or cannot be started counts as failed."""
    try:
        done = subprocess.run(  # nosec B602 - an allowlisted install-only command line.
            command,
            shell=True,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=SETUP_COMMAND_TIMEOUT_SEC,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return 1, f"{type(exc).__name__}: {exc}"
    return done.returncode, done.stdout


@dataclass
class SetupRunner:
    """Runs the rounds' setup commands with ``run`` and keeps their ledger in ``directory``. ``executed`` counts the
    commands handed to ``run``, each from the moment it is: one that is still running has already changed the
    environment."""

    directory: Path
    run: RunCommand
    executed: int = 0

    def run_round(self, round_number: int, commands: Sequence[str]) -> SetupRun:
        """Run ``commands`` in order. Blocks."""
        refused = [
            sanitize_command_text(command, clip=CMD_SANITIZED_CHARS)
            for command in commands
            if not is_allowlisted_setup_command(command)
        ]
        if refused:
            return SetupRun(
                failure=f"not package or tool installation, so none of the round's ran: {'; '.join(refused)}"
            )
        env = without_control_plane_credentials(os.environ)
        env.setdefault("DEBIAN_FRONTEND", "noninteractive")
        env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        for index, command in enumerate(commands):
            shown = sanitize_command_text(command, clip=CMD_SANITIZED_CHARS)
            log.info("enablement round %d: setup command: %s", round_number, shown)
            self.executed += 1
            code, output = self.run(command, env)
            outcome = _APPLIED if code == 0 else _FAILED
            execution = SetupExecution(self.executed, f"round-{round_number}", index, command, _PROPOSED, outcome)
            self._append(LEDGER_FILE, json.dumps(build_execution_row(execution, env), sort_keys=True) + "\n")
            self._append(OUTPUT_FILE, f"$ {shown}\n{redact(output)}\n(rc={code})\n\n")
            if code != 0:
                return SetupRun(index, f"setup command exited {code}: {shown}")
        return SetupRun(len(commands))

    def _append(self, name: str, text: str) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / name).open("a", encoding="utf-8") as stream:
            stream.write(text)


__all__ = ["LEDGER_FILE", "SETUP_COMMAND_TIMEOUT_SEC", "SetupRun", "SetupRunner", "run_in_shell"]
