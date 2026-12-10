# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The check a Codex session's shell commands pass before they run, and the configuration that installs it.

Codex runs a ``PreToolUse`` command hook before each tool call: it starts the command, writes the call to it as JSON
and reads a decision back. Run as a file, this module is that command. It refuses a shell command that signals
processes chosen by name out of every process on the host, with the reason and the scoped command to use instead:
the decision the in-session gate makes for a provider that runs ``AgentRunSpec.hooks``, which Codex does not.

A lane shares its host and its user with the campaign that started it, and the campaign's own command line names the
driver the lane runs, so a ``pkill -f driver.py`` aimed at a hung benchmark ends the campaign.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

# Long enough for a cold import over a network filesystem; the check itself takes milliseconds.
_HOOK_TIMEOUT_SEC = 30

# A terminal session takes its commands as keystrokes, and no hook is shown those: an interactive shell would run a
# kill the guard never read. Without a terminal a command's input is closed, so every command a session runs is one
# the hook was shown.
_NO_TERMINAL_SESSIONS = "features.unified_exec_tty=false"

# The tool name Codex gives a file edit in the call it writes to a hook.
_EDIT_TOOL = "apply_patch"


class CommandGuardError(RuntimeError):
    """Codex would not run the command guard, so a session started now would run unchecked."""


class _AsReceived:
    """A response kept as the JSON object it is: the SDK's typed client validates each one into a model it is given."""

    @classmethod
    def model_validate(cls, value: Any) -> Any:
        return value


def guard_command() -> str:
    """The shell command Codex starts before each tool call.

    This file by its path, on this interpreter, rather than ``-m``: Codex starts it in the session's working
    directory, and ``-m`` would resolve every import through a workspace the session writes.
    """
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))}"


def _declaration() -> str:
    """The override that declares the guard: every tool call, and a guard that fails refuses the call it was shown."""
    handler = f'{{type="command",command={json.dumps(guard_command())},timeout={_HOOK_TIMEOUT_SEC},onFailure="block"}}'
    return f"hooks.PreToolUse=[{{hooks=[{handler}]}}]"


def _reported_guard(connect: Callable[[tuple[str, ...]], Any], overrides: tuple[str, ...]) -> Mapping[str, Any]:
    """What an app-server started with ``overrides`` reports about the guard."""
    client = connect(overrides)
    try:
        listing = client.request("hooks/list", {"cwds": []}, response_model=_AsReceived)
    finally:
        client.close()
    command = guard_command()
    hooks = [hook for entry in listing.get("data") or () for hook in entry.get("hooks") or ()]
    for hook in hooks:
        if hook.get("command") == command and hook.get("key") and hook.get("currentHash"):
            return hook
    raise CommandGuardError(f"Codex reports {len(hooks)} hook(s) and the command guard is not one of them")


def guard_overrides(connect: Callable[[tuple[str, ...]], Any]) -> tuple[str, ...]:
    """The config overrides under which a Codex session runs the guard before every command.

    Codex runs a hook only once its content is recorded as trusted, and skips an untrusted one without a word. It
    reports the hash it wants recorded, so the guard is declared, the hash is read back, and a second app-server is
    asked whether the two together are trusted. ``connect`` starts an app-server with the overrides it is given on
    top of the backend's own and returns its client.

    Raises:
        CommandGuardError: When Codex does not list the guard, or still does not trust it.
    """
    declared = (_NO_TERMINAL_SESSIONS, _declaration())
    reported = _reported_guard(connect, declared)
    trust = f"hooks.state={{{json.dumps(reported['key'])}={{trusted_hash={json.dumps(reported['currentHash'])}}}}}"
    trusted = (*declared, trust)
    status = _reported_guard(connect, trusted).get("trustStatus")
    if status != "trusted":
        raise CommandGuardError(f"Codex reports the command guard as {status!r} after its hash was recorded")
    return trusted


def decision(call: Mapping[str, Any]) -> dict[str, Any]:
    """What Codex is told about one tool call: a denial with its reason, or nothing, which lets the call run."""
    # Imported here: run as a file, this module can reach the package only once ``main`` has set the import path.
    from kernelforge.utils.session_kill import pattern_kill_denial
    from kernelforge.utils.command_scope import host_wide_kill_reason

    # Codex sends an edit as ``apply_patch`` with the patch text under ``command``: text a file is to hold, not a
    # command about to run. Every other tool's ``command`` is read, so a shell tool under a new name stays checked.
    if call.get("tool_name") == _EDIT_TOOL:
        return {}
    command = (call.get("tool_input") or {}).get("command")
    if isinstance(command, list):
        command = shlex.join(str(word) for word in command)
    reason = host_wide_kill_reason(command) if isinstance(command, str) else ""
    if not reason:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": pattern_kill_denial(reason),
        }
    }


def _import_from_this_install() -> None:
    """Resolve ``kernelforge`` to the install this file belongs to.

    Started as a file, Python puts the file's directory first on the import path, where a module of this package
    would answer for a standard-library name, and the directory that holds the package nowhere.
    """
    here = Path(__file__).resolve()
    if sys.path and os.path.realpath(sys.path[0]) == str(here.parent):
        del sys.path[0]
    root = str(here.parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)


def main() -> int:
    """Read one tool call from standard input and print the decision about it."""
    _import_from_this_install()
    verdict = decision(json.load(sys.stdin))
    if verdict:
        json.dump(verdict, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
