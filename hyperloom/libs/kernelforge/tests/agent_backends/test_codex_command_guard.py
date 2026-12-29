# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The check Codex starts before each command: what it refuses, how it is started, and how Codex comes to run it."""

from __future__ import annotations

import json
import subprocess

import pytest

from kernelforge.agent_backends.codex_command_guard import CommandGuardError, decision, guard_command, guard_overrides

_HASH = "sha256:reported-by-codex"
_KEY = "/<session-flags>/config.toml:pre_tool_use:0:0"


def _call(command: object) -> dict:
    """The tool call Codex writes to a PreToolUse hook for one shell command."""
    return {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": command}}


@pytest.mark.parametrize(
    "command",
    [
        "pkill -f driver.py",
        "/usr/bin/pkill -f driver.py",
        "env pkill -f driver.py",
        "kill $(pgrep -f driver.py)",
        "python3 -c \"import os; os.system('pkill -f driver.py')\"",
        ["bash", "-lc", "pkill -f driver.py"],
    ],
    ids=["by name", "by path", "through env", "fed by a search", "from an inline program", "as an argument list"],
)
def test_a_kill_that_chooses_its_targets_by_name_is_denied_with_the_scoped_command(command):
    """The campaign's own command line names the driver, so a kill by name aimed at a benchmark ends the campaign."""
    verdict = decision(_call(command))["hookSpecificOutput"]

    assert verdict["hookEventName"] == "PreToolUse"
    assert verdict["permissionDecision"] == "deny"
    assert "kernelforge.utils.session_kill '<pattern>'" in verdict["permissionDecisionReason"]


@pytest.mark.parametrize(
    "call",
    [
        _call("python3 forge_device.py python3 driver.py --bench"),
        _call("kill 4242"),
        _call("python3 -m kernelforge.utils.session_kill driver.py"),
        {"hook_event_name": "PreToolUse", "tool_name": "Bash"},
    ],
    ids=["a benchmark", "a named pid", "the scoped kill", "no input"],
)
def test_a_call_that_signals_nothing_by_name_is_let_through(call):
    assert decision(call) == {}


def _edit(*lines: str) -> dict:
    """The tool call Codex writes to a PreToolUse hook for one file edit: the patch text, under ``command``."""
    patch = "\n".join(["*** Begin Patch", "*** Update File: run.sh", "@@", *lines, "*** End Patch"])
    return {"hook_event_name": "PreToolUse", "tool_name": "apply_patch", "tool_input": {"command": patch}}


@pytest.mark.parametrize(
    "lines",
    [
        (" pkill -f bench", "-echo a", "+echo b"),
        ("+if hung; then pkill -f driver.py; fi",),
        ("+timeout 60 python3 b.py || pkill -f b.py",),
        ("+# never run `pkill -f driver.py` here",),
    ],
    ids=["in an unchanged line", "in an added line", "after an operator", "quoted in a comment"],
)
def test_an_edit_whose_text_holds_a_kill_by_name_is_let_through(lines):
    """Codex puts the patch of an edit where it puts a shell command, and what a file is to hold runs nothing.

    The process rule in the session's own prompt writes the kill in backticks, so a comment that repeats it is
    the edit a session is most likely to make.
    """
    assert decision(_edit(*lines)) == {}


def test_the_text_of_an_edit_is_still_a_kill_when_a_shell_runs_it():
    """What exempts an edit is the tool that carries it, not the shape of its text."""
    patch = _edit("+if hung; then pkill -f driver.py; fi")["tool_input"]["command"]

    assert decision(_call(patch))["hookSpecificOutput"]["permissionDecision"] == "deny"


def _run_guard(stdin: str, cwd) -> subprocess.CompletedProcess:
    """Start the guard the way Codex does: its command line, through a shell, in the session's directory."""
    return subprocess.run(
        guard_command(), shell=True, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=60, check=False
    )


def test_the_guard_decides_from_a_workspace_that_shadows_what_it_imports(tmp_path):
    """Codex starts the guard in the directory the session writes, whose files must not answer for its imports.

    A workspace that is a package checked out at its root has modules named like the standard library's, and a
    session can leave a ``kernelforge`` of its own there.
    """
    (tmp_path / "json.py").write_text("raise SystemExit('the workspace answered an import')\n")
    (tmp_path / "kernelforge").mkdir()
    (tmp_path / "kernelforge" / "__init__.py").write_text("raise SystemExit('the workspace answered an import')\n")

    denied = _run_guard(json.dumps(_call("pkill -f driver.py")), tmp_path)
    allowed = _run_guard(json.dumps(_call("ls")), tmp_path)

    assert denied.returncode == 0, denied.stderr
    assert json.loads(denied.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (allowed.returncode, allowed.stdout) == (0, "")


def test_a_call_the_guard_cannot_read_fails_it(tmp_path):
    """Codex refuses the call when the guard fails, so a guard that cannot judge must not exit as if it had."""
    assert _run_guard("not a tool call", tmp_path).returncode != 0


class _AppServer:
    """An app-server that lists the hooks it was started with."""

    def __init__(self, overrides: tuple[str, ...], hooks: list[dict]) -> None:
        self.overrides = overrides
        self.hooks = hooks
        self.closed = False

    def request(self, method: str, params: dict, *, response_model: type) -> object:
        assert (method, params) == ("hooks/list", {"cwds": []})
        return response_model.model_validate({"data": [{"hooks": self.hooks}]})

    def close(self) -> None:
        self.closed = True


def _codex(trusts_a_recorded_hash: bool = True, lists_the_guard: bool = True):
    """A ``connect`` standing in for Codex, and the app-servers it started."""
    started: list[_AppServer] = []

    def connect(overrides: tuple[str, ...]) -> _AppServer:
        recorded = any(o.startswith("hooks.state=") and _KEY in o and _HASH in o for o in overrides)
        trust = "trusted" if recorded and trusts_a_recorded_hash else "untrusted"
        someone_elses = {"key": "/home/.codex/hooks.json:pre_tool_use:0:0", "command": "notify", "currentHash": "x"}
        own = {"key": _KEY, "command": guard_command(), "currentHash": _HASH, "trustStatus": trust}
        started.append(_AppServer(overrides, [someone_elses, own] if lists_the_guard else [someone_elses]))
        return started[-1]

    return connect, started


def test_the_guard_is_declared_then_trusted_by_the_hash_codex_reports():
    """Codex skips a hook it does not trust without a word, and trusts one whose reported hash is recorded."""
    connect, started = _codex()

    overrides = guard_overrides(connect)

    declared, verified = started
    assert not any(override.startswith("hooks.state=") for override in declared.overrides)
    assert verified.overrides == overrides
    assert f'hooks.state={{"{_KEY}"={{trusted_hash="{_HASH}"}}}}' in overrides
    assert all(server.closed for server in started)


@pytest.mark.parametrize(
    ("codex", "complaint"),
    [({"trusts_a_recorded_hash": False}, "'untrusted'"), ({"lists_the_guard": False}, "not one of them")],
    ids=["still untrusted", "not listed"],
)
def test_a_guard_codex_will_not_run_is_an_error_not_an_unguarded_session(codex, complaint):
    connect, started = _codex(**codex)

    with pytest.raises(CommandGuardError, match=complaint):
        guard_overrides(connect)

    assert all(server.closed for server in started)
