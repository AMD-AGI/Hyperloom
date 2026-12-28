# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One way to run a command a launcher hands Arbor (``arbor.host`` 2.11): the round-end A/B hook, the host's bench
command, a callback, a rolling job's submit command (``COMMANDS`` says where each is set).

- **Its forms** (``FORMS``): a list of arguments, run as it is; a string, split as a shell would split it and never run
  by one; or ``{"shell": "<line>"}``, a line bash runs, declared as one. The host's bench command and a rolling job's
  submit command are shell lines by their keys.
- **One placeholder syntax:** ``{name}``, for the names each command takes (``COMMANDS``' ``placeholders``). Any other
  text stays as it is, other braces included (a JSON argument). In a shell line a value is quoted for the shell; in a
  list, or a split string, it is the text of one argument.
- **A timeout** each, and **its status journaled**: an entry of kind ``command`` in lifecycle.jsonl, with the command's
  name, its form, its program, its exit code, its seconds, and whether it timed out; never its arguments, which may hold
  a secret. A callback is started and never waited for: it is journaled as kind ``callback`` when it starts.

The old form is read for one release: an A/B hook written for ``str.format`` (``{{`` or ``}}`` in it) is formatted as
before, with a warning (``fill_hook``).
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ARGV, STRING, SHELL = "argv", "string", "shell"
FORMS: dict[str, str] = {
    ARGV: "a list of arguments, run as it is",
    STRING: "a string, split as a shell would split it, never run by one",
    SHELL: '{"shell": "<line>"}: a line bash runs, declared as one',
}
#: The journal's kind for a command's status (arbor/lifecycle/__init__.py ``KINDS``).
KIND = "command"

#: Each command a launcher hands Arbor: where it is set, the forms it takes, its placeholders, its timeout, whether
#: Arbor waits for it, and where its status goes (the contract's ``commands``).
COMMANDS: dict[str, dict] = {
    "round_ab": {
        "set": "ARBOR_ROUND_AB (a string), or the config's round_ab.command; with neither, standalone, Arbor's own "
        "(`python3 -m arbor.ab`) for a config that names a workspace and a bench script: the same-node A/B at "
        "a reached target, and at a closed map one more reading of the kept tree, whose mean with the KEEP's "
        'own becomes the bar (`"round_ab": "full"` asks for the A/B at both); '
        '`"round_ab": false` in the config, or ARBOR_ROUND_AB=0, turns the round end\'s A/B off',
        "forms": [ARGV, STRING, SHELL],
        "placeholders": {
            "out": "the directory its summary.json goes in",
            "deadline": "the epoch second by which its last measured pair must end",
        },
        "timeout": "15 minutes past that deadline, at least a minute",
        "waits": True,
        "status": "journaled as kind command, and booked with the round's A/B",
    },
    "bench_command": {
        "set": "component.bench_command",
        "forms": [SHELL],
        "placeholders": {"port": "the port Arbor's server listens on", "out": "the directory its report goes in"},
        "timeout": "the bench turn's cap (timing.component_phase_minutes); with `component.bench_read` the harness "
        "waits for one that outlives its turn, until that cap or the deadline",
        "waits": True,
        "status": "the bench turn runs it; its metric is the iteration's measurement",
    },
    "callbacks": {
        "set": "callbacks, and component.callbacks under a host",
        "forms": [ARGV, STRING, SHELL],
        "placeholders": {
            "event": "the event's name",
            "session": "the session directory",
            "seq": "the event's seq in the journal",
        },
        "timeout": None,
        "waits": False,
        "status": "journaled as kind callback when it starts; its exit status is never read",
    },
    "roll_submit": {
        "set": "ARBOR_ROLL_SUBMIT, a rolling job's",
        "forms": [SHELL],
        "placeholders": {},
        "timeout": "120 s",
        "waits": True,
        "status": "journaled as kind command; the job id it prints is the successor's",
    },
}

_NAME = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class Command:
    """A command in one of the ``FORMS``: ``argv`` for a list or a split string, ``line`` for a shell line."""

    form: str
    argv: tuple[str, ...] = ()
    line: str = ""

    def args(self) -> list[str]:
        """What is executed: the arguments, or bash running the line."""
        return ["bash", "-c", self.line] if self.form == SHELL else list(self.argv)

    @property
    def program(self) -> str:
        """The program it runs, for the journal: never its arguments."""
        return "bash" if self.form == SHELL else Path(self.argv[0]).name


def parse(command, shell: bool = False) -> Command | None:
    """``command`` as a Command, or None when it is none of the forms: an empty list or line, a list holding anything
    but non-empty strings, a string a shell could not split. ``shell``: a plain string is a shell line (the keys whose
    command is one by definition)."""
    if isinstance(command, dict) and set(command) == {SHELL}:
        line = command[SHELL]
        return Command(SHELL, line=line.strip()) if isinstance(line, str) and line.strip() else None
    if isinstance(command, str):
        if not command.strip():
            return None
        if shell:
            return Command(SHELL, line=command.strip())
        try:
            argv = shlex.split(command)
        except ValueError:
            return None
        return Command(STRING, argv=tuple(argv)) if argv else None
    if isinstance(command, list) and command and all(isinstance(a, str) and a for a in command):
        return Command(ARGV, argv=tuple(command))
    return None


def fill(command: Command, values: dict) -> Command:
    """``command`` with each ``{name}`` of ``values`` filled; any other text kept as it is. A value is quoted for the
    shell in a shell line, and is an argument's text in a list or a split string."""

    def sub(text: str, quote: bool) -> str:
        def one(m: re.Match) -> str:
            if m.group(1) not in values:
                return m.group(0)
            value = str(values[m.group(1)])
            return shlex.quote(value) if quote else value

        return _NAME.sub(one, text)

    if command.form == SHELL:
        return Command(SHELL, line=sub(command.line, True))
    return Command(command.form, argv=tuple(sub(a, False) for a in command.argv))


def unfilled(command: Command, values: dict) -> list[str]:
    """The ``{name}`` placeholders left in ``command`` that ``values`` does not name: kept as written, and worth a
    warning (a misspelt placeholder runs as text)."""
    text = [command.line] if command.form == SHELL else list(command.argv)
    return list(dict.fromkeys(m.group(0) for t in text for m in _NAME.finditer(t) if m.group(1) not in values))


def fill_hook(template, values: dict, say=None) -> Command | None:
    """The round-end A/B hook (``template``: a string, a list or a declared shell line) filled; None when it is none of
    the forms. A string written for ``str.format`` (``{{`` or ``}}`` in it) is formatted as before, for one release,
    with a warning: ``{name}`` is filled, and any other braces are kept as they are."""
    if isinstance(template, str) and ("{{" in template or "}}" in template):
        # Doubled braces are str.format's escapes, or a JSON argument's own (nested objects). It is the old form only
        # when str.format takes it: a JSON argument's keys are no fields of ours, and it raises.
        try:
            old = template.format(**values)
        except (KeyError, IndexError, ValueError):
            old = None
        if old is not None:
            (say or (lambda m: print(f"[arbor] {m}", file=sys.stderr, flush=True)))(
                "the A/B hook escapes braces for str.format ({{ or }}): read as before for this release. From "
                "arbor.host 2.11 only {name} placeholders are filled and other braces are kept: write them as they are"
            )
            return parse(old)
    parsed = parse(template)
    return fill(parsed, values) if parsed is not None else None


def errors(command, where: str, forms=(ARGV, STRING, SHELL)) -> list[str]:
    """What is wrong with ``command`` as one of ``forms``."""
    shell = forms == (SHELL,) or list(forms) == [SHELL]
    parsed = parse(command, shell=shell and isinstance(command, str))
    if parsed is None or parsed.form not in forms:
        return [f"{where} must be " + " or ".join(FORMS[f] for f in forms) + f": {command!r}"]
    return []


@dataclass(frozen=True)
class Result:
    """How a command ran: its exit code (None when it timed out or could not start), its seconds, its output when it
    was captured, and why it did not run."""

    rc: int | None
    seconds: float
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    error: str = ""


@dataclass(frozen=True)
class Process:
    """How a command's process is run: at most ``timeout`` seconds (None: no limit); its output kept when
    ``capture``; its environment and its folder (None: this process's own); and ``runner``, which starts it
    (``subprocess.run``'s signature)."""

    timeout: float | None
    capture: bool = False
    env: dict | None = None
    cwd: object = None
    runner: object = subprocess.run


def run(command: Command, *, name: str, process: Process, session=None, iteration: int | None = None) -> Result:
    """Run ``command`` (filled already) to its end, as ``process`` says; its status journaled in ``session``
    (kind ``command``) when there is one. Never raises for the command's own failure."""
    timeout, capture, env, cwd, runner = process.timeout, process.capture, process.env, process.cwd, process.runner
    t0 = time.time()
    rc, timed_out, out, err, why = None, False, "", "", ""
    try:
        p = runner(
            command.args(),
            timeout=timeout,
            env=env,
            cwd=cwd,
            **({"capture_output": True, "text": True} if capture else {}),
        )
        rc = p.returncode
        out, err = (p.stdout or "", p.stderr or "") if capture else ("", "")
    except subprocess.TimeoutExpired:
        timed_out, why = True, f"timed out after {timeout:.0f} s"
    except OSError as exc:
        why = f"{type(exc).__name__}: {exc}"[:300]
    seconds = round(time.time() - t0, 1)
    if session is not None:
        from arbor import lifecycle

        try:
            lifecycle.record(
                session,
                "command",
                name,
                iteration=iteration,
                form=command.form,
                program=command.program,
                rc=rc,
                seconds=seconds,
                timed_out=timed_out,
                **({"error": why} if why else {}),
            )
        except OSError as exc:
            print(f"[arbor] could not journal the {name} command: {exc}", file=sys.stderr, flush=True)
    return Result(rc, seconds, timed_out, out, err, why)


#: What a command's journal entry (kind ``command``) carries, beside the journal's own keys; a callback's entry (kind
#: ``callback``) carries ``form`` and ``program``.
JOURNALED: dict[str, str] = {
    "form": "its form (`forms`)",
    "program": "the program it runs, never its arguments",
    "rc": "its exit code; null when its timeout ended it or it could not start",
    "seconds": "how long it ran",
    "timed_out": "whether its timeout ended it",
    "error": "when it could not start, or timed out: why",
}


def contract() -> dict:
    """The commands as the host contract lists them (arbor/interface.py)."""
    return {
        "forms": dict(FORMS),
        "placeholders": "{name}, for the names each command takes; any other text, other "
        "braces included, is kept as it is",
        "journal": {
            "kind": KIND,
            "name": "the command's name, one of `each`",
            "fields": dict(JOURNALED),
            "callback": "a callback's entry (kind callback) carries its form and program",
        },
        "each": {name: {**spec, "placeholders": dict(spec["placeholders"])} for name, spec in COMMANDS.items()},
    }
