# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A node of the session's own as a sandbox: its commands run by the line that enters the node's container.

A session that is given other nodes runs a branch's agent on one of them. Such a node is no platform's sandbox: whoever
started the session started the same container there, with the session's directory at the path it has at home, and
gave the session the words that run a command in it (a scheduler's step, ``ssh``, a container runtime's ``exec``).
:class:`LaunchLineSandbox` makes those words a :class:`~hyperloom.sandbox.socket.Sandbox`.

A command and its environment reach the node on the launch line's standard input, never in its arguments: a process
list shows arguments to every account of both machines, and the environment holds the LLM gateway's credentials. The
line therefore has to pass its standard input on (``docker exec -i``, not ``docker exec``).

The node's own shell answers with the command's exit code on a line of its own after the command's standard error. A
call that brings no such line did not reach the node, or lost it: it raises
:class:`~hyperloom.sandbox.socket.SandboxUnavailable`, and :class:`~hyperloom.sandbox.socket.SandboxGone` once no call
has reached the node for :attr:`LaunchLineSandbox.gone_after_sec`, after which the handle stays ended. A command cut by
its time limit is unavailable too; what it started on the node may run on, as a scheduler's step outlives its client.

The handle holds nothing of the node: several branches' sandboxes may share one container, so :meth:`kill` ends the
handle and leaves the node's processes to whoever marked them.
"""

from __future__ import annotations

import base64
import secrets
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom.sandbox.socket import (
    NODE_NAME_KEY,
    CommandResult,
    DirEntry,
    EntryKind,
    RunSettings,
    SandboxError,
    SandboxGone,
    SandboxInfo,
    SandboxUnavailable,
)

__all__ = ["GONE_AFTER_SEC", "TEMPLATE", "LaunchLineSandbox", "NodeUnreached"]

#: The template a node's sandbox reports: it was made from none.
TEMPLATE = "node"
#: How long every call may fail to reach the node before the handle counts the node as gone.
GONE_AFTER_SEC = 600.0
#: What the node's shell writes before the command's exit code, on a line of its own after the command's standard error.
_EXIT_MARK = "__hyperloom_launch_line_exit__"
#: The node's shell reads the command from this descriptor, so the command's own standard input is empty.
_COMMAND_FD = 3
_KINDS: Mapping[str, EntryKind] = {"f": "file", "d": "dir", "l": "link"}
_ENCODING = "utf-8"


class NodeUnreached(SandboxError):
    """What ran on a node of the session's own is not known to have ended: the node was not reached, or still runs
    it. Neither unavailable nor gone, which a platform's sandbox may be taken to have ended on: a node's container
    ends nothing by itself, so whoever asked may not go on as if it had."""


@dataclass
class LaunchLineSandbox:
    """The container of the node ``node``, entered by ``launch``: the words that run a command in it, to which
    ``bash -s`` is added. ``gone_after_sec`` is :data:`GONE_AFTER_SEC` unless a test says otherwise. ``on_gone`` is
    told the node and why, once, when the handle ends because no call reached the node for that long."""

    node: str
    launch: tuple[str, ...]
    gone_after_sec: float = GONE_AFTER_SEC
    clock: Callable[[], float] = time.monotonic
    on_gone: Callable[[str, str], None] | None = None
    sandbox_id: str = field(init=False)
    _failing_since: float | None = field(default=None, init=False, repr=False)
    _ended: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.node or not self.launch:
            raise ValueError("a node's sandbox needs the node's name and the line that enters its container")
        self.sandbox_id = f"{TEMPLATE}:{self.node}"

    def info(self) -> SandboxInfo:
        """The handle's id, :data:`TEMPLATE` and the node's name."""
        return SandboxInfo(self.sandbox_id, TEMPLATE, {NODE_NAME_KEY: self.node})

    def run(self, cmd: str, *, background: bool = False, settings: RunSettings = RunSettings()) -> CommandResult:
        """Run a shell command on the node; a background one returns at once with exit code 0 and keeps running.

        Raises:
            ValueError: For an environment name that is no shell name.
            SandboxUnavailable: When the call did not reach the node, lost it, or ran past ``settings.timeout_sec``.
            SandboxGone: When the handle was ended, or no call has reached the node for :attr:`gone_after_sec`.
        """

        if self._ended:
            raise SandboxGone(f"sandbox {self.sandbox_id} ended: {self._ended}")
        script = _script(cmd, background, settings)
        try:
            # The launch line is the operator's own, given with the session's nodes; no shell reads it here.
            done = subprocess.run(
                [*self.launch, "bash", "-s"],
                input=script,
                capture_output=True,
                text=True,
                encoding=_ENCODING,
                errors="replace",
                timeout=settings.timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise self._unreached(f"a command ran past {settings.timeout_sec:g} s") from error
        except OSError as error:
            raise self._unreached(f"the launch line did not start: {error}") from error
        stderr, marked, tail = done.stderr.rpartition(f"\n{_EXIT_MARK} ")
        code = tail.strip()
        if not marked or not code.isdigit():
            said = done.stderr.strip().splitlines()[-1:] or ["nothing"]
            raise self._unreached(f"the launch line exited {done.returncode} and said: {said[0][:300]}")
        self._failing_since = None
        return CommandResult(int(code), done.stdout, stderr)

    def write_file(self, path: str, data: bytes) -> None:
        """Write ``data`` to ``path`` on the node, creating its parent directories.

        Raises:
            OSError: When the node could not write it.
        """

        target = shlex.quote(path)
        delimiter = f"__hl_data_{secrets.token_hex(8)}__"
        encoded = base64.encodebytes(data).decode("ascii")
        command = (
            f"mkdir -p -- \"$(dirname -- {target})\" && base64 -d > {target} <<'{delimiter}'\n{encoded}{delimiter}"
        )
        done = self.run(command)
        if done.exit_code != 0:
            raise OSError(f"{path} could not be written on {self.node}: {done.stderr.strip()}")

    def read_file(self, path: str) -> bytes:
        """The contents of the file at ``path`` on the node.

        Raises:
            FileNotFoundError: When there is no such file.
            OSError: When the node could not read it.
        """

        target = shlex.quote(path)
        done = self.run(f"[ -f {target} ] || exit 44; base64 -w0 -- {target}")
        if done.exit_code == 44:
            raise FileNotFoundError(f"{path} is no file on {self.node}")
        if done.exit_code != 0:
            raise OSError(f"{path} could not be read on {self.node}: {done.stderr.strip()}")
        return base64.b64decode(done.stdout)

    def copy_out(self, path: str, dest: Path) -> int:
        """Copy the file at ``path`` on the node to ``dest`` here and return the byte count. The file crosses in one
        piece: what a session shares with its nodes is on storage both read by path, and is not copied this way."""

        data = self.read_file(path)
        dest.write_bytes(data)
        return len(data)

    def list_entries(self, path: str) -> list[DirEntry]:
        """The entries of the directory ``path`` on the node, sorted by name, each read without following a link.

        Raises:
            FileNotFoundError: When there is no such directory.
            OSError: When the node could not list it.
        """

        target = shlex.quote(path)
        listing = f"[ -d {target} ] || exit 44; find {target} -mindepth 1 -maxdepth 1 -printf '%y\\t%s\\t%f\\0'"
        done = self.run(listing)
        if done.exit_code == 44:
            raise FileNotFoundError(f"{path} is no directory on {self.node}")
        if done.exit_code != 0:
            raise OSError(f"{path} could not be listed on {self.node}: {done.stderr.strip()}")
        entries = []
        for record in filter(None, done.stdout.split("\0")):
            kind, size, name = record.split("\t", 2)
            entries.append(DirEntry(name, _KINDS.get(kind, "other"), int(size)))
        return sorted(entries, key=lambda entry: entry.name)

    def set_timeout(self, timeout_sec: int) -> None:
        """Nothing: a node lives as long as whoever gave it to the session lets it."""

    def kill(self) -> None:
        """End the handle; safe to call again. The node and what runs on it are not the handle's to end: another
        branch's sandbox may share the container, and each ends its own processes by their marks."""

        self._ended = self._ended or "the handle was ended"

    def _unreached(self, why: str) -> SandboxUnavailable | SandboxGone:
        """What a call that did not reach the node raises: unavailable, and gone once none has for too long."""

        now = self.clock()
        if self._failing_since is None:
            self._failing_since = now
        if now - self._failing_since >= self.gone_after_sec:
            self._ended = f"no call reached {self.node} for {self.gone_after_sec:g} s ({why})"
            if self.on_gone is not None:
                self.on_gone(self.node, self._ended)
            return SandboxGone(f"sandbox {self.sandbox_id} ended: {self._ended}")
        return SandboxUnavailable(f"{self.node} was not reached: {why}")


def _script(cmd: str, background: bool, settings: RunSettings) -> str:
    """What the node's shell reads on its standard input: the environment, the directory, the command on a descriptor
    of its own, and the line that says how it ended."""

    lines = []
    for name, value in (settings.envs or {}).items():
        if not name.isidentifier():
            raise ValueError(f"{name!r} is no name a shell can export")
        lines.append(f"export {name}={shlex.quote(value)}")
    delimiter = f"__hl_command_{secrets.token_hex(8)}__"
    fd = _COMMAND_FD
    if background:
        shell = f"setsid nohup bash /dev/fd/{fd} {fd}<<'{delimiter}' >/dev/null 2>&1 </dev/null &"
        ended = "code=0"
    else:
        shell = f"bash /dev/fd/{fd} {fd}<<'{delimiter}' </dev/null"
        ended = "code=$?"
    run = [shell, cmd, delimiter, ended]
    if settings.cwd is not None:
        run = [f"if cd -- {shlex.quote(settings.cwd)}; then", *run, "else code=1; fi"]
    return "\n".join([*lines, *run, f"printf '\\n%s %s\\n' {_EXIT_MARK} \"$code\" >&2", 'exit "$code"', ""])
