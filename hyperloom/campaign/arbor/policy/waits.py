# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The waits of a server turn and a bench turn, written by the harness as scripts.

A server turn waits for the server to come up, a bench turn for the bench to end. The prompts gave each a command
for the Monitor tool. In a headless turn that tool takes no command it cannot check as read-only: anything with
``curl``, ``docker exec``, ``kill -0`` or a script is answered "This command requires approval", and no one is
there to approve. So every server and bench turn spent calls on commands that were refused, looked the tool up
first, and then waited with a script of its own, which decided by itself what a healthy server is.

So the harness writes the wait, and the turn runs it with one Bash call in the background: the turn is told when
it ends, and reads one word. That call is not refused, and it has no time limit of its own (a Bash call in the
foreground is cut after ten minutes at most, and a cold start or a long replay runs longer).

- **The server's** (``server_script``): ``HEALTHY`` when the health endpoint answers, on this host or, with a
  container, inside it; ``EXITED`` when the server's process is gone; ``TIMEOUT`` at its bound. It does not read
  the log for errors: a traceback a server prints at every start and goes on from is no crash, and a pattern that
  took it for one sent turns to fix a server that was coming up. The process and the endpoint say what is so; the
  log is the turn's to read when the word is not ``HEALTHY``.
- **The bench's** (``bench_script``): ``WRITTEN`` when the output file is there, ``ENDED`` when the bench's process
  is gone without one, ``TIMEOUT`` at its bound.

Each ends with ``DONE`` on a line of its own, whatever the word. The harness still decides for itself afterwards:
it asks the server's health after the turn, and reads the bench's output file. The script only spares the turn.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path

SERVER, BENCH = "wait_server.sh", "wait_bench.sh"
HEALTHY, EXITED, TIMEOUT, WRITTEN, ENDED, DONE = "HEALTHY", "EXITED", "TIMEOUT", "WRITTEN", "ENDED", "DONE"
#: How long a wait runs when its caller gives no bound, and how often each looks.
SERVER_BOUND_S, BENCH_BOUND_S = 1800, 14400
SERVER_EVERY_S, BENCH_EVERY_S = 10, 30
#: A server's process is asked for only after this long: its launch needs a moment to be there.
GRACE_S = 20
#: How long one look may take. A port that accepts and never answers, or a `docker exec` that hangs, held the
#: script past its bound: the bound is read between looks.
LOOK_S, EXEC_S = 5, 30
#: How many looks in a row must find the process gone before the script says so, as the harness's own poll needs
#: two. Only "no such process" counts (the look's exit code 1): a look that failed, a `docker exec` that timed out
#: or could not run, says nothing about the server.
GONE_LOOKS = 2
#: The longest one pass of a script can take past its bound, which is read between passes: a server's health asked
#: on the host and in the container, its process asked for in the container, each hung to its limit, and the
#: sleep; a bench's is its sleep. A caller keeps at least this between the bound and the turn's own end
#: (``pass_s``).
SERVER_PASS_S = LOOK_S + 2 * EXEC_S + SERVER_EVERY_S
BENCH_PASS_S = BENCH_EVERY_S


def pass_s(what: str) -> float:
    """How long one pass of the ``what`` ("server" or "bench") script can take at most."""
    return float(SERVER_PASS_S if what == "server" else BENCH_PASS_S)


_HEAD = "#!/bin/bash\n# Written by Arbor (arbor/policy/waits.py). Run it with one Bash call in the background.\n"
#: Whether the process whose PID a file holds still runs. One that has ended and was not reaped yet (a zombie: its
#: parent has not asked for it) still answers `kill -0`, for as long as that parent lives. A wait that took it for
#: running went to its bound over a server that had died in its first seconds.
_RUNS = ("runs() {\n"
         "  local p state\n"
         "  p=$(cat \"$1\" 2>/dev/null)\n"
         "  [ -n \"$p\" ] && kill -0 \"$p\" 2>/dev/null || return 1\n"
         "  state=$(sed 's/.*) //' \"/proc/$p/stat\" 2>/dev/null | cut -c1)\n"
         "  [ \"$state\" != Z ]\n"
         "}\n")


@dataclass(frozen=True)
class Process:
    """How the server's script knows the server's process. ``container``: one to ask inside too (``docker exec``),
    and whose processes ``pattern`` (a ``pgrep -f`` pattern, bracketed so that it does not match itself) names the
    server among. ``pid_file``: for a server on this host, the file its launch writes its PID to. With neither a
    pattern nor a PID file the script knows no process, and waits for the endpoint or its bound."""

    container: str = ""
    pattern: str = ""
    pid_file: Path | str | None = None


@dataclass(frozen=True)
class Pace:
    """How long the server's script waits and how often it looks. ``bound_s``: its bound (None:
    ``SERVER_BOUND_S``). ``every_s``: the sleep between two looks. ``grace_s``: how long after its start the
    script first asks for the server's process."""

    bound_s: float | None = None
    every_s: float = SERVER_EVERY_S
    grace_s: float = GRACE_S


#: A server's script that is told of no process, and one that keeps the module's own times.
NO_PROCESS, SERVER_PACE = Process(), Pace()


def server_script(port, *, process: Process = NO_PROCESS, pace: Pace = SERVER_PACE,
                  health_path: str = "/health") -> str:
    """The script that waits for a server on ``port``. ``process``: how it knows the server's process
    (``Process``). ``pace``: its bound and how often it looks (``Pace``). ``health_path``: the framework's.
    Every look has a time limit of its own (``LOOK_S``, ``EXEC_S``), and the process is gone after
    ``GONE_LOOKS`` looks in a row that found none."""
    container, pattern, pid_file = process.container, process.pattern, process.pid_file
    bound_s, every_s, grace_s = pace.bound_s, pace.every_s, pace.grace_s
    ask = f"curl -sf -m {LOOK_S} {shlex.quote(f'http://localhost:{int(port)}{health_path}')} >/dev/null 2>&1"
    health = ask
    if container:
        health += f" || timeout {EXEC_S} docker exec {shlex.quote(container)} {ask}"
    if pid_file is not None:
        pid = shlex.quote(str(pid_file))
        alive = f"runs {pid}"
    elif container and pattern:
        alive = (f"timeout {EXEC_S} docker exec {shlex.quote(container)} pgrep -f {shlex.quote(pattern)} "
                 f">/dev/null 2>&1")
    elif pattern:
        alive = f"pgrep -f {shlex.quote(pattern)} >/dev/null 2>&1"
    else:
        alive = ""
    gone = (f"  if [ $(( $(date +%s) - start )) -ge {int(grace_s)} ]; then\n"
            f"    {alive}; rc=$?\n"
            f"    if [ $rc -eq 1 ]; then gone=$((gone + 1)); else gone=0; fi\n"
            f"    if [ $gone -ge {GONE_LOOKS} ]; then echo {EXITED}; break; fi\n"
            f"  fi\n"
            if alive else "")
    return (_HEAD
            + f"# One word: {HEALTHY} (the health endpoint answers), {EXITED} (the server's process is gone), or\n"
              f"# {TIMEOUT}; then {DONE}.\n"
            + (_RUNS if pid_file is not None else "")
            + f"start=$(date +%s); gone=0\n"
              f"while true; do\n"
              f"  if {health}; then echo {HEALTHY}; break; fi\n"
            + gone
            + f"  if [ $(( $(date +%s) - start )) -ge {int(bound_s or SERVER_BOUND_S)} ]; then echo {TIMEOUT}; break; fi\n"
              f"  sleep {every_s:g}\n"
              f"done\n"
              f"echo {DONE}\n")


def bench_script(output=None, pid_file=None, *, bound_s: float | None = None,
                 every_s: float = BENCH_EVERY_S) -> str:
    """The script that waits for a bench. ``output``: the file the bench writes when it is through (None for a
    bench whose result the turn reads itself: the wait is then for the process alone). ``pid_file``: the file the
    detached bench wrote its PID to."""
    lines = []
    if output is not None:
        lines.append(f"  if [ -s {shlex.quote(str(output))} ]; then echo {WRITTEN}; break; fi\n")
    if pid_file is not None:
        pid = shlex.quote(str(pid_file))
        # Two looks, as for a server: a bench that ended between this pass's look at its output and its look at
        # the process has written its file, and the next pass says so.
        lines.append(f"  if [ -s {pid} ]; then\n"
                     f"    if runs {pid}; then gone=0; else gone=$((gone + 1)); fi\n"
                     f"    if [ $gone -ge {GONE_LOOKS} ]; then echo {ENDED}; break; fi\n"
                     f"  fi\n")
    return (_HEAD
            + f"# One word: {WRITTEN} (the bench's output file is there), {ENDED} (the bench's process is gone), or\n"
              f"# {TIMEOUT}; then {DONE}.\n"
            + (_RUNS if pid_file is not None else "")
            + "start=$(date +%s); gone=0\n"
              "while true; do\n"
            + "".join(lines)
            + f"  if [ $(( $(date +%s) - start )) -ge {int(bound_s or BENCH_BOUND_S)} ]; then echo {TIMEOUT}; break; fi\n"
              f"  sleep {every_s:g}\n"
              f"done\n"
              f"echo {DONE}\n")


def write(directory, name: str, text: str) -> Path:
    """Write a wait script into ``directory`` (the iteration's, or the session's), executable; its path."""
    path = Path(directory) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{name}.tmp")
    tmp.write_text(text)
    tmp.chmod(0o755)
    tmp.replace(path)
    return path


def says(path, words: str, what: str, once: str = "start it once") -> str:
    """The prompt's lines for a wait: how the turn runs the script at ``path``. ``words``: what its one word can
    be, in the prompt's words; ``what``: what is waited for ("startup", "the bench"); ``once``: how often the turn
    starts it (a server turn that starts the server again waits again)."""
    return (f"Wait for {what} with ONE **Bash** call that runs the harness's wait script **in the background**\n"
            f"   (`run_in_background: true`):\n"
            f"   ```bash\n"
            f"   bash {shlex.quote(str(path))}\n"
            f"   ```\n"
            f"   You are told when it ends: read its output then. It is one word, {words}, and then `{DONE}`.\n"
            f"   Wait this way and no other, and {once}. The Monitor tool refuses a command like this in a\n"
            f"   headless turn (\"This command requires approval\", and no one is there to approve), a Bash call\n"
            f"   in the foreground is cut after ten minutes, and a wait of your own decides by itself what the\n"
            f"   harness has already decided.")
