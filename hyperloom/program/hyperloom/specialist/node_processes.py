# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The processes of an agent's sandbox in a node's container, found and ended by a command run there.

``python -m hyperloom.specialist.node_processes list|kill NAME=VALUE [GRACE]`` looks on its own machine for what carries
the mark and for every descendant of the marked launchers, marked or not, as a sandbox at home is ended
(:func:`~hyperloom.specialist.agent_watch.sandbox_pids`, :func:`~hyperloom.specialist.agent_watch.kill_marked`), and
prints what it found and what is left as one JSON object (:class:`Marked`). It runs with the session's
interpreter and import path, both at the same place in a node's container (:mod:`hyperloom.toolbox.node_check`). An
exit code other than 0 says that it could not look.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from hyperloom.sandbox.node import import_path
from hyperloom.sandbox.socket import RunSettings, Sandbox, SandboxUnavailable
from hyperloom.specialist.agent_watch import POLL_SECONDS, kill_marked, sandbox_pids

__all__ = ["Marked", "kill_on", "list_on", "main"]

_MODULE = "hyperloom.specialist.node_processes"
_LIST, _KILL = "list", "kill"
#: How long past its grace a kill goes on before it says what is left, and how much longer than the grace the call that
#: runs it may take.
KILL_SECONDS = 8.0
CALL_SECONDS = 20.0
#: How long a look alone may take.
LIST_SECONDS = 60.0


@dataclass(frozen=True)
class Marked:
    """The pids of a sandbox's processes: ``found``, what ran as the node was asked, its launchers aside, and ``left``,
    what ran as it answered, them included."""

    found: tuple[int, ...]
    left: tuple[int, ...]


def list_on(sandbox: Sandbox, mark: str) -> Marked:
    """What runs in ``sandbox``, a node's container, under ``mark`` (``NAME=VALUE``; a value that ends in ``/`` is every
    value that starts so). Blocks; raises as :func:`kill_on`."""

    return _asked(sandbox, (_LIST, mark), LIST_SECONDS)


def kill_on(sandbox: Sandbox, mark: str, grace: float) -> Marked:
    """End what :func:`list_on` finds: SIGTERM, SIGKILL after ``grace``, the launchers last. Blocks.

    Raises:
        SandboxUnavailable, SandboxGone: When the node was not reached, could not look, or its answer cannot be read.
    """

    return _asked(sandbox, (_KILL, mark, f"{grace:g}"), grace + CALL_SECONDS)


def _asked(sandbox: Sandbox, arguments: Sequence[str], timeout: float) -> Marked:
    command = shlex.join([sys.executable, "-m", _MODULE, *arguments])
    done = sandbox.run(command, settings=RunSettings(envs=import_path(), timeout_sec=timeout))
    if done.exit_code != 0:
        said = done.stderr.strip().splitlines()[-1:] or ["nothing"]
        raise SandboxUnavailable(f"{sandbox.sandbox_id} could not look for the processes: {said[0][:300]}")
    try:
        answer = json.loads(done.stdout)
        return Marked(tuple(answer["found"]), tuple(answer["left"]))
    except (ValueError, KeyError, TypeError) as error:
        raise SandboxUnavailable(f"the answer of {sandbox.sandbox_id} cannot be read: {error!r}") from error


async def _end(value: str, variable: str, grace: float) -> None:
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(kill_marked(value, grace, POLL_SECONDS, variable=variable), grace + KILL_SECONDS)


def main(argv: Sequence[str]) -> int:
    """Run ``argv`` (the module's description) on this machine."""

    action, mark = argv[0], argv[1]
    variable, _, value = mark.partition("=")
    found, _ = sandbox_pids(value, variable)
    if action == _KILL:
        asyncio.run(_end(value, variable, float(argv[2])))
    print(json.dumps({"found": sorted(found), "left": sorted(set().union(*sandbox_pids(value, variable)))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
