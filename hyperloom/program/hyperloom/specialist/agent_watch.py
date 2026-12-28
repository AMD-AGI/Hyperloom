# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The watch over a session's agent sandboxes: a process of its own that ends every sandbox once the session's process
is gone, and kills a process of a sandbox that set a device mask reaching beyond the sandbox's cards.

A sandbox's processes carry :data:`MARKER`, set to the sandbox's root, whichever session or process group they moved to,
so the marker is what the watch and every kill select by. Each command runs under a launcher
(:mod:`hyperloom.sandbox.launcher`), a child subreaper that outlives its command for as long as anything it started
runs, so a process that dropped the marker with its environment and detached by a double fork is still the launcher's
descendant, and every kill takes the launchers' trees as well (:func:`sandbox_pids`). The session's process registers
each sandbox's root and cards in a directory of its own (:func:`watch`) and starts the watch with the first; the watch
outlives a SIGKILL of the session, which is how an agent kept running for an hour after its session died. The session's
own kill terminates the watch with its other children and SIGKILLs it seconds later, so a terminated watch ends the
sandboxes at once. A look that fails is logged and the next one tries again; a watch that ended all the same is started
again by :func:`revive`, which an autonomous branch calls through its sandbox as it polls its agent.

The pod allows no device cgroup and no mount or user namespace, so the cards are confined by the environment:
``ROCR_VISIBLE_DEVICES`` names them and every HIP-level mask indexes into what ROCr exposes, so only a ROCr-level mask
a command sets itself can reach another card (:func:`beyond`). The watch reads each process's environment as it was
at exec, which a mask a process sets in its own memory, as Python's ``os.environ`` does, does not change, and a
command run with an emptied environment carries no marker either.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path

from hyperloom_common.proctree import TERM_GRACE_SEC, proc_identity
from hyperloom_common.visible_devices import ROCR_LEVEL_VARS, effective_mask_tokens
from hyperloom.sandbox.launcher import LAUNCHER_SOURCE

#: The environment variable every process of a sandbox carries, set to the sandbox's root.
MARKER = "HYPERLOOM_AGENT_SANDBOX"
#: Set, besides :data:`MARKER`, to ``<root>/<number>`` on every process of one command, so a kill can end one command
#: and spare the others of its sandbox.
PROCESS_MARKER = "HYPERLOOM_AGENT_PROCESS"
#: SIGKILL skips sglang's cleanup and leaves its GPU memory held, so a kill waits this long after SIGTERM first.
GRACE_SECONDS = 30.0
#: The grace when the watch is terminated itself: the session's kill SIGKILLs the watch ``TERM_GRACE_SEC`` after its
#: SIGTERM, so the sandboxes must be gone well before that.
STOP_GRACE_SECONDS = TERM_GRACE_SEC / 3
POLL_SECONDS = 0.1
#: How often the watch looks: a command on a card it may not use has run at most this long.
WATCH_SECONDS = 1.0
#: The file of a sandbox's root the watch says what it killed in.
WATCH_LOG = "watch.log"
REGISTRY_PREFIX = "hyperloom-agent-watch-"
#: The file of the registry the watch's stderr goes to.
WATCH_ERR = "watch.err"
_ENCODING = "utf-8"
_ZOMBIE = "Z"

_watches: dict[int, tuple[subprocess.Popen[bytes], Path]] = {}
#: Every sandbox a process registered, by the process, so a watch started again watches them all.
_sandboxes: dict[int, dict[str, tuple[int, ...]]] = {}
#: The holder of every sandbox that has one, by the process: its pid and start time, so a pid used again since is
#: never taken for it.
_holders: dict[int, dict[str, tuple[int, int]]] = {}


def watch(root: Path, cards: tuple[int, ...], holder: int | None = None) -> tuple[int, Path] | None:
    """Have this process's watch confine the processes of the sandbox at ``root`` to ``cards`` and end them once this
    process is gone, starting the watch when none runs for this process; what :func:`revive` returns. ``holder`` is
    the pid of the sandbox's holder, whose namespaces its commands share (a bubblewrap sandbox's pid 1): the watch
    SIGKILLs it once the sandbox's processes ended, which ends the namespaces."""

    owner = os.getpid()
    _sandboxes.setdefault(owner, {})[str(root)] = cards
    identity = None if holder is None else proc_identity(holder)
    if holder is not None and identity is not None:
        _holders.setdefault(owner, {})[str(root)] = (holder, identity[1])
    ended = revive()
    _register(_watches[owner][1], str(root), cards)
    return ended


def revive() -> tuple[int, Path] | None:
    """Start this process's watch again over every sandbox it registered when the watch is not running; the exit
    status of the watch that ended and the file its stderr is in, ``None`` when it runs or none was started."""

    owner = os.getpid()
    running = _watches.get(owner)
    ended = None if running is None else running[0].poll()
    if running is not None and ended is None or not _sandboxes.get(owner):
        return None
    registry = Path(tempfile.gettempdir()) / f"{REGISTRY_PREFIX}{owner}"
    registry.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", __name__, str(owner), str(registry)]
    with (registry / WATCH_ERR).open("ab") as err:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=err, stderr=err, start_new_session=True)
    _watches[owner] = (process, registry)
    for root, cards in _sandboxes[owner].items():
        _register(registry, root, cards)
    return None if ended is None else (ended, registry / WATCH_ERR)


def _register(registry: Path, root: str, cards: tuple[int, ...]) -> None:
    entry = registry / f"{hashlib.sha256(root.encode()).hexdigest()[:16]}.json"
    written = entry.with_suffix(".tmp")
    holder = _holders.get(os.getpid(), {}).get(root)
    document = {"root": root, "cards": list(cards), "holder": None if holder is None else list(holder)}
    written.write_text(json.dumps(document), encoding=_ENCODING)
    written.replace(entry)


def beyond(environ: Mapping[str, str], cards: Collection[int]) -> str:
    """The ROCr-level mask of ``environ`` that reaches a card outside ``cards``, as ``NAME=value``, or that it sets none
    and so reaches every card; empty when it reaches none. An empty mask and a UUID name no card of ``cards``."""

    for name in ROCR_LEVEL_VARS:
        if name in environ:
            tokens = effective_mask_tokens(environ[name])
            within = tokens and all(token.isdigit() and int(token) in cards for token in tokens)
            return "" if within else f"{name}={environ[name]}"
    return f"no {ROCR_LEVEL_VARS[0]}"


def marked_pids(value: str) -> list[int]:
    """The live processes whose environment sets :data:`MARKER` to ``value``; a zombie, which has ended and only waits
    for its parent to reap it, shows no environment."""

    return [pid for pid, environ in _marked() if environ[MARKER] == value]


def sandbox_pids(marker: str, variable: str = MARKER) -> tuple[set[int], set[int]]:
    """The live processes of the sandbox, or of the command, whose processes set ``variable`` to ``marker``: those
    carrying it and every descendant of its launchers, marked or not; and its launchers, which are the marked processes
    running the launcher's source. A ``marker`` that ends in ``/`` is a directory and stands for every sandbox rooted
    below it."""

    mark, below = f"{variable}={marker}".encode(), marker.endswith("/")
    parents: dict[int, list[int]] = {}
    marked: set[int] = set()
    for pid in _pids():
        try:
            state, ppid = _stat(pid)
            if state == _ZOMBIE:
                continue
            parents.setdefault(ppid, []).append(pid)
            environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            if mark in environ or below and any(entry.startswith(mark) for entry in environ):
                marked.add(pid)
        except (OSError, ValueError, IndexError):
            continue
    launchers = {pid for pid in marked if _is_launcher(pid)}
    found, stack = marked - launchers, list(launchers)
    while stack:
        for child in parents.get(stack.pop(), ()):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found - launchers, launchers


async def kill_marked(
    marker: str,
    grace_seconds: float,
    poll_seconds: float,
    reap: Callable[[], object] = lambda: None,
    variable: str = MARKER,
) -> None:
    """SIGTERM every process whose processes set ``variable`` to ``marker`` (:func:`sandbox_pids`), SIGKILL what is
    left after ``grace_seconds``, then the launchers; return once none is left. A launcher with nothing left ends by
    itself once it has said how its command ended, and is killed only when the next look still finds it. ``reap``
    collects a child of this process that ended, which would otherwise linger as a zombie."""

    until = time.monotonic() + grace_seconds
    termed: set[int] = set()
    emptied = False
    while True:
        reap()
        pids, launchers = sandbox_pids(marker, variable)
        if not pids and not launchers:
            return
        if not pids:
            # Killed last: a launcher gone first would leave what it still holds to init.
            if emptied:
                _signal(launchers, signal.SIGKILL)
            emptied = True
        elif time.monotonic() >= until:
            _signal(pids, signal.SIGKILL)
        else:
            _signal(pids - termed, signal.SIGTERM)
            termed.update(pids)
        await asyncio.sleep(poll_seconds)


def _pids() -> Iterator[int]:
    return (int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit())


def _stat(pid: int) -> tuple[str, int]:
    fields = Path(f"/proc/{pid}/stat").read_text(encoding=_ENCODING, errors="replace").rsplit(")", 1)[1].split()
    return fields[0], int(fields[1])


def _is_launcher(pid: int) -> bool:
    try:
        return LAUNCHER_SOURCE.encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False


def _marked() -> Iterator[tuple[int, dict[str, str]]]:
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "environ").read_bytes()
        except OSError:
            continue
        if f"{MARKER}=".encode() in raw:
            environ = dict(item.decode(errors="replace").partition("=")[::2] for item in raw.split(b"\0") if item)
            if MARKER in environ:
                yield int(entry.name), environ


def _registered(registry: Path, say: Callable[[str], None]) -> dict[str, tuple[int, ...]]:
    """The cards of every sandbox ``registry`` holds, by root; an entry that cannot be read is said and left out, so
    the other sandboxes are still confined."""

    sandboxes = {}
    for entry in registry.glob("*.json"):
        try:
            document = json.loads(entry.read_text(encoding=_ENCODING))
            sandboxes[document["root"]] = tuple(document["cards"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            say(f"the registry entry {entry.name} cannot be read: {error!r}")
    return sandboxes


class _Log:
    """What the watch says of itself, in the log of every sandbox it knows, or on its stderr when none takes it; a line
    said at every look is written once, until a look no longer says it."""

    def __init__(self) -> None:
        self.roots: tuple[str, ...] = ()
        self._said: set[str] = set()
        self._saying: set[str] = set()

    def say(self, what: str) -> None:
        self._saying.add(what)
        if what in self._said:
            return
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} watch: {what}\n"
        written = False
        for root in self.roots:
            try:
                with (Path(root) / WATCH_LOG).open("a", encoding=_ENCODING) as log:
                    log.write(line)
            except OSError:
                continue
            written = True
        if not written:
            print(line, end="", file=sys.stderr, flush=True)

    def looked(self) -> None:
        self._said, self._saying = self._saying, set()


def _confine(sandboxes: Mapping[str, tuple[int, ...]]) -> None:
    """SIGKILL every process of ``sandboxes`` whose environment reaches beyond its sandbox's cards, at once: a server
    left to start would take memory on a card a measurement runs on."""

    for pid, environ in _marked():
        root = environ[MARKER]
        reaches = beyond(environ, sandboxes[root]) if root in sandboxes else ""
        if not reaches:
            continue
        said = f"killed by the sandbox: {reaches} reaches beyond its cards {list(sandboxes[root])}"
        _tell(pid, said)
        _signal([pid], signal.SIGKILL)
        with (Path(root) / WATCH_LOG).open("a", encoding=_ENCODING) as log:
            log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} pid {pid} {said}\n")


def _tell(pid: int, said: str) -> None:
    """Say ``said`` on the stderr of the process about to be killed, which is what its agent reads of the command; a
    killed process has no descriptors left to write to."""

    try:
        with open(f"/proc/{pid}/fd/2", "a", encoding=_ENCODING) as stderr:
            stderr.write(f"\n{said}\n")
    except OSError:
        return


async def _end(roots: Iterable[str], grace_seconds: float) -> None:
    await asyncio.gather(*(kill_marked(root, grace_seconds, POLL_SECONDS) for root in roots))


def _end_holders(registry: Path) -> None:
    """SIGKILL the holder each entry of ``registry`` names, when that pid is still the process it was."""

    for entry in registry.glob("*.json"):
        try:
            pid, started = json.loads(entry.read_text(encoding=_ENCODING)).get("holder") or (0, 0)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        identity = proc_identity(pid) if pid > 0 else None
        if identity is not None and identity[1] == started:
            _signal([pid], signal.SIGKILL)


def main(argv: Sequence[str]) -> int:
    """Watch the sandboxes ``argv``'s registry holds while ``argv``'s owner, this process's parent, runs or until a
    SIGTERM, then end them all and remove the registry; a watch that fails keeps it, for the traceback in
    :data:`WATCH_ERR` and for :func:`revive`."""

    owner, registry = int(argv[0]), Path(argv[1])
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    log = _Log()
    grace = STOP_GRACE_SECONDS if _watch(owner, registry, log) else GRACE_SECONDS
    asyncio.run(_end(_registered(registry, log.say), grace))
    _end_holders(registry)
    shutil.rmtree(registry)
    return 0


def _watch(owner: int, registry: Path, log: _Log) -> bool:
    """Confine the sandboxes ``registry`` holds while ``owner`` runs; whether a SIGTERM ended the watch."""

    while os.getppid() == owner:
        _look(registry, log)
        if signal.sigtimedwait([signal.SIGTERM], WATCH_SECONDS) is not None:
            return True
    return False


def _look(registry: Path, log: _Log) -> None:
    """One look over the sandboxes; one that fails is said and the next look tries again, as a watch that ended would
    leave every sandbox unconfined."""

    try:
        unread: list[str] = []
        sandboxes = _registered(registry, unread.append)
        log.roots = tuple(sandboxes)
        for what in unread:
            log.say(what)
        _confine(sandboxes)
    except OSError as error:
        log.say(f"a look failed and is tried again: {error!r}")
    log.looked()


def _signal(pids: Iterable[int], number: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, number)
        except ProcessLookupError:
            continue


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


__all__ = [
    "GRACE_SECONDS",
    "MARKER",
    "POLL_SECONDS",
    "PROCESS_MARKER",
    "REGISTRY_PREFIX",
    "STOP_GRACE_SECONDS",
    "WATCH_ERR",
    "WATCH_LOG",
    "WATCH_SECONDS",
    "beyond",
    "kill_marked",
    "marked_pids",
    "revive",
    "sandbox_pids",
    "watch",
]
