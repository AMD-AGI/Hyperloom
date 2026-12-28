# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A branch's agent sandbox in a remote ``dev`` sandbox of the hosted backend.

The ``dev`` template mounts the shared storage the session directory is on at the path it has on this host, so every
file below the session directory -- the sandbox's root, its logs, the worktree a command imports, the agent's
checkout -- is written and read here directly. Only process control goes through the sandbox's command API: a start
runs a launcher (:data:`LAUNCH_SCRIPT`) detached, which runs the command in a session of its own with its output
appended to a numbered log under the root, and writes its pid and then its exit code into files this host made
beforehand. A file this host made is opened afresh at every
read, which the shared storage revalidates; a file the sandbox made would show here only after its directory's cache
expired.

The sandbox's account and this host's, and the next leg's, may be different accounts of one group, so the root is the
group's: below storage set up to be shared its directories are made ``2775`` and the files this host makes for the
launcher ``664`` (both by ``fchmod``, whatever the umask; elsewhere the umask decides, and no link is followed on the
way, :mod:`~hyperloom_common.shared_storage`), its scripts are replaced by rename, never rewritten in place, and the
launcher runs under umask ``002``, so what the sandbox makes there -- its home, its caches, what a command writes -- is
the group's too.

Every process a command starts carries :data:`~hyperloom.specialist.agent_watch.MARKER` set to the root, and
:data:`PROCESS_MARKER` set to the root and the command's number, so a kill (:data:`PROCS_SCRIPT`) ends a command's or
the whole sandbox's processes, whatever session they moved to. A platform's sandbox is a container of its own: nothing
else runs in it, so no wrapper confines ``pkill`` and no watch confines the cards, and what dropped its mark ends with
the container.

A process whose launcher and command are gone without an exit code, or whose sandbox ended, ends with :data:`LOST`
and a line in its log naming the cause; :meth:`RemoteProcess.output` probes for that every
:attr:`RemoteAgentSandbox.probe_seconds`.

A command runs on the sandbox's own environment with only what :func:`forwarded_env` takes from this host's (the LLM
gateway, its credentials and models, the session id, the CA variables naming the hosting layer's bundle, which the dev template must build
at the same path the app container's ``start.sh`` does) and the
sandbox's own home, Claude config, caches and a temporary directory on the sandbox's local disk, where HIP unbundles
its code objects. Commands run as root there, as the Claude CLI accepts only in a sandbox it is told of. The platform
sets the device mask; a mask the caller passes is dropped.

A node's container is the other kind of remote sandbox (:attr:`RemoteAgentSandbox.node_cards`): it shows every card of
its node and may hold several branches, so a branch's commands are pinned to the cards the branch was given there
(:func:`~hyperloom_common.visible_devices.pin_cards`), and each sandbox has a temporary directory of its own. Its home
and its cache directory are in that one, on the node's own disk, and not below the root: only its logs, its
scripts, its pid and exit files and the agent CLI's directory are in the session directory
(:attr:`RemoteAgentSandbox.home`). Nor does it end anything by itself, so a command there runs under the subreaper a
command at home runs under (:mod:`hyperloom.sandbox.launcher`): what it starts and what then emptied its environment,
renamed itself or detached is still that launcher's descendant, and every kill ends the launcher's tree with what
carries the mark (:mod:`~hyperloom.specialist.node_processes`). No wrapper keeps an agent's ``pkill`` off the launcher
there, as one does at home: a launcher an agent killed by its pid or as ``python3`` leaves what dropped its mark to the
container's init, where no kill finds it; the launcher's own command line holds no word of the agent's command, so a
``pkill -f`` of what the agent runs does not match it.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import math
import os
import shlex
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from hyperloom_common.visible_devices import GPU_MASK_ENV_NAMES, pin_cards
from hyperloom.common.env_safety import AGENT_CLI_ENV_NAMES, AGENT_CLI_SECRET_ENV_NAMES, agent_cli_inherits_secrets
from hyperloom_common.credential_names import is_credential_env_name
from hyperloom_common.llm.llm_config import LLM_GATEWAY_ENV_PREFIXES
from hyperloom_common.shared_storage import child_umask, create_shared_file, make_shared_dirs, write_shared_text
from hyperloom.sandbox.socket import RunSettings, Sandbox, SandboxGone, SandboxUnavailable
from hyperloom.sandbox.launch_line import NodeUnreached
from hyperloom.sandbox.launcher import LAUNCHER_SOURCE
from hyperloom.frameworks.traits import sandbox_env
from hyperloom.repo.isolated_git import AGENT_IDENTITY
from hyperloom.specialist.agent_onboarding import ENCODING, CommandResult, ended_in_cancel
from hyperloom.specialist.agent_sandbox import HOME_DIR, TIMED_OUT, read_tail
from hyperloom.specialist.backends.claude import CONFIG_ENV, STATE_DIRNAME
from hyperloom.specialist.agent_watch import GRACE_SECONDS, MARKER, PROCESS_MARKER
from hyperloom.specialist.node_processes import kill_on, list_on

logger = logging.getLogger(__name__)

#: The exit code of a process that ended with no exit code of its own, as a SIGKILL reports it.
LOST = 137
#: How often a running process is probed for a launcher that is gone or a sandbox that ended.
PROBE_SECONDS = 30.0
#: How long one call that starts, probes or lists processes may take.
CONTROL_SECONDS = 60.0
#: How often a node is asked to end what a sandbox ran there before the kill counts as not confirmed.
NODE_KILL_TRIES = 2
#: The sandbox's temporary directory, on its local disk.
SANDBOX_TMP = "/tmp/hl"
BIN_DIR, LOG_DIR, RUN_DIR, CACHE_DIR = "bin", "logs", "run", "cache"
LAUNCHER, PROCS = "hl-launch.sh", "hl-procs.sh"
#: Where, below its own directory, the agent CLI keeps a file for each of its running processes.
CLI_PROCESS_DIR = "sessions"
#: The scripts' mode: run by the sandbox's account, rewritten by none (a new leg's account replaces them by rename).
_SCRIPT_MODE = 0o755
#: How long a start waits, in tenths of a second, for the launcher to write its pid.
_START_TENTHS = 100

_SUBREAPER = shlex.quote(LAUNCHER_SOURCE)
LAUNCH_SCRIPT = f"""#!/bin/bash
# hl-launch.sh RUN N LOG CWD: run $HL_COMMAND in CWD, in a session of its own, its output appended to LOG; write
# "LAUNCHER COMMAND" pids to RUN/N.pid and the exit code to RUN/N.exit. Only the command carries the marks, so a kill
# leaves the launcher to write how the command ended. On shared storage HL_UMASK makes what it and the command make the
# group's to write, as the next leg's account may be another one of it. With HL_PYTHON the command runs under the
# subreaper a sandbox at home runs its commands under: COMMAND is then its pid, it says on a pipe how the command ended,
# and it stays while anything the command started runs.
if [ -n "$HL_UMASK" ]; then umask "$HL_UMASK"; fi
run=$1 n=$2 log=$3 cwd=$4
command=$HL_COMMAND python=$HL_PYTHON
export PATH="${{HL_PATH_PREFIX:+$HL_PATH_PREFIX:}}$PATH"
export PYTHONPATH="$HL_PYTHONPATH${{PYTHONPATH:+:$PYTHONPATH}}"
root=$HL_ROOT
unset HL_COMMAND HL_PATH_PREFIX HL_PYTHON HL_PYTHONPATH HL_ROOT HL_UMASK
mkdir -p "$TMPDIR" "$HOME" "$XDG_CACHE_HOME"
marks=("{MARKER}=$root" "{PROCESS_MARKER}=$root/$n")
if ! cd "$cwd" 2>>"$log"; then
  echo "$$" >"$run/$n.pid"
  code=1
elif [ -n "$python" ]; then
  exec 4< <(exec env "${{marks[@]}}" "HL_COMMAND=$command" setsid "$python" -I -c {_SUBREAPER} 3 \
    bash -c 'exec env -u HL_COMMAND bash -c "$HL_COMMAND"' 3>&1 >>"$log" 2>&1 </dev/null)
  echo "$$ $!" >"$run/$n.pid"
  read -r code <&4 || code={LOST}
  [ "$code" -lt 0 ] && code=$((128 - code))
else
  env "${{marks[@]}}" setsid bash -c "$command" >>"$log" 2>&1 </dev/null &
  child=$!
  echo "$$ $child" >"$run/$n.pid"
  wait "$child"
  code=$?
fi
echo "$code" >"$run/$n.exit"
"""

PROCS_SCRIPT = """#!/bin/bash
# hl-procs.sh list|kill NAME=VALUE [GRACE]: the processes whose environment holds NAME=VALUE; kill sends them SIGTERM
# and, GRACE seconds later, SIGKILL to what is left.
mark=$2
marked() {
  for environ in /proc/[0-9]*/environ; do
    pid=${environ#/proc/}
    pid=${pid%/environ}
    [ "$pid" != "$$" ] && grep -qzxF -- "$mark" "$environ" 2>/dev/null && echo "$pid"
  done
}
pids=$(marked)
if [ "$1" = list ]; then
  echo $pids
  exit 0
fi
[ -z "$pids" ] && exit 0
kill -TERM $pids 2>/dev/null
end=$((SECONDS + $3))
while [ -n "$pids" ] && [ "$SECONDS" -lt "$end" ]; do
  sleep 0.5
  pids=$(marked)
done
[ -n "$pids" ] && kill -KILL $pids 2>/dev/null
exit 0
"""


def forwarded_env(environ: Mapping[str, str]) -> dict[str, str]:
    """What a remote sandbox's commands take from ``environ``, this host's environment: never all of it, whose paths
    and settings are this host's. The agent CLI's names (:data:`~hyperloom.common.env_safety.AGENT_CLI_ENV_NAMES`) and
    the gateway's settings by prefix; its credentials unless ``HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV=0``."""

    secrets = agent_cli_inherits_secrets()
    return {name: value for name, value in environ.items() if _forwarded(name, secrets)}


def _forwarded(name: str, secrets: bool) -> bool:
    gateway = name.startswith(LLM_GATEWAY_ENV_PREFIXES)
    if name in AGENT_CLI_SECRET_ENV_NAMES or (gateway and is_credential_env_name(name)):
        return secrets
    return gateway or name in AGENT_CLI_ENV_NAMES


def claude_config_dir(root: Path) -> Path:
    """Where the Claude CLI of the sandbox at ``root`` keeps its state and transcripts."""
    return root / HOME_DIR / STATE_DIRNAME


def forget_cli_processes(config: Path) -> None:
    """Remove what the agent CLI keeps of its own processes below its directory ``config``
    (:data:`CLI_PROCESS_DIR`): a file for each process, a key of the process among them. They mean nothing once the
    process has ended, and ``config`` is in the session directory, which is archived and may be served. Only for a
    sandbox whose processes are known to have ended. The transcripts beside them are not touched: a link in the
    directory's place is left alone, as is a directory in it, and a file that cannot be removed is left and logged."""

    directory = config / CLI_PROCESS_DIR
    if directory.is_symlink() or not directory.is_dir():
        return
    for entry in list(directory.iterdir()):
        try:
            if entry.is_symlink() or entry.is_file():
                entry.unlink()
        except OSError:
            logger.warning("%s could not be removed", entry, exc_info=True)


@dataclass
class RemoteProcess:
    """Command ``number`` of ``owner``, its output in ``log``."""

    owner: RemoteAgentSandbox
    number: int
    log: Path
    _code: int | None = field(default=None, init=False, repr=False)
    _probed_at: float = field(default=-math.inf, init=False, repr=False)

    @property
    def returncode(self) -> int | None:
        if self._code is None:
            self._code = _code_in(self.exit_file)
        return self._code

    async def output(self) -> str:
        await self.check()
        return await asyncio.to_thread(read_tail, self.log)

    async def check(self) -> None:
        """Probe the process, once :attr:`RemoteAgentSandbox.probe_seconds` passed since the last probe, for a
        launcher gone without an exit code or a sandbox that ended."""

        if self.returncode is None and self.owner.clock() - self._probed_at >= self.owner.probe_seconds:
            await self._probe()

    async def kill(self) -> None:
        """SIGTERM every process of the command, SIGKILL what is left after the grace; return once none is left."""

        try:
            await self.owner.kill_marked(f"{PROCESS_MARKER}={self.owner.root}/{self.number}")
        except SandboxGone as error:
            self._lost(f"the sandbox ended: {error}")
            return
        if self.returncode is None:
            await self._probe()

    async def _probe(self) -> None:
        self._probed_at = self.owner.clock()
        pid, done = shlex.quote(str(self.pid_file)), shlex.quote(str(self.exit_file))
        # A zombie still answers `kill -0`, and a sandbox whose PID 1 reaps nothing keeps a dead launcher as one.
        probe = (
            'up() { kill -0 "$1" 2>/dev/null || return 1; '
            'case "$(sed \'s/.*) //\' /proc/"$1"/stat 2>/dev/null)" in Z*) return 1;; esac; }; '
            f"read launcher command < {pid}; if [ -s {done} ]; then cat {done}; "
            'elif up "$launcher" || up "$command"; then echo running; '
            "else echo gone; fi"
        )
        try:
            state = (await self.owner.control(probe)).stdout.strip()
        except SandboxGone as error:
            self._lost(f"the sandbox ended: {error}")
            return
        except SandboxUnavailable:
            logger.warning("process %s of %s could not be probed", self.number, self.owner.root, exc_info=True)
            return
        if state.lstrip("-").isdigit():
            self._code = int(state)
        elif state == "gone":
            self._lost("its launcher and command are gone and left no exit code")

    def _lost(self, cause: str) -> None:
        if self._code is not None:
            return
        self._code = LOST
        with self.log.open("a", encoding=ENCODING) as log:
            log.write(f"\n{cause}; exit {LOST}\n")

    @property
    def pid_file(self) -> Path:
        """Where the launcher writes its pid and the command's."""
        return self.owner.root / RUN_DIR / f"{self.number}.pid"

    @property
    def exit_file(self) -> Path:
        """Where the launcher writes the command's exit code."""
        return self.owner.root / RUN_DIR / f"{self.number}.exit"


@dataclass
class RemoteAgentSandbox:
    """Commands in the remote ``sandbox``, its ``cards`` the platform's, importing ``python_path`` first; ``root``,
    on the shared storage, is the sandbox's own directory, for its logs, scripts, home and caches. ``forwarded`` is
    what its commands take from this host's environment (:func:`forwarded_env`); ``lifetime_s``, how long the sandbox
    lives from its lease. ``node_cards`` names the cards of a sandbox that shows more than its own, a node's container:
    the cards the branch was given there, as the node numbers them, ``cards`` of them; empty for a platform's sandbox,
    which shows only its own."""

    sandbox: Sandbox
    root: Path
    python_path: tuple[Path, ...]
    cards: int
    forwarded: Mapping[str, str] = field(default_factory=dict)
    lifetime_s: float = math.inf
    node_cards: tuple[int, ...] = ()
    grace_seconds: float = GRACE_SECONDS
    poll_seconds: float = 1.0
    probe_seconds: float = PROBE_SECONDS
    clock: Callable[[], float] = time.monotonic
    _numbers: Iterator[int] = field(init=False, repr=False)
    _alive: bool = field(default=False, init=False, repr=False)
    _alive_at: float = field(default=-math.inf, init=False, repr=False)
    _refresh: asyncio.Task[None] | None = field(default=None, init=False, repr=False)

    @property
    def cache_root(self) -> Path:
        """Where the sandbox's JIT and kernel caches go: below :attr:`root`, the only disk a platform's sandbox and
        this host share; in a node's container on the node's own disk, below :attr:`tmp`, as :attr:`home` is."""
        return self._own / CACHE_DIR

    @property
    def home(self) -> Path:
        """The home of the sandbox's commands: below :attr:`root` in a platform's sandbox. In a node's container it
        is on the node's own disk, below :attr:`tmp`: what a command keeps under its home and its cache directory
        (AITER's builds, FlyDSL's and Triton's kernels, a compiled model) is thousands of files and no part of a
        session's record, so neither is in the session directory, which is archived and may be served. They go with
        the container, and with the temporary directory when a command empties it, so a later leg in another
        container compiles again. The agent CLI's own directory stays below :attr:`root`
        (:func:`claude_config_dir`), where this host reads its transcripts."""
        return self._own / HOME_DIR

    @property
    def _own(self) -> Path:
        return Path(self.tmp) if self.node_cards else self.root

    @property
    def tmp(self) -> str:
        """The sandbox's temporary directory, on its local disk: :data:`SANDBOX_TMP`, and one of this sandbox's own
        beside it in a node's container, which other branches' sandboxes share."""
        if not self.node_cards:
            return SANDBOX_TMP
        return f"{SANDBOX_TMP}-{hashlib.sha256(str(self.root).encode()).hexdigest()[:16]}"

    def __post_init__(self) -> None:
        # A node's container makes its home and its cache directory itself, on its own disk (the launcher).
        shared = (BIN_DIR, LOG_DIR, RUN_DIR) if self.node_cards else (BIN_DIR, LOG_DIR, RUN_DIR, HOME_DIR, CACHE_DIR)
        for name in shared:
            make_shared_dirs(self.root / name)
        make_shared_dirs(claude_config_dir(self.root))
        start = max((int(log.name.split("-", 1)[0]) for log in (self.root / LOG_DIR).glob("*-*.log")), default=0)
        self._numbers = itertools.count(start + 1)
        # What a node's container runs is found and ended by a module of this package, not by a script.
        scripts = {LAUNCHER: LAUNCH_SCRIPT} if self.node_cards else {LAUNCHER: LAUNCH_SCRIPT, PROCS: PROCS_SCRIPT}
        for name, script in scripts.items():
            write_shared_text(self.root / BIN_DIR / name, script, mode=_SCRIPT_MODE)

    def env(self, env: Mapping[str, str]) -> dict[str, str]:
        """The environment a command runs with on top of the sandbox's own, ``env`` added; a ``PATH`` in ``env`` is
        this host's with directories added, and only those go before the sandbox's own ``PATH``. In a node's
        container all of it does, and this host's own when ``env`` has none: the container is what this host's is, at
        the same paths, so a program a command names there, ``python3`` among them, is the one a command here
        finds, before any of the same name on the container's own ``PATH``."""

        merged = {
            **self.forwarded,
            "HOME": str(self.home),
            CONFIG_ENV: str(claude_config_dir(self.root)),
            "XDG_CACHE_HOME": str(self.cache_root),
            "TMPDIR": self.tmp,
            # On the sandbox's own disk, not :attr:`cache_root`: the shared storage refuses the directory renames a
            # framework's JIT cache makes (SGLang's, :mod:`hyperloom.frameworks.traits.sglang`).
            **sandbox_env(PurePosixPath(self.tmp)),
            "PYTHONDONTWRITEBYTECODE": "1",
            # Commands run as root, which the Claude CLI's --dangerously-skip-permissions refuses outside a sandbox.
            "IS_SANDBOX": "1",
            # The shared storage's files belong to another account than the sandbox's, which git refuses to work in.
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": "*",
            # The home has no git config, and an agent commits its own changes in its checkout.
            **AGENT_IDENTITY,
        }
        merged.update({name: value for name, value in env.items() if name != "PATH"})
        merged = {name: value for name, value in merged.items() if name not in GPU_MASK_ENV_NAMES}
        path = env.get("PATH", "")
        if self.node_cards:
            # A node's container shows every card of the node: the branch's own are named, numbered from 0 inside.
            pin_cards(merged, self.node_cards)
            merged["HL_PYTHON"] = sys.executable
            before = [entry for entry in (path or os.environ.get("PATH", "")).split(os.pathsep) if entry]
        else:
            # Every card of the sandbox, numbered from 0 as HIP numbers them: the docker shim indexes a mask into it.
            merged["HIP_VISIBLE_DEVICES"] = ",".join(map(str, range(self.cards)))
            before = _added_path(path)
        merged["HL_PATH_PREFIX"] = os.pathsep.join(before)
        merged["HL_PYTHONPATH"] = os.pathsep.join(map(str, self.python_path))
        merged["HL_ROOT"] = str(self.root)
        if (umask := child_umask(self.root)) != -1:
            merged["HL_UMASK"] = f"{umask:03o}"
        return merged

    async def run(self, command: str, cwd: Path, env: Mapping[str, str], timeout: float) -> CommandResult:
        """Run ``command`` to its end or ``timeout``, at which every process of it is killed."""

        process = await self._spawn("run", command, cwd, env)
        until = self.clock() + timeout
        try:
            while process.returncode is None and self.clock() < until:
                await asyncio.sleep(self.poll_seconds)
                await process.check()
        except asyncio.CancelledError:
            await ended_in_cancel(process.kill())
            raise
        if process.returncode is None:
            await process.kill()
            return CommandResult(TIMED_OUT, f"{read_tail(process.log)}\n`{command}` timed out after {timeout:g} s")
        return CommandResult(process.returncode, read_tail(process.log))

    async def start(self, command: str, cwd: Path, env: Mapping[str, str]) -> RemoteProcess:
        """Start ``command`` in ``cwd``; return once its launcher runs.

        Raises:
            OSError: When the launcher did not start.
            SandboxGone: When the sandbox has ended.
        """

        return await self._spawn("start", command, cwd, env)

    async def _spawn(self, kind: str, command: str, cwd: Path, env: Mapping[str, str]) -> RemoteProcess:
        number = next(self._numbers)
        process = RemoteProcess(self, number, self.root / LOG_DIR / f"{number:04d}-{kind}.log")
        for path in (process.log, process.pid_file, process.exit_file):
            create_shared_file(path)
        launch = (self.root / BIN_DIR / LAUNCHER, self.root / RUN_DIR, number, process.log, cwd)
        pid = shlex.quote(str(process.pid_file))
        script = (
            f"setsid nohup {' '.join(shlex.quote(str(arg)) for arg in launch)} >/dev/null 2>&1 </dev/null & "
            f"for _ in $(seq {_START_TENTHS}); do [ -s {pid} ] && exit 0; sleep 0.1; done; exit 1"
        )
        launching = asyncio.ensure_future(self.control(script, {**self.env(env), "HL_COMMAND": command}))
        try:
            done = await asyncio.shield(launching)
        except asyncio.CancelledError:
            # A cancel does not reach the call's thread: left alone, it would start the command after the stop looked.
            await asyncio.gather(launching, return_exceptions=True)
            await ended_in_cancel(process.kill())
            raise
        if done.exit_code != 0:
            await process.kill()  # a launcher slower than the call waited for it starts the command yet
            raise OSError(f"`{command}` did not start in sandbox {self.sandbox.sandbox_id}: {done.stderr.strip()}")
        self._alive, self._alive_at = True, self.clock()
        return process

    def alive(self) -> bool:
        """Whether any process of the sandbox is left, as last looked; a look older than :attr:`probe_seconds` is
        taken again in the background."""

        if self._refresh is None and self.clock() - self._alive_at >= self.probe_seconds:
            try:
                self._refresh = asyncio.get_running_loop().create_task(self._look())
            except RuntimeError:
                return self._alive
        return self._alive

    def watched(self) -> str:
        """Nothing: the sandbox is a container of its own and confines its processes itself."""
        return ""

    async def stop(self) -> None:
        """Kill every process of the sandbox; one that ended has none left. A node's container ends nothing by itself,
        so there the kill is confirmed (:func:`end_marked`), and what the agent CLI kept of its processes is then
        removed from the session directory.

        Raises:
            NodeUnreached: In a node's container, when what the sandbox ran is not known to have ended.
        """

        if self.node_cards:
            await end_marked(self.sandbox, self.root, grace=self.grace_seconds)
        else:
            try:
                await self.kill_marked(f"{MARKER}={self.root}")
            except SandboxGone:
                logger.info("the sandbox of %s had ended", self.root)
        self._alive, self._alive_at = False, self.clock()

    async def kill_marked(self, mark: str) -> None:
        """SIGTERM every process whose environment holds ``mark``, SIGKILL what is left after the grace; in a node's
        container what a marked launcher holds too, and the kill confirmed.

        Raises:
            NodeUnreached: In a node's container, when what carried the mark is not known to have ended.
        """

        if self.node_cards:
            await _end_on_node(self.sandbox, mark, self.grace_seconds)
            return
        grace = math.ceil(self.grace_seconds)
        command = f"{shlex.quote(str(self.root / BIN_DIR / PROCS))} kill {shlex.quote(mark)} {grace}"
        await self.control(command, timeout=grace + CONTROL_SECONDS)

    async def control(
        self, command: str, envs: Mapping[str, str] | None = None, timeout: float = CONTROL_SECONDS
    ) -> CommandResult:
        """Run a control ``command`` in the sandbox on a worker thread.

        Raises:
            SandboxGone: When the sandbox has ended.
            SandboxUnavailable: When the call timed out or the service is unavailable.
        """

        settings = RunSettings(envs=envs, timeout_sec=timeout)
        return await asyncio.to_thread(self.sandbox.run, command, settings=settings)

    async def _look(self) -> None:
        try:
            self._alive = await self._listed()
        except SandboxGone:
            self._alive = False
        except SandboxUnavailable:
            logger.warning("the processes of %s could not be listed", self.root, exc_info=True)
        finally:
            self._alive_at, self._refresh = self.clock(), None

    async def _listed(self) -> bool:
        mark = f"{MARKER}={self.root}"
        if self.node_cards:
            return bool((await asyncio.to_thread(list_on, self.sandbox, mark)).found)
        listed = await self.control(f"{shlex.quote(str(self.root / BIN_DIR / PROCS))} list {mark}")
        return bool(listed.stdout.strip())


async def end_marked(sandbox: Sandbox, root: Path, *, grace: float = GRACE_SECONDS) -> None:
    """End every process of the sandbox rooted at ``root`` in ``sandbox``, a node's container, and return once none is
    left: what carries its mark and what its launchers hold, marked or not (:func:`~.node_processes.kill_on`). A call
    that does not reach the node, or leaves something alive, is made again, :data:`NODE_KILL_TRIES` in all. Safe to
    call again, and for a root no sandbox was ever started in, which has nothing to end. Once nothing is left, what the
    agent CLI kept of its processes below ``root`` is removed (:func:`forget_cli_processes`); never before.

    Raises:
        NodeUnreached: When no call confirmed that nothing of the sandbox runs any more.
    """

    if not root.exists():
        return
    await _end_on_node(sandbox, f"{MARKER}={root}", grace)
    await asyncio.to_thread(forget_cli_processes, claude_config_dir(root))


async def _end_on_node(sandbox: Sandbox, mark: str, grace: float) -> None:
    why = "it was not asked"
    for _ in range(NODE_KILL_TRIES):
        try:
            left = (await asyncio.to_thread(kill_on, sandbox, mark, grace)).left
        except (SandboxUnavailable, SandboxGone) as error:
            why = str(error)
            continue
        if not left:
            return
        why = f"processes {' '.join(map(str, left))} still run"
    raise NodeUnreached(f"what ran under {mark} is not known to have ended on {sandbox.sandbox_id}: {why}")


def end_under(sandbox: Sandbox, directory: Path, grace: float = 10.0) -> int:
    """End, in ``sandbox``, a node's container, every process of a sandbox rooted below ``directory``, a session's
    directory, and return how many there were: what an earlier leg of the session left there, which no process of this
    leg started and none of its stops reaches. Blocks.

    Raises:
        SandboxUnavailable, SandboxGone: When the node was not reached, could not look for them, or still runs one.
    """

    failed = f"what an earlier leg left on {sandbox.sandbox_id} could not be ended"
    try:
        ended = kill_on(sandbox, f"{MARKER}={directory}/", grace)
    except SandboxUnavailable as error:
        raise SandboxUnavailable(f"{failed}: {error}") from error
    if ended.left:
        raise SandboxUnavailable(f"{failed}: processes {' '.join(map(str, ended.left))} still run")
    return len(ended.found)


def _code_in(path: Path) -> int | None:
    text = path.read_text(encoding=ENCODING).strip()
    return int(text) if text else None


def _added_path(path: str) -> list[str]:
    host = set(os.environ.get("PATH", "").split(os.pathsep))
    return [entry for entry in path.split(os.pathsep) if entry and entry not in host]


__all__ = [
    "CLI_PROCESS_DIR",
    "LOST",
    "PROCESS_MARKER",
    "RemoteAgentSandbox",
    "RemoteProcess",
    "claude_config_dir",
    "end_marked",
    "end_under",
    "forget_cli_processes",
    "forwarded_env",
]
