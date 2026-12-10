# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a training test's script runs: on this machine (:class:`LocalTransport`), or on a node rgpu holds for the
session (:class:`RgpuTransport`), so the session's agents run where the LLM API is and only the tests use the GPUs.

Either runs one script at a time on the whole node: a test of the session's recipe holds every card, and a second
process beside it would change what it measures. A run is blocking; the executor calls it in a worker thread.

rgpu is driven as a command line, never imported: it is a separate tool with its own release. Its sessions belong to
the owner named by ``CLAUDE_CODE_SESSION_ID`` when it allocates one, so every rgpu call of a Hyperloom session runs
under ``hyperloom-<session id>``: rgpu then keeps the operator's own Claude sessions off its node and it off theirs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import signal
import subprocess
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

#: What a run's exit code is when it ran past its timeout (rgpu's, and this module's for a local run).
TIMEOUT_EXIT = 124
#: rgpu's exit code for a run that failed on rgpu's or the session's side, not the command's.
RGPU_FAILED_EXIT = 125
_RUN_ID = re.compile(r"^r\d{4}-\d{6}-[0-9a-f]{4}$")
_SESSION_LINE = re.compile(r"^(?P<id>[A-Za-z0-9_.-]+): (?P<state>\w+) on ")
#: The remote copy of the staged tree every test of a session syncs to: one, so every test runs in the session's one
#: long-lived container, which keeps the kernels and tuning the first runs compiled (a new copy starts a new one).
RGPU_TREE = "hyperloom"
#: How long a run may print nothing before rgpu ends it as hung: past a cold container's longest silent build.
RGPU_HANG = "20m"


@dataclass(frozen=True)
class ScriptRun:
    """One run of the bench script: ``mode`` (``perf``, ``loss``, ``profile`` or ``kernel_check``), the arguments it is
    given, its environment additions, how long it may run, the tag it is known by (the request id and mode), the cards
    it may use (``"3"``; ``""`` for all of them), the remote copy of the tree it runs from (``""`` for the
    session's one, :data:`RGPU_TREE`) and the nodes it runs on (the bench script's last node writes the result)."""

    mode: str
    args: tuple[str, ...]
    envs: Mapping[str, str] = field(default_factory=dict)
    timeout_sec: int = 3600
    tag: str = ""
    gpus: str = ""
    tree: str = ""
    nodes: int = 1


@dataclass(frozen=True)
class RunOutcome:
    """How a run ended: the script's exit code, the local directory its outputs were copied to (``None`` when there is
    none), the node it ran on and the transport's run id. ``lost`` says why the transport could not run it or lost it
    (``""`` when the exit code is the script's own). ``node_dirs`` are every node's outputs of a multi-node run, in node
    order (empty for a run on one node: ``out_dir`` holds them)."""

    exit_code: int
    out_dir: Path | None
    node: str | None = None
    run_id: str = ""
    lost: str = ""
    node_dirs: tuple[Path, ...] = ()


class Transport(Protocol):
    """Runs the bench script of a staged tree; ``start`` makes it ready (an rgpu node held), ``close`` gives it back."""

    name: str
    node: str | None

    @property
    def hosts(self) -> tuple[str, ...]:
        """The hosts the transport runs on, in node order."""

    @property
    def queue_seconds(self) -> float | None:
        """How long :meth:`start` waited for the hosts; None before they were ready."""

    def start(self) -> bool:
        """Make the transport ready; returns whether its runs start cold (a container no run has warmed). Blocks."""

    def run(self, tree: Path, script: str, run: ScriptRun) -> RunOutcome:
        """Run ``script`` (relative to ``tree``) as ``run`` says and wait for it. Blocks."""

    def kill(self, tag: str) -> None:
        """End the run tagged ``tag``: the one running, or the one starting with that tag once it starts (a test
        withdrawn while its run is being submitted); returns at once."""

    def close(self) -> None:
        """Give back what :meth:`start` took. Blocks."""


#: The directory of the staged tree each run's launcher is written to.
LAUNCH_DIR = ".hyperloom-launch"


def _command(tree: Path, script: str, run: ScriptRun) -> list[str]:
    """Write the run's launcher into ``tree`` and return the command that runs it: a script that exports
    ``HL_MODE`` and the run's environment and runs ``script`` with its arguments, each quoted for the shell. rgpu runs a
    command line through a remote shell that splits a value holding a space (``XLA_FLAGS="--a --b"``); the launcher's
    own quoting keeps it."""

    launcher = tree / LAUNCH_DIR / f"{run.tag or run.mode}.sh"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    exports = (
        f"export {name}={shlex.quote(value)}" for name, value in [("HL_MODE", run.mode), *sorted(run.envs.items())]
    )
    launch = shlex.join(["exec", "bash", script, *run.args])
    launcher.write_text("\n".join(["#!/bin/bash", *exports, launch]) + "\n")
    return ["bash", f"{LAUNCH_DIR}/{launcher.name}"]


class LocalTransport:
    """Runs the script on this machine's cards, its outputs under ``out_root/<tag>``."""

    name = "local"

    def __init__(self, out_root: Path) -> None:
        self._out_root = out_root
        self._running: dict[str, subprocess.Popen[bytes]] = {}
        self._killed: set[str] = set()
        self._lock = threading.Lock()
        self.node = os.uname().nodename

    @property
    def hosts(self) -> tuple[str, ...]:
        return (self.node,)

    @property
    def queue_seconds(self) -> float | None:
        return 0.0

    def start(self) -> bool:
        return False

    def run(self, tree: Path, script: str, run: ScriptRun) -> RunOutcome:
        out_dir = self._out_root / run.tag
        out_dir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "RGPU_OUT": str(out_dir), **({"HIP_VISIBLE_DEVICES": run.gpus} if run.gpus else {})}
        with open(out_dir / "output.log", "wb") as log:
            process = subprocess.Popen(
                _command(tree, script, run),
                cwd=tree,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            with self._lock:
                self._running[run.tag] = process
                killed = run.tag in self._killed
            if killed:
                os.killpg(process.pid, signal.SIGKILL)
            try:
                code = process.wait(timeout=run.timeout_sec)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = TIMEOUT_EXIT
            finally:
                with self._lock:
                    self._running.pop(run.tag, None)
        return RunOutcome(code, out_dir, self.node, run.tag)

    def kill(self, tag: str) -> None:
        with self._lock:
            self._killed.add(tag)
            process = self._running.get(tag)
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)

    def close(self) -> None:
        for tag in list(self._running):
            self.kill(tag)


@dataclass(frozen=True)
class RgpuSessionPlan:
    """The nodes a session holds through rgpu: the cluster, how long the allocation runs (``None``: the cluster's
    limit), after how long idle rgpu gives it back, the file the session id is kept in, so a resumed session finds
    its nodes again, the Slurm account it is charged to (``""``: rgpu's default for the cluster), how many nodes it
    holds, and the hosts it must not be given (a cluster's quarantined nodes)."""

    cluster: str
    hours: float | None
    idle: str
    record: Path
    account: str = ""
    nodes: int = 1
    exclude: tuple[str, ...] = ()


#: How often the release at close is tried, and the seconds between tries.
RELEASE_TRIES = 3
RELEASE_PAUSE = 30
_RELEASE_SCRIPT = """
rgpu=$1 session=$2 tries=$3 pause=$4 try=1
while :; do
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) rgpu release $session (try $try of $tries)"
  "$rgpu" release "$session"
  code=$?
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) exit $code"
  [ "$code" -eq 0 ] && exit 0
  [ "$try" -ge "$tries" ] && { echo "the node was not released: its idle limit will return it"; exit "$code"; }
  try=$((try + 1))
  sleep "$pause"
done
"""


class RgpuTransport:
    """Runs the script on a node rgpu holds on the plan's cluster, as ``owner``."""

    name = "rgpu"

    def __init__(self, plan: RgpuSessionPlan, owner: str, *, rgpu: str = "rgpu") -> None:
        self._plan = plan
        self._rgpu = rgpu
        self._env = {**os.environ, "CLAUDE_CODE_SESSION_ID": owner}
        self._home = Path(os.environ.get("RGPU_HOME", "~/.rgpu")).expanduser()
        self._runs: dict[str, str] = {}
        self._killed: set[str] = set()
        self._lock = threading.Lock()
        self.session = ""
        self.node: str | None = None

    def _call(self, *args: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self._rgpu, *args], env=self._env, capture_output=True, text=True, timeout=timeout, check=False
        )

    def _record(self) -> dict:
        try:
            return json.loads((self._home / "sessions" / f"{self.session}.json").read_text())
        except (OSError, ValueError):
            return {}

    def start(self) -> bool:
        """Adopt the session the record names while rgpu still holds it, else allocate one; wait until it is ready.
        Returns whether the node's container is cold: a new session's is."""

        recorded = self._plan.record.read_text().strip() if self._plan.record.exists() else ""
        if recorded:
            self.session = recorded
            if self._record().get("state") in ("pending", "ready"):
                logger.info("training tests run on the rgpu session %s the session holds", recorded)
                return self._wait_ready(cold=False)
        hours = () if self._plan.hours is None else ("--hours", f"{self._plan.hours:g}")
        note = ("--note", "hyperloom training session")
        account = ("--account", self._plan.account) if self._plan.account else ()
        nodes = ("--nodes", str(self._plan.nodes)) if self._plan.nodes > 1 else ()
        exclude = ("--exclude", ",".join(self._plan.exclude)) if self._plan.exclude else ()
        allocated = self._call(
            "alloc", self._plan.cluster, *nodes, *hours, *account, *exclude, "--idle", self._plan.idle, *note
        )
        match = _SESSION_LINE.match(allocated.stdout.strip().splitlines()[-1]) if allocated.stdout.strip() else None
        if allocated.returncode != 0 or match is None:
            raise RuntimeError(
                f"rgpu alloc {self._plan.cluster} failed: {(allocated.stderr or allocated.stdout).strip()}"
            )
        self.session = match["id"]
        self._plan.record.parent.mkdir(parents=True, exist_ok=True)
        self._plan.record.write_text(self.session + "\n")
        logger.info("rgpu allocated %s on %s for the training tests", self.session, self._plan.cluster)
        return self._wait_ready(cold=True)

    @property
    def hosts(self) -> tuple[str, ...]:
        """The hosts the session holds, in node order."""

        record = self._record()
        return tuple(record.get("nodes") or ([record["node"]] if record.get("node") else []))

    @property
    def queue_seconds(self) -> float | None:
        """How long the allocation waited for its nodes; None before they were ready."""

        record = self._record()
        if record.get("ready_at") is None or record.get("created") is None:
            return None
        return float(record["ready_at"]) - float(record["created"])

    def _wait_ready(self, *, cold: bool) -> bool:
        waited = self._call("wait", self.session)
        state = self._record().get("state")
        if waited.returncode != 0 or state != "ready":
            raise RuntimeError(f"the rgpu session {self.session} is {state or 'unknown'}: {waited.stderr.strip()}")
        self.node = self._record().get("node")
        return cold

    def run(self, tree: Path, script: str, run: ScriptRun) -> RunOutcome:
        submitted = self._call(
            "run",
            "-s",
            self.session,
            "--src",
            str(tree),
            "--tree",
            run.tree or RGPU_TREE,
            *(("--gpus", run.gpus) if run.gpus else ()),
            *(("--nodes", str(run.nodes)) if run.nodes > 1 else ()),
            "--timeout",
            f"{run.timeout_sec}s",
            "--hang",
            RGPU_HANG,
            "--detach",
            "--tag",
            run.tag,
            "--",
            *_command(tree, script, run),
        )
        lines = submitted.stdout.strip().splitlines()
        run_id = lines[-1].strip() if lines else ""
        if submitted.returncode != 0 or not _RUN_ID.match(run_id):
            reason = (submitted.stderr or submitted.stdout).strip().splitlines()
            return RunOutcome(RGPU_FAILED_EXIT, None, self.node, lost=f"rgpu run: {reason[-1] if reason else '?'}")
        with self._lock:
            self._runs[run.tag] = run_id
            killed = run.tag in self._killed
        if killed:
            self._call("kill", run_id, timeout=120)
        try:
            waited = self._call("wait", run_id, "--tail", "1")
        finally:
            with self._lock:
                self._runs.pop(run.tag, None)
        # rgpu keeps node 0's outputs in out/ and copies node k's of a multi-node run to nodes/<k>/out; the last node
        # logs the iterations.
        runs = self._home / "runs" / run_id
        node_dirs = (
            (runs / "out", *(runs / "nodes" / str(k) / "out" for k in range(1, run.nodes))) if run.nodes > 1 else ()
        )
        out_dir = node_dirs[-1] if node_dirs else runs / "out"
        code = waited.returncode
        lost = ""
        if code == RGPU_FAILED_EXIT or self._record().get("state") not in ("ready", None):
            lost = f"rgpu: the run {run_id} ended on rgpu's side ({waited.stderr.strip()[-300:]})"
        return RunOutcome(
            code,
            out_dir if out_dir.is_dir() else None,
            self.node,
            run_id,
            lost,
            tuple(path for path in node_dirs if path.is_dir()),
        )

    def kill(self, tag: str) -> None:
        with self._lock:
            self._killed.add(tag)
            run_id = self._runs.get(tag)
        if run_id:
            self._call("kill", run_id, timeout=120)

    def close(self) -> None:
        """Give the node back. rgpu's release waits for the node's agent to free the cards, minutes at times, longer
        than the scheduler grants a toolbox close, so it runs as a process the session does not wait for, that outlives it, tries
        :data:`RELEASE_TRIES` times and logs every try with its time beside the record; the allocation's idle limit
        returns the node if all fail."""

        if not self.session:
            return
        log = self._plan.record.with_name("rgpu-release.log")
        release = [
            "sh",
            "-c",
            _RELEASE_SCRIPT,
            "release",
            self._rgpu,
            self.session,
            str(RELEASE_TRIES),
            str(RELEASE_PAUSE),
        ]
        with log.open("a") as handle:
            # Started from a shell that exits at once, so nothing waits for it, and in the session's own process group:
            # the scheduler is the child subreaper of what it starts, so the release is reparented to it, and at stop it
            # kills every child of its own outside that group, which ended the release before its first try came back.
            subprocess.run(
                ["sh", "-c", '"$@" &', "detach", *release],
                env=self._env,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
        self._plan.record.unlink(missing_ok=True)
        logger.info("rgpu is releasing %s (its log: %s)", self.session, log)


__all__ = [
    "LAUNCH_DIR",
    "RGPU_FAILED_EXIT",
    "RGPU_TREE",
    "TIMEOUT_EXIT",
    "LocalTransport",
    "RgpuSessionPlan",
    "RgpuTransport",
    "RunOutcome",
    "ScriptRun",
    "Transport",
]
