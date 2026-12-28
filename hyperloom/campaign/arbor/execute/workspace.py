# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Git-based workspace isolation inside a Docker container.

Every candidate is a commit. REVERT undoes it. Patches are extractable for replay.

KernelForge pattern: the campaign's mutable config (server_env, server_flags) lives
at arbor/config.json *inside* workspace_root so it is tracked by the same git repo
as source patches. git add -A captures config and code changes in one commit;
git revert rolls both back atomically.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

_logger = logging.getLogger(__name__)

ARBOR_CONFIG_RELPATH = "arbor/config.json"

# `"docker_container": "@host"` puts the workspace in a directory on this host:
# git, the validators and the integrity digests run here, not through
# `docker exec`. For a campaign with no server to run, a `document` workload.
# Docker container names cannot contain "@".
HOST = "@host"
# The words of the commands this module runs more than twice.
_DOCKER, _EXEC, _BASH, _CAT, _GIT = "docker", "exec", "bash", "cat", "git"
_REV_PARSE, _COMMIT, _DIFF, _LOG = "rev-parse", "commit", "diff", "log"
_HEAD, _PARENT = "HEAD", "HEAD~1"
_ALLOW_EMPTY, _QUIET, _SUBJECT = "--allow-empty", "--quiet", "--format=%s"


def exec_argv(
    container: str, argv: list[str], workdir: str | None = None, stdin: bool = False
) -> tuple[list[str], str | None]:
    """The command that runs ``argv`` where the workspace lives, and its cwd. ``stdin``: the command reads what it is
    given, which ``docker exec`` passes on only with ``-i``."""
    if container == HOST:
        return list(argv), workdir
    return [_DOCKER, _EXEC, *(["-i"] if stdin else []), *(["-w", workdir] if workdir else []), container, *argv], None


#: How long a harness command (git, a file read, a short script in the container) may take when its caller sets no
#: bound of its own. A git or a ``docker exec`` that never returns (a stale NFS handle, a daemon that hangs) otherwise
#: holds the driver for ever: no row, no exit, and under a host a heartbeat that keeps beating.
CALL_SECONDS = 600


class CallTimeout(RuntimeError):
    """A harness command did not finish in its time (``CALL_SECONDS``): given up, as a command that failed."""


def run_in(container: str, argv: list[str], workdir: str | None = None, **kwargs) -> subprocess.CompletedProcess:
    """``subprocess.run`` of ``argv`` in the container, or here for HOST. With ``input``, the container's command reads
    it: without ``-i``, ``docker exec`` gives it an empty stdin (``git apply -`` then applies nothing).

    Bounded: by the caller's ``timeout`` (whose ``subprocess.TimeoutExpired`` is the caller's to handle), else by
    ``CALL_SECONDS``, past which it raises ``CallTimeout``."""
    cmd, cwd = exec_argv(container, argv, workdir, stdin="input" in kwargs)
    if "timeout" in kwargs:
        return subprocess.run(cmd, cwd=cwd, **kwargs)
    try:
        return subprocess.run(cmd, cwd=cwd, timeout=CALL_SECONDS, **kwargs)
    except subprocess.TimeoutExpired:
        # Here the bound ended the process itself. In a container it ended only the `docker exec` client.
        where = "here" if container == HOST else f"in {container}; {stopped_inside(container, argv, workdir)}"
        raise CallTimeout(
            f"`{' '.join(str(a) for a in argv)[:160]}` did not finish in {CALL_SECONDS} s ({where})"
        ) from None


#: How long ``stopped_inside`` waits for what it stopped to be gone, and how long its own two commands may take.
STOP_WAIT_S, STOP_CALL_S = 15, 30
#: Run in the container: the processes whose whole command line is $1 (or $3, when given) and whose working
#: directory is $2, and everything they started, are sent SIGTERM, and their PIDs printed. What they started is
#: read before the first signal: a shell that is stopped leaves its children running, with whatever they hold.

#: The table is read with the shell's own words, never a command for each process: in a container that shares the
#: node's process table, thousands of forks took longer than this command may (``STOP_CALL_S``), and nothing was
#: stopped. One ``ls`` names every process's working directory; a command line is read only of the few in ``dir``;
#: the parents are read from each ``stat`` by ``read``, and only once something was found.

#: It ends 0 once the table was read, whatever the last signal did: a process that ended a moment before its own
#: signal (`sleep N | cat`: the signal that ends `sleep` closes `cat`'s input) fails that `kill`, and the script's
#: status was the last `kill`'s, so about one run in ten said that the container could not be read.

#: A signal that fails is told apart by what became of its process: one that is gone, or ended and not reaped, is
#: printed as nothing; one that still runs (a process the stop may not signal) is printed as ``left:<pid>``, so
#: that the caller does not say that nothing of the command was found while it runs on. Its state is read from its
#: ``stat`` with the shell's own words, as the table is.
_STOP_LEFT = r"""want="$1"; dir="$2"; alt="$3"
here=$(ls -l /proc/[0-9]*/cwd 2>/dev/null | while read -r line; do
  case "$line" in *" -> $dir") pid=${line% -> *}; pid=${pid##*/proc/}; echo "${pid%/cwd}";; esac
done)
found=""
for pid in $here; do
  line="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | sed 's/ $//')"
  [ "$line" = "$want" ] || { [ -n "$alt" ] && [ "$line" = "$alt" ]; } || continue
  found="$found $pid"
done
[ -n "$found" ] || exit 0
table=""
for p in /proc/[0-9]*; do
  s=""
  { read -r s < "$p/stat"; } 2>/dev/null || continue
  s=${s##*) }; set -- $s
  table="$table ${p#/proc/}:$2"
done
all="$found"; todo="$found"
while [ -n "$todo" ]; do
  next=""
  for e in $table; do
    for t in $todo; do [ "${e#*:}" = "$t" ] && next="$next ${e%%:*}"; done
  done
  all="$all$next"; todo="$next"
done
for p in $all; do
  if kill -TERM "$p" 2>/dev/null; then echo "$p"; continue; fi
  s=""
  { read -r s < "/proc/$p/stat"; } 2>/dev/null || continue
  s=${s##*) }
  case "$s" in Z*) ;; *) echo "left:$p";; esac
done
exit 0"""
#: Run in the container: 0 once none of the PIDs given still runs. One that ended and was not reaped (a zombie: its
#: parent has not asked for it, as under a container's first process that reaps nothing) still answers `kill -0`.
#: It holds nothing, so it is gone: taken for running, the wait went to its bound over a process that was dead,
#: and the error said it still ran. Its state is the letter after the command's name in /proc/<pid>/stat, as the
#: turn's wait scripts read it (arbor/policy/waits.py); where that cannot be read, a PID that answers still runs.
_GONE = (
    'for p in "$@"; do kill -0 "$p" 2>/dev/null || continue; '
    'state=$(sed "s/.*) //" "/proc/$p/stat" 2>/dev/null | cut -c1); '
    '[ "$state" = Z ] || exit 1; done; exit 0'
)


def stopped_inside(container: str, argv: list[str], workdir: str | None = None) -> str:
    """Stop, in the container, what a command that ran out of time left there; what was done, for the error.

    The bound ends the ``docker exec`` client, not the process it started: that one goes on in the container. A
    ``git add -A`` that was given up on kept the index's lock, and the next command, putting the kept tree back,
    failed on it ("Another git process seems to be running"), so the iteration was booked with its change still in
    the tree. The processes are found by their whole command line and working directory, sent SIGTERM with
    everything they started (never more: a harness command holds no card, and one that ignores SIGTERM is left to
    the error's reader), and waited for, so that what they held is released before the caller goes on.

    - A shell given one command (``bash -c '<command>'``) may have become that command: its command line is then
      the command's own, and is looked for too.
    - With no working directory there is nothing to tell the command from another of the same words, in this
      container or, where the container shares the node's process table, on the node: nothing is stopped.
    - A container that cannot be read is said as that, not as nothing found.

    Never raises."""
    words = [str(a) for a in argv]
    if not workdir:
        return (
            "it was started with no working directory to tell it by, so nothing in the container was stopped: "
            "what it left may still run"
        )
    try:
        became = words[2] if len(words) == 3 and words[0] in (_BASH, "sh") and words[1] == "-c" else ""
        r = subprocess.run(
            [_DOCKER, _EXEC, container, "sh", "-c", _STOP_LEFT, "sh", " ".join(words), workdir, became],
            capture_output=True,
            text=True,
            timeout=STOP_CALL_S,
        )
        if r.returncode != 0:
            return (
                f"the container could not be read (docker exec exited {r.returncode}: "
                f"{(r.stderr or '').strip()[:120]}), so what it left there was not stopped"
            )
        said = r.stdout.split()
        pids = [p for p in said if p.isdigit()]
        # A process the script found, could not signal, and saw still running: not "none was found".
        left = [p[5:] for p in said if p.startswith("left:") and p[5:].isdigit()]
        if left:
            return (
                f"what it had started in the container could not be sent SIGTERM and still runs "
                f"({', '.join(left)}"
                + (f"; SIGTERM went to {', '.join(pids)}" if pids else "")
                + "): what it holds (a git lock, say) is not released"
            )
        if not pids:
            return "no process of it was found in the container to stop"
        end = time.monotonic() + STOP_WAIT_S
        while time.monotonic() < end:
            gone = subprocess.run(
                [_DOCKER, _EXEC, container, "sh", "-c", _GONE, "sh", *pids], capture_output=True, timeout=STOP_CALL_S
            )
            if gone.returncode == 0:
                return (
                    f"what it had started in the container was stopped (SIGTERM to {', '.join(pids)}: its "
                    f"process and that one's children)"
                )
            time.sleep(1)
        return (
            f"what it had started in the container was sent SIGTERM ({', '.join(pids)}) and still runs: what "
            f"it holds (a git lock, say) is not released"
        )
    except Exception as exc:  # the timeout is the error; this only says what became of the process
        _logger.debug("what the command left in the container could not be stopped", exc_info=True)
        return f"what it left in the container could not be stopped ({type(exc).__name__}: {str(exc)[:120]})"


MOUNT_PROBE = ".arbor-mount-probe"


def session_mount_problem(container: str, session_dir: str | Path, session_mount: str, tries: int = 3) -> str | None:
    """Why the container does not see the session at ``<session_mount>/<session name>``, or None.

    The bench writes ``<session_mount>/<session name>/iter_N/bench_output.json`` in the container,
    and the harness reads ``<session>/iter_N`` here, so ``session_mount`` must be the container's
    path of the session's parent directory. A mount of the session itself puts every file one
    level deeper, where the harness never reads it. A token written here and read back there
    proves the two paths are one directory; a directory that only exists there does not.
    None too when it cannot be checked (no container, the host itself, docker not answering):
    a broken container fails on its own soon enough.
    """
    if not container or container == HOST or not session_mount:
        return None
    session_dir = Path(session_dir)
    probe = session_dir / MOUNT_PROBE
    there = f"{session_mount.rstrip('/')}/{session_dir.name}/{MOUNT_PROBE}"
    token = f"{os.getpid()}-{time.time_ns()}"
    try:
        probe.write_text(token)
    except OSError:
        return None
    try:
        seen = None
        for attempt in range(tries):
            try:
                r = run_in(container, [_CAT, there], capture_output=True, text=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                return None
            if r.returncode == 0 and r.stdout.strip() == token:
                return None
            said = (r.stderr or "") + (r.stdout or "")
            if r.returncode != 0 and "No such file" not in said:
                return None  # no container, no daemon, no permission: not this check's to judge
            seen = (r.stdout or r.stderr or "").strip()[:120]
            if attempt + 1 < tries:
                time.sleep(1)  # a shared filesystem can lag behind a fresh write
        return (
            f"the container {container!r} does not see this session at {there.rsplit('/', 1)[0]} "
            f"(read {seen or 'nothing'!r} there): session_mount ({session_mount!r}) must be the container's "
            f"path of the session's parent directory, {session_dir.parent}. Otherwise the bench writes "
            f"its results one level deeper, where the harness never reads them"
        )
    finally:
        try:
            probe.unlink()
        except OSError:
            pass


def write_workspace_config(container: str, workspace: str, server_env: dict, server_flags: str) -> None:
    """Write arbor/config.json into the workspace inside the container.

    Called at campaign init and never again by the harness — Claude edits it
    for config-tier changes. The harness reads it at bench time.
    """
    payload = json.dumps({"server_env": server_env, "server_flags": server_flags}, indent=2)
    dest = f"{workspace}/{ARBOR_CONFIG_RELPATH}"
    # Write via python3 inside the container — avoids shell quoting/stdin issues.
    script = f"import os, json; os.makedirs('{workspace}/arbor', exist_ok=True); open('{dest}', 'w').write({payload!r})"
    run_in(container, ["python3", "-c", script], check=True)


def read_workspace_config(container: str, workspace: str) -> dict:
    """Read arbor/config.json from inside the container. Returns {} on missing."""
    r = run_in(container, [_CAT, f"{workspace}/{ARBOR_CONFIG_RELPATH}"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return {}
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {}


def config_at(container: str, workspace: str, rev: str) -> dict | None:
    """arbor/config.json as committed at ``rev``; None when it is not there."""
    r = run_in(
        container, [_GIT, "show", f"{rev}:{ARBOR_CONFIG_RELPATH}"], workdir=workspace, capture_output=True, text=True
    )
    if r.returncode != 0:
        return None
    try:
        doc = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None
    return doc if isinstance(doc, dict) else None


def ensure_workspace_config(container: str, workspace: str, server_env: dict, server_flags: str) -> bool:
    """Re-seed arbor/config.json when it is missing or empty. True if written.

    The seed is written once at campaign init -- but a REVERT can delete it. On
    a fresh container the repo is re-initialised WITHOUT the seed, so the next
    iteration's ``commit()`` creates the file itself (as an empty ``{}``), and
    reverting that iteration removes it outright.

    Such a revert leaves the workspace with no server_env and no server_flags
    at all. ``read_workspace_config`` returns {} on a missing file rather than
    raising, so the next iteration would start its server on defaults -- none
    of the campaign's parallelism, quantization or bench duration -- and report
    the number as a comparable measurement.

    Called at the top of every iteration: cheap, idempotent, and it closes the
    whole class rather than the one path that produced it.
    """
    existing = read_workspace_config(container, workspace)
    if existing.get("server_env") or existing.get("server_flags"):
        return False
    write_workspace_config(container, workspace, server_env, server_flags)
    return True


def git(container: str, workspace: str, *args: str) -> str:
    """Run a git command inside the container. Raises RuntimeError on failure."""
    r = run_in(container, [_GIT, *args], workdir=workspace, capture_output=True, text=True)
    if r.returncode != 0:
        cmd = " ".join(args)
        raise RuntimeError(f"git {cmd} failed (exit {r.returncode}): {(r.stderr or r.stdout).strip()}")
    return r.stdout.strip()


GIT_EXCLUDE_PATTERNS = ("__pycache__/", "*.pyc", "*.pyo", "graphify-out/")

# Python regenerates these inside the workspace on every server start, so they
# are never part of a candidate and must never make the tree look dirty.
_IGNORED_STATUS_SUFFIXES = (".pyc", ".pyo")
_IGNORED_STATUS_FRAGMENTS = ("__pycache__/",)


def ensure_git_excludes(container: str, workspace: str) -> bool:
    """Add __pycache__/*.pyc to .git/info/exclude. True if written.

    Without it, a probe whose whole deliverable is out-of-tree (an evaluator
    plus ledger records) leaves the workspace holding nothing but regenerated
    .pyc files. ``has_changes`` counts untracked files and says dirty; ``commit``
    stages only tracked files plus arbor/ and stages nothing; ``git commit``
    then exits 1 with "nothing to commit" and the harness discards the entire
    iteration -- including the ledger records, which are written downstream of
    the commit.

    There is already a correct path for a probe that changes no files (it
    records the PROBE and persists its findings); the .pyc noise was the only
    thing keeping the loop out of it. Uses .git/info/exclude rather than
    .gitignore so nothing is added to the tracked tree.
    """
    missing = []
    r = run_in(container, [_CAT, f"{workspace}/.git/info/exclude"], capture_output=True, text=True)
    existing = r.stdout if r.returncode == 0 else ""
    for pat in GIT_EXCLUDE_PATTERNS:
        if not any(line.strip() == pat for line in existing.splitlines()):
            missing.append(pat)
    if not missing:
        return False
    # `printf '%s\n' a b c` writes one pattern per line. The earlier form passed
    # a Python repr to `printf %s`, which emits a LITERAL backslash-n: the file
    # got one unmatchable line, the patterns never took effect, and because the
    # membership test below never found them it re-appended that garbage on
    # every single iteration.
    quoted = " ".join(shlex.quote(p) for p in missing)
    run_in(
        container,
        [
            _BASH,
            "-c",
            f"mkdir -p {shlex.quote(workspace)}/.git/info && "
            f"printf '%s\\n' {quoted} >> {shlex.quote(workspace)}/.git/info/exclude",
        ],
        capture_output=True,
    )
    return True


#: How a repository's uncommitted state is read: a submodule's own content (files changed or added inside it) is not
#: the repository's change, since no commit of the repository can hold it; a submodule whose commit moved is.
#: Counted, it made a tree read as changed at every look and its commit fail with nothing staged
#: (arbor/execute/trees.py says what is tracked of a submodule, and what is said of an edit inside one).
STATUS = ("status", "--porcelain", "--ignore-submodules=dirty")


def has_changes(container: str, workspace: str) -> bool:
    """True if the workspace has uncommitted changes (staged or unstaged).

    Ignores regenerated bytecode: ``commit`` would not stage it anyway, so
    counting it as a change produces a tree that is "dirty" but uncommittable.
    A submodule's own content is not a change either (``STATUS``).
    Raises RuntimeError if the docker/git command fails.
    """
    r = run_in(container, [_GIT, *STATUS], workdir=workspace, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git status failed (exit {r.returncode}): {(r.stderr or r.stdout).strip()}")
    for line in r.stdout.splitlines():
        path = line[3:].strip()
        if not path:
            continue
        if path.endswith(_IGNORED_STATUS_SUFFIXES):
            continue
        if any(frag in path for frag in _IGNORED_STATUS_FRAGMENTS):
            continue
        return True
    return False


#: How long the ``graphify update`` of all of a pack's graphs may take together at one call, and one of the short
#: commands around them.
GRAPH_UPDATE_S = 600
GRAPH_CALL_S = 30


def graphs_bound(graphs: dict | None) -> float:
    """The longest ``update_graphs(graphs)`` can take, in seconds: the updates' shared time and the short commands."""
    return GRAPH_UPDATE_S + GRAPH_CALL_S * (1 + len(graphs or {}))


def _update_graph(container: str, name: str, graph_dir: str, left: float) -> bool:
    """``graphify update`` in the repository the graph's directory is in, within ``left`` seconds: whether it was
    done. What became of it is said either way."""
    try:
        r = run_in(
            container,
            [_GIT, _REV_PARSE, "--show-toplevel"],
            workdir=graph_dir,
            capture_output=True,
            text=True,
            timeout=GRAPH_CALL_S,
        )
        repo_dir = r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else graph_dir
        r = run_in(
            container,
            ["graphify", "update", ".", "--force"],
            workdir=repo_dir,
            capture_output=True,
            text=True,
            timeout=left,
        )
    except subprocess.TimeoutExpired:
        print(f"[arbor] graphify update {name}: not done in its time ({GRAPH_UPDATE_S} s)", file=sys.stderr, flush=True)
        return False
    except OSError as exc:
        print(f"[arbor] graphify update {name}: {exc}", file=sys.stderr, flush=True)
        return False
    if r.returncode == 0:
        print(f"[arbor] graphify update {name}: OK", file=sys.stderr, flush=True)
        return True
    print(
        f"[arbor] graphify update {name}: exit {r.returncode} {(r.stderr or r.stdout or '')[:200]}",
        file=sys.stderr,
        flush=True,
    )
    return False


def update_graphs(container: str, graphs: dict) -> list[str]:
    """Run ``graphify update . --force`` in each repository that has a pre-built code graph (a pack's ``graphs:``:
    ``{name: the path of its graph.json in the container}``); the names updated.

    The loop calls it before the agent's turn and after the iteration's commit, so the agent's queries see the tree
    as it is. The repository is the one the graph's directory is in (``git rev-parse --show-toplevel``), else that
    directory. Nothing when ``graphify`` is not installed there. Every command is bounded, the updates share one
    time (``GRAPH_UPDATE_S``; ``graphs_bound`` is the whole call's), and an update that fails or finds the time
    spent is logged and passed over: the graphs are a tool of the agent's, and a stale one costs it a query, not
    the iteration. What an update writes (``graphify-out/``) is in ``GIT_EXCLUDE_PATTERNS``: it is
    never part of a change."""
    graphs = {name: path for name, path in (graphs or {}).items() if path}
    if not graphs:
        return []
    try:
        found = run_in(container, ["which", "graphify"], capture_output=True, text=True, timeout=GRAPH_CALL_S)
    except (subprocess.TimeoutExpired, OSError):
        found = None
    if found is None or found.returncode != 0:
        print(
            "[arbor] graphify is not installed where the workspace is: the pack's code graphs are not updated",
            file=sys.stderr,
            flush=True,
        )
        return []
    done = []
    deadline = time.time() + GRAPH_UPDATE_S
    for name, graph_path in graphs.items():
        graph_dir = str(Path(graph_path).parent)
        left = deadline - time.time()
        if left < 1:
            print(
                f"[arbor] graphify update {name}: not started, the updates' time ({GRAPH_UPDATE_S} s) is spent",
                file=sys.stderr,
                flush=True,
            )
            continue
        if _update_graph(container, name, graph_dir, left):
            done.append(name)
    return done


def commit(container: str, workspace: str, message: str) -> str:
    """Stage all changes and commit. Returns the new SHA.

    Uses `git add -A`: tracked modifications AND new files. The earlier form was
    `git add -u`, which stages tracked files ONLY, so a NEW file an agent created
    outside arbor/ was silently dropped from the commit, from iter_N/patch.diff,
    and from landed.patch -- while still sitting on the container filesystem, so
    the bench measured it and the campaign booked the number.

    The failure: an iteration adds a tile table under `configs/` alongside a
    tuned-tile selector, books a win, and only the selector enters the commit.
    Iterations later the table is gone, the selector finds no tuned tiles and
    every tile falls back to the defaults -- so the booked best points at a tree
    that no archived patch can rebuild.

    Safe here because the workspace has no submodules (checked) and
    ensure_git_excludes keeps regenerated bytecode out of the index.
    """
    git(container, workspace, "add", "-A")
    # arbor/ may not exist yet on first commit — create it so the add never fails
    run_in(container, ["mkdir", "-p", f"{workspace}/arbor"], capture_output=True)
    run_in(
        container,
        [_BASH, "-c", f"[ -f {workspace}/arbor/config.json ] || echo '{{}}' > {workspace}/arbor/config.json"],
        capture_output=True,
    )
    try:
        git(container, workspace, "add", "arbor/")
    except RuntimeError:
        pass  # arbor/ may be empty — not fatal
    try:
        git(container, workspace, _COMMIT, "-m", message)
    except RuntimeError as e:
        # "nothing to commit" must never destroy an iteration. The caller has
        # already decided this iteration exists; an empty commit keeps the
        # iter-N marker in history so revert/patch bookkeeping stays uniform,
        # and the real deliverable may be entirely out-of-tree (an evaluator,
        # ledger records) for a probe.
        if "nothing to commit" not in str(e) and "no changes added" not in str(e):
            raise
        git(container, workspace, _COMMIT, _ALLOW_EMPTY, "-m", message)
    return git(container, workspace, _REV_PARSE, _HEAD)


def revert(container: str, workspace: str) -> None:
    """Revert the last commit. An empty one (a probe's, or a change made only in another editable tree,
    arbor/execute/trees.py) has nothing to undo, which ``git revert`` refuses: its revert is an empty commit too,
    so the history still says the iteration was reverted."""
    r = run_in(container, [_GIT, _DIFF, _QUIET, _PARENT, _HEAD], workdir=workspace, capture_output=True)
    if r.returncode == 0:
        subject = git(container, workspace, _LOG, "-1", _SUBJECT)
        git(container, workspace, _COMMIT, _ALLOW_EMPTY, "-m", f'Revert "{subject}"')
        return
    git(container, workspace, "revert", "--no-edit", _HEAD)


def diff_stat(container: str, workspace: str) -> str:
    """Summary of what changed in the last commit."""
    return git(container, workspace, _DIFF, "--stat", _PARENT, _HEAD)


def changed_files(container: str, workspace: str) -> list[str]:
    """List of files changed in the last commit."""
    out = git(container, workspace, _DIFF, "--name-only", _PARENT, _HEAD)
    return [f for f in out.splitlines() if f.strip()]


def save_patch(container: str, workspace: str, out_path: str | Path) -> None:
    """Export the last commit as a patch file on the host."""
    patch = git(container, workspace, "format-patch", "--stdout", _PARENT)
    Path(out_path).write_text(patch)


# What landed.patch carries is what the server runs, and nothing else: not the agent's probe
# scripts under arbor/eval/ and not bytecode, which a downstream baseline would otherwise
# have to split out by hand. Everything else
# under arbor/ IS served and must stay: TunableOp tables (arbor/tunableop/*.csv), a tuned
# fused-MoE table and its AITER JIT links and sources.
HARNESS_FILES = ("arbor/config.json",)
# The agent's own instruments: evaluators and probes the server never imports. They still
# carry across containers, in scratch.patch, because the agent works with them; they never
# reach an export, an integration or another tree. A config's `scratch_paths` adds more.
# `eval` is the packs' probe space at the workspace's top, which the loop already treats as
# read-only (READONLY_PROBE_PREFIXES): agents keep their logs, probes and even core dumps
# there, and none of it may ride in a KEEP's patches. Logs are never served, wherever
# the agent leaves one.
SCRATCH_PATHS = ("arbor/eval", "eval", "*.log")
# A file this large is no source change. Such a file stays in the tree and out of every patch
# (landed.patch, scratch.patch and a KEEP's), each named where its patch is written (`oversize`).
OVERSIZE_BYTES = 10 * 1024 * 1024
# Pathspecs match with fnmatch, where `*` crosses `/`: these catch bytecode at any depth,
# the package root's own __pycache__/ included, which the baseline commit tracks whenever the
# image shipped it.
BYTECODE_EXCLUDES = (":(exclude)*__pycache__/*", ":(exclude)*.pyc", ":(exclude)*.pyo")


def scratch_paths(config: dict | None = None) -> tuple[str, ...]:
    """The scratch paths: the defaults plus the config's ``scratch_paths``, without trailing /."""
    extra = (config or {}).get("scratch_paths") or ()
    if isinstance(extra, str):
        extra = (extra,)
    out: list[str] = []
    for p in (*SCRATCH_PATHS, *extra):
        p = str(p).strip().rstrip("/")
        if p and p not in out:
            out.append(p)
    return tuple(out)


def landed_pathspec(config: dict | None = None) -> list[str]:
    """The pathspec of the served tree: what landed.patch holds and what every check compares."""
    return [
        ".",
        *(f":(exclude){p}" for p in HARNESS_FILES),
        *(f":(exclude){p}" for p in scratch_paths(config)),
        *BYTECODE_EXCLUDES,
    ]


def scratch_pathspec(config: dict | None = None) -> list[str]:
    """The pathspec of the agent's scratch: what scratch.patch holds."""
    return [*scratch_paths(config), *BYTECODE_EXCLUDES]


def oversize(container: str, workspace: str, base: str, head: str, spec: list[str]) -> list[dict]:
    """The files ``spec`` covers that differ between ``base`` and ``head`` and are over
    OVERSIZE_BYTES at ``head``, as ``{"path", "bytes"}``, for a patch to leave out (``without``)."""
    names = [
        n
        for n in git(container, workspace, _DIFF, "--name-only", "--no-renames", "-z", base, head, "--", *spec).split(
            "\0"
        )
        if n.strip()
    ]
    if not names:
        return []
    big = []
    for entry in git(container, workspace, "ls-tree", "-r", "-l", "-z", head, "--", *names).split("\0"):
        meta, _, path = entry.partition("\t")
        size = meta.split()[-1] if meta.split() else ""
        if path and size.isdigit() and int(size) > OVERSIZE_BYTES:
            big.append({"path": path, "bytes": int(size)})
    return big


def without(spec: list[str], files: list[dict]) -> list[str]:
    """``spec`` with each of ``files`` (``oversize``'s) excluded by its literal path."""
    return [*spec, *(f":(exclude,literal){f['path']}" for f in files)]


def _guarded(container: str, workspace: str, base: str, spec: list[str], what: str) -> list[str]:
    """``spec`` without the files too large for a patch, each named on stderr as left out of ``what``."""
    big = oversize(container, workspace, base, _HEAD, spec)
    for f in big:
        print(
            f"[arbor] {what} leaves out {f['path']} ({f['bytes']} bytes, over {OVERSIZE_BYTES}): it stays in the tree",
            file=sys.stderr,
        )
    return without(spec, big)


def _root_commit(container: str, workspace: str) -> str:
    root = git(container, workspace, "rev-list", "--max-parents=0", _HEAD).strip()
    root = root.splitlines()[0].strip() if root else ""
    if not root:
        raise RuntimeError("could not resolve the repository root commit")
    return root


def base_commit(container: str, workspace: str, config: dict | None = None) -> str:
    """The commit the served tree is measured against: what the patches diff from.

    Standalone, the repository's first commit: the launcher git-inits the image's tree.
    In component mode a host may hand over a worktree with history behind it (MB's is its
    experiment repository at the branch's start commit, with the session root and earlier
    merges before that), so ``component.root`` names the start commit, and the first commit
    is only the fallback. A ``component.root`` that is not a commit of
    the workspace raises: the driver refuses such a config at start.
    """
    config = config or {}
    root = None
    if config.get("mode") == "component" and isinstance(config.get("component"), dict):
        root = config["component"].get("root")
    if not root:
        return _root_commit(container, workspace)
    r = run_in(
        container,
        [_GIT, _REV_PARSE, "--verify", _QUIET, f"{root}^{{commit}}"],
        workdir=workspace,
        capture_output=True,
        text=True,
    )
    sha = r.stdout.strip() if r.returncode == 0 else ""
    if not sha:
        raise RuntimeError(f"component.root {root} is not a commit of {workspace}")
    return sha


#: The subjects of the commits Arbor makes in a workspace itself, a revert aside (``own_commit``):

#: - ``arbor: ...`` and ``arbor <word>: ...``, the form of every subject Arbor names after itself: the tree at a start
#:   (``kept.START``), a tree's baseline, a checkpoint's restore (``arbor restore:``), a slot's round base
#:   (``slots.BASE_PREFIX``), the master's integration of an order (``integrate.PREFIX``), and the next one written so.
#:   A list of them kept here by hand missed one each time one was added;
#: - the four that are not of that form: the seed of arbor/config.json, the workspace config's restore, a restore of
#:   the kept tree (``kept._RESTORE``), an iteration's commit.

#: arbor/tests/test_ab.py walks the code's own constants and asks that each is own.
OWN_COMMITS = re.compile(
    r"^(arbor( \w+)?: |chore: seed arbor/config\.json baseline$|restore: workspace config$|"
    r"Restore the kept tree of |iter-\d+:)"
)
#: How git, and Arbor after it, names the revert of a commit: ``Revert "<subject>"``.
_REVERT = 'Revert "'


def own_commit(subject: str) -> bool:
    """Whether a commit with this subject is one Arbor made itself: one of ``OWN_COMMITS``, or a revert of one (a
    revert of a revert too). A revert takes its commit's subject whatever that is (arbor/execute/kept.py), so the
    revert of an iteration is own and so is the revert of an integration; the revert of a project's commit is not."""
    while subject.startswith(_REVERT) and subject.endswith('"'):
        subject = subject[len(_REVERT) : -1]
    return bool(OWN_COMMITS.match(subject))


#: More commits than this that are not Arbor's own, in the whole history behind a fresh session's start, the first
#: commit counted with them: a project's own history (an image's clone of its repository), not a tree a launcher
#: laid down (the image's tree as the first commit, then at most 19 of its own).
HISTORY_COMMITS = 20


def history_problem(container: str, workspace: str, config: dict | None = None) -> str | None:
    """Why a fresh session cannot start on this workspace, or None: its first commit is a project's history, not the
    tree it was given. Each KEEP's diff, the checkpoints, ``landed.patch`` and a round end's A/B are taken against
    ``base_commit``, the first commit unless a host names ``component.root``. On an image's own clone of its project,
    with a baseline committed on top, the first commit is the project's first, and all of them hold the whole tree
    (the checkpoints then trip the secret scan and are not taken). A workspace a launcher made (the image's tree as
    its first commit, then a few commits, as a slot's round base) has at most ``HISTORY_COMMITS`` of its own."""
    config = config or {}
    if config.get("mode") == "component" and (config.get("component") or {}).get("root"):
        return None
    count = int(git(container, workspace, "rev-list", "--count", _HEAD).strip() or 0)
    own = sum(1 for line in git(container, workspace, _LOG, _SUBJECT).splitlines() if own_commit(line))
    if count - own <= HISTORY_COMMITS:
        return None
    root = _root_commit(container, workspace)
    subject = git(container, workspace, _LOG, "-1", _SUBJECT, root).strip()
    return (
        f"the workspace {workspace} carries a project's history ({count} commits; the first, {root[:10]}, is "
        f"\"{subject[:60]}\"). Arbor takes each KEEP's diff, the checkpoints, landed.patch and a round end's A/B "
        "against the workspace's first commit, so here they would hold the whole tree. Start from a repository "
        "whose first commit is the tree the campaign starts from: move its .git away, then `git init` and commit "
        "the tree once. (A host that hands over a worktree with history names its start in `component.root`.)"
    )


def _write_diff(container: str, workspace: str, out_path: str | Path, *args: str) -> None:
    """`git diff *args`, written byte for byte as git produced it.

    Never through git(), which strips the output. `git apply` REQUIRES the
    terminating newline: with it stripped, every landed.patch was rejected as
    "corrupt patch at line <last>", and the restore block fell back to replaying
    per-iteration patches. Adding back one newline was not
    enough either: a binary hunk ends with a blank line, so when a binary file
    came last the patch still lost it, and `git apply` reported "corrupt binary
    patch" yet exited 0 having skipped the file. Bytes,
    not text, so a source file in another encoding cannot fail the write.
    """
    r = run_in(container, [_GIT, _DIFF, *args], workdir=workspace, capture_output=True)
    if r.returncode != 0:
        err = (r.stderr or r.stdout or b"").decode(errors="replace").strip()
        raise RuntimeError(f"git diff failed (exit {r.returncode}): {err}")
    Path(out_path).write_bytes(r.stdout)


def save_landed_patch(container: str, workspace: str, out_path: str | Path, config: dict | None = None) -> None:
    """Export the WHOLE served tree's diff against the campaign's root commit.

    The repo lives inside the container, so it dies with the container -- which
    means every landed KEEP dies with it. A recreated container silently loses
    them, and later iterations then measure a stock tree against a bar that
    only the enhanced tree could reach.

    Per-iteration patches under ``iter_N/patch.diff`` are not sufficient to
    rebuild from: a retroactively corrected verdict never archived one, and
    replaying N patches in
    sequence multiplies the chance one fails to apply. One cumulative diff
    against the root commit is a single, always-current artifact on shared
    storage, and it is exactly what a fresh container needs.

    Written on every KEEP, overwriting the previous copy. Raises on a git
    failure; the caller treats that as bookkeeping that must not be able to
    overturn a verdict.

    Served files only (``landed_pathspec``). arbor/config.json is HARNESS-WRITTEN,
    not landed work: it is seeded with different content by every fresh git-init,
    so including it makes the patch fail to apply against a new repo, and `git
    apply` is atomic: that one file takes the real source changes down with it.
    Excluding all of arbor/ would be wrong the other way: it dropped a KEEP's
    own files there (TunableOp tables, which a kept
    PYTORCH_TUNABLEOP_FILENAME points at), so the next container ran
    without them. The agent's scratch goes to scratch.patch instead
    (``save_scratch_patch``), and bytecode goes nowhere.
    `--binary` so a patch is never silently lossy when a binary appears.
    The base is ``base_commit``: the first commit, or a host's ``component.root``.
    """
    root = base_commit(container, workspace, config)
    spec = _guarded(container, workspace, root, landed_pathspec(config), "landed.patch")
    _write_diff(container, workspace, out_path, "--binary", root, _HEAD, "--", *spec)


def save_scratch_patch(container: str, workspace: str, out_path: str | Path, config: dict | None = None) -> None:
    """Export the agent's scratch (``scratch_paths``) against the root commit.

    The probes and evaluators a pack tells the agent to keep in the tree must
    survive a fresh container, as they did while they rode in landed.patch, but
    they are not served code. Written on every KEEP and PROBE (the verdicts that
    keep their commit); the launcher applies it after landed.patch. An empty file
    when there is no scratch.
    """
    root = base_commit(container, workspace, config)
    spec = _guarded(container, workspace, root, scratch_pathspec(config), "scratch.patch")
    _write_diff(container, workspace, out_path, "--binary", root, _HEAD, "--", *spec)


def recover_orphaned_commit(container: str, workspace: str, recorded_iteration: int) -> bool:
    """Revert all iter-N commits whose N exceeds recorded_iteration.

    Happens when the process is killed after commit() but before state.save().
    Handles multiple stacked orphans (e.g. killed run left 2 commits).
    Returns True if any revert was performed.

    An iteration already reverted is not an orphan: its ``Revert "iter-N: ..."`` commit has
    undone it, and reverting that revert would put the change back. Earlier the walk matched
    the revert too, so a retried iteration re-applied the change it had just undone, and the
    tree held a patch the session recorded as reverted. The walk goes down from HEAD: a
    revert marks its iteration undone, an ``iter-N:`` commit above the record that is not
    undone is an orphan, and anything else ends the walk. The orphans are reverted newest
    first, and what the recovery changed is logged.
    """
    try:
        log = git(container, workspace, _LOG, "-60", "--format=%H%x09%s")
    except RuntimeError:
        return False
    undone: set[int] = set()
    orphans: list[tuple[str, str]] = []
    for line in log.splitlines():
        sha, _, subject = line.partition("\t")
        m = re.match(r'Revert "iter-(\d+):', subject)
        if m:
            undone.add(int(m.group(1)))
            continue
        m = re.match(r"iter-(\d+):", subject)
        if not m or int(m.group(1)) <= recorded_iteration:
            break
        if int(m.group(1)) not in undone:
            orphans.append((sha, subject))
    if not orphans:
        return False
    before = git(container, workspace, _REV_PARSE, _HEAD)
    try:
        git(container, workspace, "checkout", "--", ".")
        git(container, workspace, "clean", "-fd")
    except RuntimeError:
        # A tree that cannot be cleaned is still reverted below: `git revert` refuses a dirty tree on its own, and
        # that error is the one the caller sees.
        pass
    for sha, subject in orphans:
        print(
            f"[arbor] Orphaned commit detected ({subject.split(':', 1)[0]} > recorded "
            f"iter-{recorded_iteration}) — reverting: {subject[:60]}"
        )
        empty = (
            run_in(container, [_GIT, _DIFF, _QUIET, f"{sha}~1", sha], workdir=workspace, capture_output=True).returncode
            == 0
        )
        if empty:
            git(container, workspace, _COMMIT, _ALLOW_EMPTY, "-m", f'Revert "{subject}"')
        else:
            git(container, workspace, "revert", "--no-edit", sha)
    print(
        f"[arbor] Orphan recovery changed: "
        f"{git(container, workspace, _DIFF, '--stat', before, _HEAD).strip() or 'nothing in the tree'}"
    )
    return True
