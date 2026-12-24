# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the server the harness starts: its launch, start and stop, its probes, its log, its lease of the cards.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from arbor import component, frameworks, secret_env

from arbor.policy.claude_loop.values import (
    _ARM_UNKNOWN,
    _BASH,
    _CAT,
    _DEFAULT_PORT,
    _DOCKER,
    _KIB,
    _KV_TRACE_FILE,
    _LOG_TAIL_CMD_S,
    _LOG_TAIL_LINES,
    _MINUTE_WHOLE_S,
    _PGREP_S,
    _QUICK_CMD_S,
    _REPLACE,
    _SERVER,
    _SESSION_FILE,
    _TEN,
    _TEN_S,
    _TWO_MINUTES_WHOLE_S,
    _UTF8,
)

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


#: What ABORTED.md says when a server of Arbor's did not stop: the mark the next start knows that stop by.
STUCK_MARK = "did not stop on SIGTERM and still holds its cards"


def _own_server_processes(config: dict, container: str) -> list[str]:
    """The servers Arbor started that are still running after its stop, each as ``<pid> <command>``: under a host,
    the process group its PID file names; standalone, every process in the container that a framework's stop
    pattern names.

    Under a host the GROUP is asked, as the stop itself asks it (``preflight.stop_own_server``): the server's
    leader can be dead while a member of its group (an engine's child) still runs and holds the cards. Asked for
    its leader alone, such a server read as gone, and the cards it held were booked as another process's
    (``node_busy``) where a server of Arbor's did not stop (``server_stuck``): on a host that reaps its dead,
    since the leader's PID is then gone, and on one that does not, since ``_server_alive`` reads a zombie as
    dead."""
    if component.server_on_host(config):
        from arbor.execute import preflight

        pid_file = component.server_paths(component.session_root(config))[0]
        pgid = preflight._pid_of(pid_file)
        if pgid is None or not preflight.group_alive(pgid):
            return []
        if _server_alive(config):
            return [f"{pgid} (the server in {pid_file.name})"]
        return [
            f"{pgid} (the process group of the server in {pid_file.name}: its leader has exited, and a member "
            f"of the group still runs)"
        ]
    from arbor.execute.workspace import run_in

    found: dict[str, str] = {}
    for pattern in (*frameworks.union("stop_patterns"), *frameworks.union("post_grace_patterns")):
        try:
            r = run_in(
                container, ["pgrep", "-af", _not_itself(pattern)], capture_output=True, text=True, timeout=_PGREP_S
            )
        except Exception:  # a process list that cannot be read shows none
            _logger.debug("a process list was not read in the container", exc_info=True)
            continue
        if r.returncode == 0:
            for line in (r.stdout or "").splitlines() or [f"? {pattern}"]:
                pid, _, command = line.strip().partition(" ")
                found.setdefault(pid, f"{pid} {command[:80]}".strip())
    return list(found.values())


def _not_itself(pattern: str) -> str:
    """``pattern`` with its first letter as a class of one (``vllm serve`` -> ``[v]llm serve``): it matches the same
    processes, and not a command line that holds the pattern as written, such as another run's ``pgrep`` for its own
    server on the same machine (standalone on ``@host``), which read as a server of Arbor's that did not stop."""
    at = next((i for i, c in enumerate(pattern) if c.isalnum()), None)
    return pattern if at is None else f"{pattern[:at]}[{pattern[at]}]{pattern[at + 1 :]}"


def _own_server_runs(config: dict, container: str) -> bool:
    return bool(_own_server_processes(config, container))


def _stuck(config: dict, container: str, held: str) -> str | None:
    """Whose the cards held after Arbor's own stop are. None: another process's (``node_busy``). Else a server Arbor
    started is still running and holds them, and this is the stop's message: Arbor does not kill it harder, the run
    ends, and a person clears it."""
    running = _own_server_processes(config, container)
    if not running:
        return None
    return (
        f"a server Arbor started {STUCK_MARK} ({held}). Arbor never sends SIGKILL: killing a server that way "
        f"skips its cleanup, and the cards' memory can stay held after it exits, so a person decides how to clear "
        f"it. Still running: "
        f"{'; '.join(running[:6])}. Once no server of Arbor's runs and the cards are free, start the same "
        f"command again: it goes on from here."
    )


#: Memory a card may hold with our server stopped: above it, another process holds the card.
HELD_GB = _TEN


_UNMAPPED: set = set()


def _lease_vram(config: dict, gpu_ids) -> dict[int, int]:
    """The GB each card Arbor's server may use holds, by the card's number (rocm-smi's): standalone, ``gpu_ids`` (every
    card without them); under a host, only the leased cards, ``gpu_ids`` through the host's device masks and the
    ROCR device order (``watch.campaign_cards``), and none without a lease or when they cannot be mapped (said once).

    ``gpu_vram_used`` reads ``rocm-smi`` and the order is ``amd-smi``'s, so the two must number the cards alike.
    On the node this was read, they do: ``rocm-smi --showbus`` and ``amd-smi list`` give the same PCI address for
    every card of the same number, under SPX and under DPX."""
    from arbor.execute import watch

    if not component.server_on_host(config):
        return watch.gpu_vram_used(gpu_ids)
    if not gpu_ids:
        return {}
    cards = watch.campaign_cards(gpu_ids)
    if cards is None:
        if str(gpu_ids) not in _UNMAPPED:
            _UNMAPPED.add(str(gpu_ids))
            print(
                f"[arbor] The lease's GPUs {gpu_ids} cannot be mapped to the node's cards through the host's masks "
                f"(ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES): their memory is not read before a server start",
                file=sys.stderr,
                flush=True,
            )
        return {}
    return watch.gpu_vram_used(cards)


def _lease_held(config: dict, container: str, gpu_ids) -> str:
    """Why the server cannot start now, with ours stopped: the cards another process holds, or the host memory a
    server pins (``server_host_memory_gb``, a CPU KV offload) that is not available; ``""`` when it can start.

    Under a host only the leased cards are read (``gpu_ids``): the others are the host's. A reading that cannot be
    taken holds nothing, as before this check. Why it exists: under a host, processes left on the lease held most of
    each card's memory, and every server start failed for hours."""
    held = []
    try:
        vram = _lease_vram(config, gpu_ids)
    except Exception:  # a reading that cannot be taken holds nothing
        _logger.debug("the lease's memory was not read", exc_info=True)
        vram = {}
    cards = {gpu: gb for gpu, gb in vram.items() if gb >= HELD_GB}
    if cards:
        held.append("GPU " + ", ".join(f"{g} holds {gb} GB" for g, gb in sorted(cards.items())))
    need = config.get("server_host_memory_gb")
    if need:
        available = _mem_available_gb(container)
        if available is not None and available < float(need):
            held.append(f"host memory: {available:.0f} GB available, the server pins {float(need):.0f} GB")
    return "; ".join(held)


#: After Arbor stops its own server, the cards may take minutes to come back: a large model's server unloads slowly
#: (much of its memory still resident minutes after the stop), and a candidate started meanwhile is lost as NOT
#: MEASURED. So the release is waited on while it makes progress: the memory still falling, or Arbor's own server
#: still exiting. Memory that stops falling for LEASE_STALL_S is another process's. Never past LEASE_RELEASE_CAP_S,
#: nor the server phase's time. Falling is LEASE_STEP_GB or more since the lowest reading: the cards are read in whole
#: GB, so the last of a server's memory drains one GB at a time, and each of those steps counts.
LEASE_RELEASE_CAP_S = 900
LEASE_STALL_S = _TWO_MINUTES_WHOLE_S
LEASE_POLL_S = _TEN_S
LEASE_STEP_GB = 1.0


def _held_reading(config: dict, container: str, gpu_ids) -> float:
    """One number that falls as a stopped server lets go: the GB its cards hold, less the host memory available."""
    total = 0.0
    try:
        total += sum(gb for gb in _lease_vram(config, gpu_ids).values() if gb >= HELD_GB)
    except Exception:  # a reading that cannot be taken holds nothing
        _logger.debug("the lease's memory was not read for the held reading", exc_info=True)
    if config.get("server_host_memory_gb"):
        total -= _mem_available_gb(container) or 0.0
    return total


def _lease_held_after_stop(config: dict, container: str, gpu_ids) -> str:
    """``_lease_held`` once the server Arbor just stopped has given its cards back, or has stopped giving them back:
    ``""`` as soon as nothing is held; else waited on while the reading falls or Arbor's own server still runs, and the
    reason once it has not moved for LEASE_STALL_S, or at the cap."""
    held = _lease_held(config, container, gpu_ids)
    if not held:
        return ""
    cap = LEASE_RELEASE_CAP_S
    phase = component.phase_seconds(config, _SERVER)
    if phase is not None:
        cap = max(0.0, min(cap, phase))
    start = last_move = time.monotonic()
    last = _held_reading(config, container, gpu_ids)
    print(
        f"[arbor] The cards are not free yet ({held}): waiting while the stopped server lets go "
        f"(up to {cap / _MINUTE_WHOLE_S:.0f} min)",
        file=sys.stderr,
        flush=True,
    )
    while time.monotonic() - start < cap:
        time.sleep(LEASE_POLL_S)
        held = _lease_held(config, container, gpu_ids)
        if not held:
            print(f"[arbor] The cards are free after {time.monotonic() - start:.0f} s", file=sys.stderr, flush=True)
            return ""
        now = _held_reading(config, container, gpu_ids)
        if now <= last - LEASE_STEP_GB or _server_alive(config):
            last_move = time.monotonic()
        last = min(last, now)
        if time.monotonic() - last_move >= LEASE_STALL_S:
            break
    return held


def _mem_available_gb(container: str) -> float | None:
    """``MemAvailable`` where the server runs, in GB; None when it cannot be read."""
    from arbor.execute.workspace import run_in

    try:
        out = run_in(container, [_CAT, "/proc/meminfo"], capture_output=True, text=True, timeout=_QUICK_CMD_S).stdout
    except Exception:  # what cannot be read is None
        _logger.debug("the memory available where the server runs was not read", exc_info=True)
        return None
    for line in out.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / _KIB / _KIB
    return None


# ── Server lifecycle (harness-owned) ────────────────────────────────────────


def _server_launch_cmd(config: dict, server_flags: str | None = None, server_env: dict | None = None) -> str:
    """Build the framework-appropriate server launch command.

    The framework is declared in the config (`"framework": "vllm"`, say); honour
    it, never a hardcoded `python3 -m sglang.launch_server`. The command
    itself is that framework's adapter's (arbor/frameworks/).

    `server_flags` defaults to the LIVE flags (workspace arbor/config.json over
    the static config), not to the static config alone. Reading the static
    config here is what silently discarded every flag-valued change an agent
    made — see arbor.execute.bench._live_flags for the full account. Callers
    that already resolved the flags pass them in to avoid a second container
    read.

    `server_env` is the same for the env, and the command carries it as
    `env K=V ...` in front of the server. It used to carry none: the server
    sub-agent launched with `docker exec <c> bash -c '<cmd>'`, so the server ran
    on the container's own env while the baseline was launched with
    `-e server_env` (by the campaign's baseline launcher), and an agent's env
    change never reached it (arbor/measure/armcheck.py records what does).

    In component mode (arbor/component.py) the command never carries a GPU mask
    (the host sets ROCR_/HIP_/CUDA_VISIBLE_DEVICES, so a server never lands on
    cards outside its lease), starts the server in a process group of its own,
    and writes its PID and log to ``<session>/server/``: what the harness stops is
    that group and nothing else.
    """
    from arbor.execute.bench import _live_env, _live_flags

    if server_flags is None:
        server_flags = _live_flags(config)
    if server_env is None:
        server_env = _live_env(config)
    if component.server_on_host(config):
        pid_file, log = component.server_paths(component.session_root(config))
        # On this host the server is Arbor's own child, or the server agent's: it is started without the
        # variables that hold a credential (arbor/secret_env.py), which a container never gets.
        return secret_env.unset_words(secret_env.config_names(config)) + frameworks.get(config).launch_cmd(
            config, component.strip_masks(server_env), server_flags, log_path=str(log), pid_file=str(pid_file)
        )
    return frameworks.get(config).launch_cmd(config, server_env, server_flags)


def _start_server(config: dict, extra_env: dict | None = None) -> int:
    """Start the inference server (``_launch_server``) and note when, for the next wait on its port
    (``_note_wait``'s ``boot_s``). A launch that gives no PID is forgotten at once, with what it was said to be
    for: its time must not be read as the boot of a server someone else starts later."""
    port = config.get("port", _DEFAULT_PORT)
    _LAUNCHED[port] = time.monotonic()
    try:
        pid = _launch_server(config, extra_env=extra_env)
    except BaseException:
        _forget_start(port)
        raise
    if not pid:
        _forget_start(port)
    return pid


def _forget_start(port) -> None:
    """No server of the harness's own is coming up on ``port``, or the one there is being stopped: the noted
    start and its label go, so neither outlives the start it was said for."""
    _LAUNCHED.pop(port, None)
    _WHAT.clear()


def _launch_server(config: dict, extra_env: dict | None = None) -> int:
    """Start the inference server inside the container. Returns the server PID.

    In component mode on this host instead, with no GPU selection of its own (the
    host's masks hold), and the KV trace in the session rather than /tmp.
    ``extra_env`` is set over the arm's env: the switches a KEEP lands, served on
    (arbor/measure/switches.py).
    """
    container = config.get("docker_container", "")
    comp = component.server_on_host(config)

    from arbor.execute.bench import _live_env, _live_flags

    # Read flags the same way env is read: workspace arbor/config.json wins.
    # Reading the static config here is what silently discarded every
    # flag-valued change an agent made — see _live_flags for the full account.
    server_flags = _live_flags(config)
    env = {**_live_env(config), **(extra_env or {})}

    # The GPU selection (ROCR_VISIBLE_DEVICES the cards, HIP_VISIBLE_DEVICES the
    # identity on ROCR's list), then the env the flags call for (HiCache's KV
    # trace): arbor/frameworks/base.py says why each is what it is.
    fw = frameworks.get(config)
    if not comp:
        env = fw.device_env(env, ",".join(map(str, component.gpu_list(config.get("gpu_ids")) or [])))
    env.update(fw.extra_env(server_flags))
    if comp:
        server_dir = component.server_paths(component.session_root(config))[0].parent
        server_dir.mkdir(parents=True, exist_ok=True)
        if "SGLANG_KV_TRACE_PATH" in env:
            env["SGLANG_KV_TRACE_PATH"] = str(server_dir / _KV_TRACE_FILE)

    # The command carries the env (`env K=V ...`), as the server sub-agent's does.
    launch_cmd = _server_launch_cmd(config, server_flags, env)

    r = subprocess.run(
        [_BASH, "-c", launch_cmd]
        if comp
        else [
            _DOCKER,
            "exec",
            *secret_env.docker_flags(secret_env.config_names(config)),
            container,
            _BASH,
            "-c",
            launch_cmd,
        ],
        capture_output=True,
        text=True,
        timeout=_QUICK_CMD_S,
    )
    pid_str = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "0"
    try:
        pid = int(pid_str)
    except ValueError:
        pid = 0
    if not comp:
        _note_started(config, pid)
    return pid


#: The server Arbor itself started in a container, by where it serves: ``{(container, port): pid}``, the PID as the
#: container counts it. Forgotten at Arbor's stop. A server the agent starts in its own turn is never here.
_started: dict[tuple[str, int], int] = {}


def _server_key(config: dict) -> tuple[str, int]:
    return str(config.get("docker_container", "")), int(config.get("port", _DEFAULT_PORT) or 0)


def _note_started(config: dict, pid: int) -> None:
    if pid > 0:
        _started[_server_key(config)] = pid
    else:
        _started.pop(_server_key(config), None)


def _proc_state(stat: str) -> str:
    """The state letter of ``/proc/<pid>/stat`` (``R``, ``S``, ``Z``...): the field after the command's closing
    parenthesis, which may hold spaces and parentheses itself; "" when the text is not one."""
    head, sep, rest = (stat or "").rpartition(")")
    fields = rest.split()
    return fields[0] if sep and fields else ""


def _container_server_alive(config: dict) -> bool | None:
    """Whether the server Arbor started in the container still runs; None when Arbor started none there, or when
    the container cannot be asked. Dead needs two things: the process the launch named is gone or a zombie, and no
    process of any framework's server is left in the container (a launch that forks leaves the server under another
    PID)."""
    container, _ = key = _server_key(config)
    pid = _started.get(key)
    if not pid or not container:
        return None
    from arbor.execute.workspace import run_in

    try:
        r = run_in(container, [_CAT, f"/proc/{pid}/stat"], capture_output=True, text=True, timeout=_QUICK_CMD_S)
    except Exception:  # a container that cannot be asked says nothing
        _logger.debug("the server's process was not read in the container", exc_info=True)
        return None
    # A process that has exited but was never reaped is still in /proc, as a zombie (state Z): it is dead. That is
    # what a server that died leaves where the container's first process does not reap (`sleep infinity` without
    # `docker run --init`), and read as running it was waited for until the boot cap.
    if r.returncode == 0 and _proc_state(r.stdout) != "Z":
        return True
    if r.returncode not in (0, 1):
        return None
    for pattern in (*frameworks.union("stop_patterns"), *frameworks.union("post_grace_patterns")):
        try:
            r = run_in(container, ["pgrep", "-f", pattern], capture_output=True, text=True, timeout=_PGREP_S)
        except Exception:  # a container that cannot be asked says nothing
            _logger.debug("the servers' processes were not listed in the container", exc_info=True)
            return None
        if r.returncode == 0:
            # A match may be a zombie too: vLLM's EngineCore renames itself `VLLM::...`, and one that died unreaped
            # keeps that name. Only a process that is not a zombie runs; with no PIDs to read, it is taken as running.
            pids = [p for p in (r.stdout or "").split() if p.isdigit()]
            if not pids or _any_running(container, pids):
                return True
            continue
        if r.returncode != 1:
            return None
    return False


def _any_running(container: str, pids: list[str]) -> bool:
    """Whether any of ``pids`` in the container is a process that is not a zombie; True when that cannot be read."""
    from arbor.execute.workspace import run_in

    try:
        r = run_in(
            container, [_CAT, *(f"/proc/{p}/stat" for p in pids)], capture_output=True, text=True, timeout=_QUICK_CMD_S
        )
    except Exception:  # what cannot be read is not called dead
        _logger.debug("the processes' states were not read in the container", exc_info=True)
        return True
    states = [_proc_state(line) for line in (r.stdout or "").splitlines() if line.strip()]
    return any(state not in ("Z", "") for state in states) or (not states and r.returncode == 0)


def _collect_kv_trace(container: str, iter_dir: Path, arbor_root: str, local: Path | None = None) -> None:
    """Copy KV trace from container after bench, run analyzer, save results.

    ``local``: component mode's trace, a file in the session on this host (no docker).
    """
    trace_path = iter_dir / _KV_TRACE_FILE
    try:
        if local is not None:
            if not Path(local).is_file():
                return
            import shutil

            shutil.copyfile(local, trace_path)
        else:
            r = subprocess.run(
                [_DOCKER, "cp", f"{container}:/tmp/kv_trace.jsonl", str(trace_path)],
                capture_output=True,
                timeout=_QUICK_CMD_S,
            )
            if r.returncode != 0:
                return
        if not trace_path.exists() or trace_path.stat().st_size == 0:
            return

        print(f"[arbor] KV trace: {trace_path.stat().st_size / _KIB:.0f} KB", file=sys.stderr, flush=True)

        analyzer = Path(arbor_root) / "packs" / "agentx" / "tools" / "kv_trace_analyze.py"
        if analyzer.exists():
            analysis_path = iter_dir / "kv_trace_analysis.json"
            r = subprocess.run(
                [sys.executable, str(analyzer), str(trace_path), "--json", str(analysis_path)],
                capture_output=True,
                text=True,
                timeout=_QUICK_CMD_S,
            )
            if r.returncode == 0 and analysis_path.exists():
                print(f"[arbor] KV trace analysis saved to {analysis_path}", file=sys.stderr, flush=True)
            if r.stdout.strip():
                summary_path = iter_dir / "kv_trace_summary.txt"
                summary_path.write_text(r.stdout)
    except Exception as e:  # a trace is evidence: its collection never costs the iteration
        _logger.debug("the KV trace was not collected", exc_info=True)
        print(f"[arbor] KV trace collection: {e}", file=sys.stderr, flush=True)


#: curl's exit when nothing listens at the address: no connection was made.
CURL_NO_CONNECT = 7


def _curl(config: dict, args: list[str], timeout: float, **kwargs) -> subprocess.CompletedProcess:
    """``curl <args>`` at the served port: from here, where a server on this host's network answers. When nothing
    listens here at all (curl's exit ``CURL_NO_CONNECT``) and the campaign runs in a container, once more inside the
    container: a server on a network of the container's own, or on another node behind a remote docker daemon,
    answers only there. A server that answered here, a refusal and a timeout are final: the second probe is for no
    connection alone, so a campaign whose port answers here is probed as it always was. ``timeout`` bounds each."""
    r = subprocess.run(["curl", *args], timeout=timeout, **kwargs)
    from arbor.execute.workspace import HOST, run_in

    container = config.get("docker_container") or ""
    if getattr(r, "returncode", 0) != CURL_NO_CONNECT or not container or container == HOST:
        return r
    return run_in(container, ["curl", *args], timeout=timeout, **kwargs)


def _server_alive(config: dict) -> bool | None:
    """Whether the server Arbor started still runs: under a host by the process in its PID file, in a container by
    the process its own launch started (``_container_server_alive``). None when that cannot be told: a server the
    agent or a host started another way.

    Under a host a zombie is dead, as in a container: a process that exited and that nothing has reaped is still in
    /proc and still answers ``kill(pid, 0)``. Where the host's first process does not reap (a container whose first
    process is ``sleep infinity``), a server that died at its start read as running and was waited for until the
    boot cap, not for the few polls a dead server needs."""
    if not component.server_on_host(config):
        return _container_server_alive(config)
    pid_file = component.server_paths(component.session_root(config))[0]
    try:
        pid = int(pid_file.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    try:  # a command's name may hold any byte: the state is after its ")"
        state = _proc_state(Path(f"/proc/{pid}/stat").read_text(errors=_REPLACE))
    except OSError:  # no /proc, or the process is gone: asked below
        state = ""
    if state in ("Z", "X"):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


#: <session>/: one line for each wait for a server's health, the harness's own log (not part of the host contract;
#: its fields are the harness's to change).
SERVER_STARTS = "server_starts.jsonl"
#: When the harness itself last started a server (``time.monotonic``), by port, until a wait on that port has
#: read it, the start gave no PID, or the server there is stopped.
_LAUNCHED: dict = {}
#: What the next start or wait is for, said by its caller (``_starting``) and read once.
_WHAT: list = []


def _starting(what: str) -> None:
    """Say what the next server start, or wait for one, is for (``root``, ``root_accuracy``, ``iteration``,
    ``control``, ``cold_bench``, ``after_bench``, ``relaunch``, ``switches``, ``ab r<round>_<arm>``): its line in
    ``SERVER_STARTS`` carries it, so a reader tells a control from the start it followed. A start handed on as a
    callback says it where it is handed on: a line with no name is a caller that was missed."""
    _WHAT[:] = [str(what)]


def _note_wait(config: dict, began: float, timeout: float, healthy: bool) -> None:
    """One line in ``<session>/server_starts.jsonl`` for a wait that has ended. ``waited_s`` is the harness's wait
    and is always there; ``boot_s`` is from the harness's own start of that server to the end of the wait, and is
    null when the harness did not start it (an agent's turn did: only the wait is known). Both are read on the
    poll's grid (``poll_s``): health is asked that often, so a time is that much too long at most, and two times a
    poll apart may be the same. ``began`` and a start's time are ``time.monotonic``'s: a wall clock that steps back
    would give a negative wait; ``ts`` is the wall clock's. Never raises: it is a log of a measurement's
    surroundings, not part of one."""
    try:
        now, port = time.monotonic(), config.get("port", _DEFAULT_PORT)
        launched = _LAUNCHED.pop(port, None)
        what = _WHAT.pop() if _WHAT else None
        session = component.session_root(config)
        if not str(config.get("session_root") or "") or not session.is_dir():
            return
        try:
            iteration = json.loads((session / _SESSION_FILE).read_text(encoding=_UTF8)).get("iteration")
        except (OSError, ValueError):
            iteration = 0  # before the session's first save: its root
        line = {
            "ts": round(time.time(), 1),
            "what": what,
            "iteration": iteration,
            "healthy": bool(healthy),
            "waited_s": round(now - began, 1),
            "boot_s": round(now - launched, 1) if launched is not None else None,
            "poll_s": WAIT_POLL_S,
            "bound_s": timeout,
            "port": port,
        }
        with open(session / SERVER_STARTS, "a", encoding=_UTF8) as f:
            f.write(json.dumps(line) + "\n")
    except Exception:  # a log line is never worth a run
        _logger.debug("a server start's line was not written", exc_info=True)


def _wait_healthy(config: dict, timeout: float | None = None) -> bool:
    """Wait until the server answers its health check, for at most ``timeout`` s (component.server_boot_s without
    one). Stop at once when the server Arbor started has died (two polls in a row), with its log's tail: a server
    that exits in seconds would otherwise make the harness wait out the whole cap. That holds under a host and for a
    server Arbor itself started in a container; a server the agent started is waited for as before. Every wait
    leaves a line in the session's ``server_starts.jsonl`` (``_note_wait``)."""
    if timeout is None:
        timeout = component.server_boot_s(config)  # resolved here, so the line says the bound that applied
    began = time.monotonic()
    ok = _poll_healthy(config, timeout)
    _note_wait(config, began, timeout, ok)
    return ok


def _poll_healthy(config: dict, timeout: float) -> bool:
    port = config.get("port", _DEFAULT_PORT)
    health = frameworks.get(config).health_path
    deadline = time.time() + timeout
    gone = 0
    while time.time() < deadline:
        try:
            r = _curl(config, ["-sf", f"http://localhost:{port}{health}"], 5, capture_output=True)
            if r.returncode == 0:
                return True
        except (subprocess.TimeoutExpired, OSError):  # no answer yet: asked again until the deadline
            pass
        gone = gone + 1 if _server_alive(config) is False else 0
        if gone >= 2:
            tail = _server_log_tail(config, config.get("docker_container", ""))
            print(
                f"[arbor] the server exited before it was healthy: not waiting out the {timeout} s cap"
                + (f"; its log ends:\n{tail}" if tail else ""),
                file=sys.stderr,
                flush=True,
            )
            return False
        time.sleep(WAIT_POLL_S)
    return False


#: How often _wait_healthy polls.
WAIT_POLL_S = _TEN_S


def _arm_check(state, config: dict, iter_dir, prior: dict | None = None) -> dict | None:
    """Read the live server against the arm's claim (arbor/measure/armcheck.py).

    Taken once the server is healthy and again before the gate, because the
    bench sub-agent may restart the server; the later read wins unless it
    could not read the server at all. Bookkeeping: it never raises.
    """
    from arbor.measure import armcheck

    mode = state.policy.arm_check
    if mode not in armcheck.MODES:
        print(
            f"[arbor] policy arm_check {mode!r} is not one of {armcheck.MODES}; using 'record'",
            file=sys.stderr,
            flush=True,
        )
        state.policy.arm_check = mode = "record"
    if mode == "off":
        return None
    try:
        if component.server_on_host(config):
            # The server this harness launched, by its PID file, on this host.
            pid_file, log = component.server_paths(component.session_root(config))
            arm = armcheck.check(config, iter_dir, pid_file=pid_file, server_log=log)
        else:
            arm = armcheck.check(config, iter_dir)
    except Exception as e:  # a check that fails is recorded as unknown
        _logger.debug("the arm check failed", exc_info=True)
        arm = {"status": _ARM_UNKNOWN, "reason": f"arm check failed: {e}"}
    if arm["status"] == _ARM_UNKNOWN and prior and prior.get("status") != _ARM_UNKNOWN:
        return prior
    print(f"[arbor] Arm check ({mode}): {arm['status']} — {arm.get('reason', '')}"[:600], file=sys.stderr, flush=True)
    return arm


def _stop_server(config: dict, container: str, gpu_ids, **kw) -> None:
    """Stop the serving server: before a launch, after a failed one, or when VRAM is held.

    Standalone: preflight.stop_server, every framework's pattern swept in the
    container and a wait for the GPUs to empty. Component mode: the server this
    harness launched and only it, by the process group in its PID file
    (preflight.stop_own_server). Inside MB, the sweep's pattern pkill would stop MB's
    own servers, and its VRAM wait would count the host's memory as ours.

    ``gpu_ids`` as a config gives it ("0,1") or as a list: the VRAM wait tests each card
    with ``in``, and a string makes every A/B fail before its first
    server ("'in <string>' requires string as left operand, not int").
    """
    from arbor.execute import preflight

    _forget_start(config.get("port", _DEFAULT_PORT))  # whatever was started there is going: no later wait reads it
    try:
        if component.server_on_host(config):
            preflight.stop_own_server(component.server_paths(component.session_root(config))[0])
            return
        _started.pop(_server_key(config), None)  # whatever serves there next is not the one Arbor started
        preflight.stop_server(container, gpu_ids=component.gpu_list(gpu_ids), **kw)
    finally:
        _end_server_turns()


def _end_server_turns() -> None:
    """Stop what this Arbor's server turns left running beyond the server itself, such as a server the agent
    started by hand: with the server, so that a card held after a stop is another process's."""
    from arbor.execute import turns

    try:
        stopped, running = turns.end_kept(_SERVER)
    except Exception as e:  # what cannot be ended is said, and the stop goes on
        _logger.debug("the processes the server turns left were not ended", exc_info=True)
        print(f"[arbor] server turns' processes: {e}", file=sys.stderr, flush=True)
        return
    if stopped:
        print(
            f"[arbor] stopped {len(stopped)} process(es) the server turns left: {stopped[:8]}"
            + (f"; still running after SIGTERM: {running[:8]}" if running else ""),
            file=sys.stderr,
            flush=True,
        )


def _server_log_tail(config: dict, container: str, lines: int = _LOG_TAIL_LINES) -> str:
    """The server log's last lines: the container's /tmp/server.log, or in component
    mode the session's log on this host."""
    if component.server_on_host(config):
        log = component.server_paths(component.session_root(config))[1]
        try:
            return "\n".join(log.read_text(errors=_REPLACE).splitlines()[-lines:])
        except OSError:
            return ""
    try:
        r = subprocess.run(
            [_DOCKER, "exec", container, "tail", f"-{lines}", "/tmp/server.log"],
            capture_output=True,
            text=True,
            timeout=_LOG_TAIL_CMD_S,
        )
    except subprocess.TimeoutExpired:  # evidence for a row or a prompt, never worth a hang
        return ""
    return r.stdout
