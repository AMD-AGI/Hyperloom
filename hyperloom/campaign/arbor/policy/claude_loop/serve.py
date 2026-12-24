# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the iteration's serving stages: the server's turn, a server that gave up or is unhealthy, the cold cache.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import shlex
import sys
import traceback
from dataclasses import replace
from arbor import checkpoints, component, frameworks, secret_env
from arbor import outcome as oc
from arbor.records import decisions as _decisions
from arbor.policy import waits as _turn_waits

from arbor.policy.claude_loop.values import (
    _AT_MEASURE,
    _AT_SERVE,
    _FINAL_HEALTH_S,
    _GRACEFUL_STOP_S,
    _LOG_TAIL_LINES,
    _NODE_BUSY,
    _SERVER,
    _STUCK,
    _TOOL_BASH,
    _TOOL_EDIT,
    _TOOL_READ,
    _VRAM_FREE_S,
)
from arbor.policy.claude_loop.shapes import _Asks, _Edited, _Iter, _Proposed, _Said, _Served, _Symptom
from arbor.policy.claude_loop.prompts import (
    SERVER_WAIT_ONCE,
    SERVER_WAIT_WORDS,
    _NEVER_WEAKEN,
    _component_server_prompt,
    _inside,
    _server_ready_steps,
    _wait_bound,
)
from arbor.policy.claude_loop.replies import _server_failure
from arbor.policy.claude_loop.turn import _agent_symptom, _run_claude, _turn_dirs
from arbor.policy.claude_loop.bounds import _cut_by, _run_phase
from arbor.policy.claude_loop.server import (
    _arm_check,
    _lease_held_after_stop,
    _server_launch_cmd,
    _server_log_tail,
    _starting,
    _stop_server,
    _wait_healthy,
)
from arbor.policy.claude_loop.booking import _outcome, _settle
from arbor.policy.claude_loop.control import _busy, _serving_outcome
from arbor.policy.claude_loop.restarts import _cold_cache

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


def _iter_server_prompt(it: _Iter) -> str:
    """The server turn's prompt, with the wait the turn runs written into the iteration's directory first
    (arbor/policy/waits.py). On this host, the component's prompt, with the PID file and the rules; in a container,
    the launch as the baseline was launched, the wait, what to do with the log, and the steps that say the server
    is ready."""
    config, container, workspace, port, iter_dir = it.config, it.container, it.workspace, it.port, it.iter_dir
    # The wait the server turn runs is the harness's (arbor/policy/waits.py): in the iteration's directory, so the
    # turn spends no call on a command the CLI refuses, and none on a script of its own. The server's process is
    # named by the framework's pattern, where the launch is the framework's own.
    _fw = frameworks.get(config)
    server_wait = _turn_waits.write(
        iter_dir,
        _turn_waits.SERVER,
        _turn_waits.server_script(
            port,
            process=_turn_waits.Process(
                container=container if _inside(container) else "",
                pattern=_fw.server_pattern if _fw.entrypoint(config) == _fw.default_entrypoint else "",
            ),
            pace=_turn_waits.Pace(bound_s=_wait_bound(config, _SERVER)),
            health_path=_fw.health_path,
        ),
    )
    # Component mode: on this host, with no container, the PID file and the rules.
    return (
        _component_server_prompt(config, workspace, port)
        if component.server_on_host(config)
        else (
            f"The harness has committed your change. Now start the server and confirm it is healthy.\n\n"
            f"## HARD CONSTRAINT — never recreate the container\n"
            f"Do NOT run `docker rm`, `docker run`, `docker create`, or any launch script "
            f"for `{container}`. Restart the SERVER PROCESS inside the existing container "
            f"only. The container filesystem holds the git repository at `{workspace}` "
            f"AND the source change you are about to measure. Recreating the container "
            f"resets both to the image, so the bench would silently measure UNMODIFIED "
            f"code and report it as your change's result. If the container is genuinely "
            f"gone or unhealthy, stop "
            f"and say SERVER_FAILED: container unusable — do not rebuild it yourself.\n\n"
            f"Container: `{container}`\n"
            f"Port: {port}\n"
            f"Server log: `/tmp/server.log`\n\n"
            f"## What to do\n\n"
            f"1. Start the server. The command carries the live `server_env` (as `env K=V ...`)\n"
            f"   and `server_flags` from `{workspace}/arbor/config.json`, the way the baseline\n"
            f"   was launched:\n"
            f"   ```bash\n"
            f"   docker exec {secret_env.docker_words(config)}{container} bash -c "
            f"{shlex.quote(_server_launch_cmd(config))}\n"
            f"   ```\n"
            f"   If you change `arbor/config.json` to get the server up, rebuild the command the\n"
            f"   same way: every `server_env` entry as `env K=V` in front of the server, every\n"
            f'   flag after it (an entry written `{{"sha256": ...}}` stays off the command; `docker exec -e NAME`\n'
            f"   passes it). A server started without them is not the arm being measured, and\n"
            f"   the harness reads the live process's env and flags to check.\n\n"
            f"2. {_turn_waits.says(server_wait, SERVER_WAIT_WORDS, 'startup', SERVER_WAIT_ONCE)}\n"
            f"   A traceback in the log is not by itself a crash: some are printed at every start. The script reads\n"
            f"   the process and the endpoint, not the log.\n"
            f"   Then read the log once with Bash and act on it:\n"
            f"   ```bash\n"
            f"     docker exec {container} tail -30 /tmp/server.log\n"
            f"   ```\n\n"
            + _NEVER_WEAKEN
            + f"4. If the log shows an error (invalid flag, missing module, OOM, crash), **fix it immediately**:\n"
            f"   - Invalid flag → edit `{workspace}/arbor/config.json` to remove or replace it\n"
            f"   - Missing module → remove the flag that requires it; check valid options with: `docker exec {container} {frameworks.get(config).help_cmd()} 2>&1 | grep <flag>`\n"
            f"   - Kill crashed server, restart with fixed flags\n\n" + _server_ready_steps(config, port, container)
        )
    )


def _iter_server_gave_up(it: _Iter, edited: _Edited, reason: str) -> dict:
    """A server turn whose agent gave up, booked (``reason``: its verdict line's words). The server is stopped; with
    its cards held by another process the change is not measured; else the failure is the change's, or the node's
    where the kept tree does not serve either (``_serving_outcome``). The iteration's result."""
    config, container, workspace, gpu_ids = it.config, it.container, it.workspace, it.gpu_ids
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    print(f"[arbor] Server agent gave up: {reason}", file=sys.stderr, flush=True)
    _stop_server(config, container, gpu_ids)
    held = _lease_held_after_stop(config, container, gpu_ids)
    if held:
        return _busy(
            at, held, _Proposed(change, claim_class), f"server failed with its cards held: {held} ({reason[:200]})"
        )
    # The change's, when the node just served cleanly or its kept tree serves when asked again; else the node's.
    out = _serving_outcome(at, _Symptom(_AT_SERVE, oc.START_FAILED, oc.NO_SERVER), _Proposed(change, claim_class))
    # The REVERT row's intent is not the declared one here, as before: the default, WIN.
    return _settle(
        out,
        at,
        _Said(change, f"server failed: {reason}", "B" if oc.booked(out) == oc.REVERT else claim_class),
        undo=workspace,
    )


def _iter_unhealthy(it: _Iter, edited: _Edited, failed: tuple[Exception, str] | None) -> dict:
    """A server that does not answer its health check after its turn, booked. ``failed``: the error and the symptom
    of a server turn whose agent did not run, None where it ran. The server is stopped; with its cards held by
    another process the change is not measured; where the turn's agent did not run, nothing is known about the
    change; else the failure is the change's, or the node's (``_serving_outcome``). The iteration's result."""
    config, container, workspace, gpu_ids = it.config, it.container, it.workspace, it.gpu_ids
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state = at.state
    tail = _server_log_tail(config, container, _LOG_TAIL_LINES)
    reason = f"server not healthy after agent startup. Log: {tail.strip()[-500:]}"
    print(f"[arbor] {reason}", file=sys.stderr, flush=True)
    _stop_server(config, container, gpu_ids)
    held = _lease_held_after_stop(config, container, gpu_ids)
    if held:
        return _busy(at, held, _Proposed(change, claim_class), f"server not healthy with its cards held: {held}")
    # No server came up because the turn that starts it never ran (its agent could not reach its model, or its
    # CLI failed): nothing is known about the change, as when the main agent's turn cannot run.
    if failed is not None:
        server_error, server_symptom = failed
        return _settle(
            _outcome(state, _AT_SERVE, server_symptom),
            at,
            _Said(
                change,
                f"the server turn's agent did not run ({str(server_error)[:300]}), and no server came "
                f"up: nothing is known about this change",
                claim_class,
            ),
        )
    out = _serving_outcome(at, _Symptom(_AT_SERVE, oc.START_FAILED, oc.NO_SERVER), _Proposed(change, claim_class))
    return _settle(out, at, _Said(change, reason, "B" if oc.booked(out) == oc.REVERT else claim_class), undo=workspace)


def _iter_serve(it: _Iter, edited: _Edited) -> _Served | dict:
    """Step 4, the server: the old one stopped, the agent's turn that starts the new one, and the final health
    check. The server as it stands, healthy (``_Served``). The iteration's result where it ends here: cards held by
    another process, a server turn cut by its cap or by a host's bound, an agent that gave up
    (``_iter_server_gave_up``), and a server that is not healthy (``_iter_unhealthy``)."""
    arbor_root, config, container, workspace = it.arbor_root, it.config, it.container, it.workspace
    session_dir_p, iter_dir, gpu_ids = it.session_dir_p, it.iter_dir, it.gpu_ids
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state = at.state
    print("[arbor] Stopping old server...", file=sys.stderr, flush=True)
    _stop_server(config, container, gpu_ids, graceful_wait=_GRACEFUL_STOP_S, vram_check_timeout=_VRAM_FREE_S)
    # A card another process holds fails the start whatever the change is: not measured, and the change stays in the
    # tree to be measured later, instead of a REVERT that drops it.
    held = _lease_held_after_stop(config, container, gpu_ids)
    if held:
        return _busy(
            at,
            held,
            _Proposed(change, claim_class),
            f"the server cannot start: {held} (another process, not this change)",
        )
    if component.server_on_host(config):
        # The launch writes the server's PID and log here (arbor/component.py).
        component.server_paths(component.session_root(config))[0].parent.mkdir(parents=True, exist_ok=True)

    server_prompt = _iter_server_prompt(it)

    print("[arbor] Agent starting server...", file=sys.stderr, flush=True)
    server_error: Exception | None = None  # the server turn's agent could not run (its model unreachable, say)
    try:
        server_output = _run_phase(
            _run_claude(
                server_prompt + _decisions.asks(_SERVER),
                arbor_root,
                allowed_tools=[_TOOL_BASH, _TOOL_READ, _TOOL_EDIT],
                label=_SERVER,
                asks=_Asks(dirs=_turn_dirs(session_dir_p, workspace)),
            ),
            _SERVER,
            config,
        )
    except component.PhaseTimeout as e:
        # Component mode: a server that did not come up in time is infrastructure, not
        # evidence about the change.
        _stop_server(config, container, gpu_ids)
        cut = _cut_by(e.bound) if e.by_deadline else oc.TURN_CAP
        return _settle(_outcome(state, _AT_SERVE, cut), at, _Said(change, str(e), claim_class))
    except Exception as e:  # noqa: BLE001 - the server turn's failure is judged below, with its symptom
        _logger.debug("the server turn failed: %s", checkpoints.redact(traceback.format_exc()))
        server_output, server_error = "", e
        server_symptom = _agent_symptom()
        print(f"[arbor] Server agent error: {e}", file=sys.stderr, flush=True)

    reason = _server_failure(server_output)  # a verdict line, not a mention
    if reason is not None:
        return _iter_server_gave_up(it, edited, reason)

    # Final health check
    _starting("iteration")
    healthy = _wait_healthy(config, timeout=_FINAL_HEALTH_S)
    if not healthy:
        return _iter_unhealthy(it, edited, (server_error, server_symptom) if server_error is not None else None)

    print("[arbor] Server healthy.", file=sys.stderr, flush=True)
    arm = _arm_check(state, config, iter_dir)
    return _Served(arm)


def _iter_cold_cache(it: _Iter, edited: _Edited, served: _Served) -> _Served | dict:
    """Step 4b, the prefix cache emptied before the measured replay: flushed, or the server started again, and the
    row says which. The server as it stands: as it was handed, or with the arm read again where the server was
    started again. The iteration's result where the cache could not be made cold: a busy node, a server that did
    not stop, a host's bound, and a server that did not come back."""
    config, container, iter_dir, gpu_ids = it.config, it.container, it.iter_dir, it.gpu_ids
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state = at.state
    # The server turn's probes, and any earlier replay on this server, leave its prefix cache warm, and a trace replay
    # that finds its prefixes there reads high: up to several points against a host gate that boots a fresh server.
    # So the cache is flushed, or the server restarted, and the row says which (`bench_cache` in its notes).
    cache_mode, cache_why = _cold_cache(config, container, gpu_ids)
    state.iteration_notes["bench_cache"] = cache_mode
    print(f"[arbor] Bench cache: {cache_mode} ({cache_why})", file=sys.stderr, flush=True)
    if cache_mode in (_NODE_BUSY, _STUCK, component.DEADLINE, component.HANDOFF, "lost"):
        # One _outcome call only: each records its cause on the row.
        if cache_mode == _STUCK:
            out = _outcome(state, _AT_SERVE, oc.SERVER_STUCK)
        elif cache_mode == _NODE_BUSY:
            out = _outcome(state, _AT_SERVE, oc.NODE_BUSY)
        elif cache_mode in (component.DEADLINE, component.HANDOFF):
            out = _outcome(state, _AT_MEASURE, _cut_by(cache_mode))
        else:
            out = _outcome(state, _AT_MEASURE, oc.SERVER_LOST, liveness=oc.UNASKED)
        return _settle(out, at, _Said(change, cache_why, claim_class))
    if cache_mode == "restarted":
        arm = _arm_check(state, config, iter_dir)  # its PID is new: the arm the checks after the bench compare with
        return replace(served, arm=arm)
    return served
