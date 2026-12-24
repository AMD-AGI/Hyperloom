# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the server started again around a measurement: the cold cache, the checks after a bench, the switches.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from arbor import component, frameworks
from arbor import outcome as oc

from arbor.policy.claude_loop.values import (
    _ARM_UNKNOWN,
    _BASH,
    _CODE_CURL_S,
    _DEFAULT_PORT,
    _GRACEFUL_STOP_S,
    _HALF_MINUTE_S,
    _METRICS_CURL_S,
    _NODE_BUSY,
    _SERVER,
    _STUCK,
    _SWITCHES_FAIL,
    _VRAM_FREE_S,
)
from arbor.policy.claude_loop.shapes import _Pass, _Work
from arbor.policy.claude_loop.bounds import _bound_says, _cut_by
from arbor.policy.claude_loop.server import (
    _arm_check,
    _curl,
    _lease_held_after_stop,
    _server_log_tail,
    _start_server,
    _starting,
    _stop_server,
    _stuck,
    _wait_healthy,
)


def _switch_jit_files(container: str, found: dict, cfg: dict) -> set[str]:
    """The files in the JIT caches of the tree served with its switches on: the caches' roots are read from the
    live env of ``cfg`` with the switches (``found``) set over it, and listed in the container."""
    from arbor.execute.bench import _live_env
    from arbor.execute.workspace import run_in
    from arbor.measure import switches as _switches

    roots = _switches.jit_roots({**_live_env(cfg), **found})
    r = run_in(container, [_BASH, "-c", _switches.jit_command(roots)], capture_output=True, text=True, timeout=300)
    return {line for line in r.stdout.splitlines() if line.strip()}


def _switches_landed(
    at: _Pass, work: _Work, git_diff: str, pair: tuple[dict, dict] | None
) -> tuple[dict, list, dict, dict]:
    """What the change lands (``switches.landed``), read against the arm's settings and the campaign's launch env:
    ``(found, refusals, settings, launch_env)``. A switch the turn declared on by default is said."""
    from arbor.measure import knobs
    from arbor.execute.workspace import run_in
    from arbor.measure import switches as _switches

    config, container = at.config, at.container
    workspace, agent_output = work.workspace, work.agent_output

    settings = pair[1] if pair else knobs.settings(config, None)
    launch_env = {k: str(v) for k, v in (config.get("server_env") or {}).items()}

    # The tree before the change, and the other editable packages (AITER reads its own variables).
    existed = _switches.existed_in(
        run_in, container, workspace, [p.get("path") for p in (config.get("editable_packages") or [])]
    )
    on_by_default = _switches.declared_default_on(agent_output) & _switches.env_reads(git_diff)
    if on_by_default:
        print(
            f"[arbor] S4: {', '.join(sorted(on_by_default))} declared DEFAULT_ON: unset runs the "
            f"new path, which the arm served",
            file=sys.stderr,
            flush=True,
        )
    found, refusals = _switches.landed(agent_output, git_diff, settings, launch_env, existed)
    return found, refusals, settings, launch_env


def _switches_served(at: _Pass, iter_dir: Path, found: dict) -> tuple[dict, str | None]:
    """Serve the tree with its switches on and check it there (``switches.check``): the check's record, and the
    bound that cuts the server's wait, read before the check (None where there is none)."""
    from arbor.execute.bench import run_correctness
    from arbor.measure import accuracy as _accuracy
    from arbor.measure import switches as _switches

    state, config, container = at.state, at.config, at.container
    print(
        f"[arbor] S4: serving {', '.join(f'{k}={v}' for k, v in sorted(found.items()))} "
        f"for the accuracy check, the JIT caches and the dispatch log",
        file=sys.stderr,
        flush=True,
    )
    cut = component.bound_name(config, _SERVER)

    def start(cfg, env):
        _starting("switches")
        return _start_server(cfg, extra_env=env)

    rec = _switches.check(
        config,
        iter_dir,
        found,
        _switches.Rule(
            gsm8k=_accuracy.gsm8k_workload(config, state.policy)[0], tolerance=state.policy.accuracy_tolerance
        ),
        _switches.Harness(
            start=start,
            healthy=_wait_healthy,
            stop=lambda cfg: _stop_server(cfg, container, cfg.get("gpu_ids")),
            run=run_correctness,
            jit_files=lambda cfg: _switch_jit_files(container, found, cfg),
            read_log=lambda cfg: _server_log_tail(cfg, container, 200_000),
        ),
    )
    return rec, cut


def _switches_unmeasured(config: dict, container: str, cut: str | None) -> tuple[str, str] | None:
    """Why a tree that did not come up with its switches on was not measured, where the reason is not the change's:
    ``(symptom, why)``, or None where it is the change's."""
    # The server did not come up. The same two readings as at the iteration's own start, before it is the
    # change's: cards another process holds (ours is stopped), and a wait the deadline cut short.
    unmeasured = None
    held = _lease_held_after_stop(config, container, config.get("gpu_ids"))
    stuck = _stuck(config, container, held) if held else None
    if stuck:
        unmeasured = (oc.SERVER_STUCK, stuck)
    elif held:
        unmeasured = (oc.NODE_BUSY, f"the tree could not be served with its switches on, its cards held: {held}")
    elif cut:
        unmeasured = (_cut_by(cut), f"{_bound_says(cut)} cut the wait for the tree served with its switches on")
    return unmeasured


def _check_switches(
    at: _Pass, work: _Work, git_diff: str, pair: tuple[dict, dict] | None
) -> tuple[str, tuple[str, str] | None]:
    """S4 in the harness, at a KEEP (arbor/measure/switches.py): ``(refusal, unmeasured)``. ``refusal``: "" when
    the KEEP stands, else why it is a REVERT. ``unmeasured``: ``(symptom, why)`` when the tree could not be served
    with its switches on for a reason that is not the change's, as at the server's own start: another process holds
    the cards, or the deadline cut the wait. The record goes to iter_N/switches/, the row, and, while the KEEP stands,
    ``<session>/switches.json``."""
    from arbor.measure import switches as _switches

    iter_dir = work.iter_dir
    found, refusals, settings, launch_env = _switches_landed(at, work, git_diff, pair)
    if not found and not refusals:
        return "", None
    unmeasured = None
    refusals += _switches.default_on(found, settings, launch_env, _switches.code_defaults(git_diff))
    if refusals:
        rec = {"switches": found, "verdict": _SWITCHES_FAIL, "reasons": refusals}
        _switches.save(iter_dir, rec)
    else:
        rec, cut = _switches_served(at, iter_dir, found)
        if rec.get("served") is False:
            unmeasured = _switches_unmeasured(at.config, at.container, cut)
            if unmeasured:
                rec.update(verdict="not_run", reasons=[unmeasured[1]])
                _switches.save(iter_dir, rec)
    at.state.iteration_notes["switches"] = _switches.brief(rec)
    print(
        f"[arbor] S4: {rec['verdict']} — {'; '.join(rec.get('reasons') or []) or 'every check passed'}",
        file=sys.stderr,
        flush=True,
    )
    if unmeasured:
        return "", unmeasured
    if rec["verdict"] == _SWITCHES_FAIL:
        return "; ".join(rec["reasons"]), None
    try:
        _switches.remember(at.session_dir_p, at.iteration, rec)
    except OSError as e:  # bookkeeping: the verdict stands
        print(f"[arbor] WARNING: switches.json not written: {e}", file=sys.stderr, flush=True)
    return "", None


def _relaunch_own_server(config: dict) -> bool | str:
    """Component mode: stop the server Arbor runs, boot the same tree again, wait for health.

    The short-prompt check's second process (arbor/measure/short_prompts.py), within the
    server phase's cap and the deadline. False when the old one would not stop or the new
    one does not come up in that time. Why not, as text, when the first server still answers
    after the stop: the stop reaches only a server whose PID file Arbor wrote, and one the
    agent started, or any in a named container, has none. It keeps the port, a second launch
    cannot take it, and the health wait would be the first server's answer: the check would
    ask the same process twice. No boot is spent then, and the check gives no verdict.
    """
    from arbor.execute import preflight

    pid_file = component.server_paths(component.session_root(config))[0]
    if preflight.stop_own_server(pid_file).get("status") == "running":
        return False
    if _answers(config):
        return (
            "no second process: the first server still answers after the stop (no PID file of Arbor's names "
            "it), so a second launch could not take its port"
        )
    cap = component.phase_seconds(config, _SERVER)
    if cap is not None and cap <= 0:
        return False
    wait = int(cap if cap is not None else component.server_boot_s(config))
    component.phase(_SERVER, wait)
    _starting("relaunch")
    if not _start_server(config):
        return False
    return _wait_healthy(config, timeout=wait)


def _answers(config: dict) -> bool:
    """Whether a server answers the health check at the served port now: one ask, no wait."""
    port = config.get("port", 8888)
    try:
        r = _curl(
            config, ["-sf", f"http://localhost:{port}{frameworks.get(config).health_path}"], 5, capture_output=True
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return r.returncode == 0


#: How long the cold-cache step retries a flush the server refuses while requests are still running (SGLang's 400).
FLUSH_WAIT_S = _HALF_MINUTE_S


def _flush_cache(config: dict) -> bool:
    """POST the framework's cache-flush endpoint on Arbor's server; True when it answered 2xx."""
    path = frameworks.get(config).flush_cache_path
    if not path:
        return False
    port = config.get("port", _DEFAULT_PORT)
    deadline = time.time() + FLUSH_WAIT_S
    while True:
        try:
            r = _curl(
                config,
                ["-s", "-o", "/dev/null", "-w", "%{http_code}", "-X", "POST", f"http://localhost:{port}{path}"],
                _CODE_CURL_S,
                capture_output=True,
                text=True,
            )
            code = r.stdout.strip()
        except (subprocess.TimeoutExpired, OSError):
            code = ""
        if code.startswith("2"):
            return True
        if code != "400" or time.time() >= deadline:  # no such endpoint, or still refused at the end
            return False
        time.sleep(2)


#: Before the bench, a server that has taken fewer prompt tokens than this since it booted (its own counter) is left as
#: it is: a few probes leave nothing the measured replay would find in its prefix cache, and a restart where no flush
#: endpoint answers costs a whole boot. The config's ``bench_cache_fresh_tokens`` sets it.
FRESH_PROMPT_TOKENS = 65_536


def _served_prompt_tokens(config: dict) -> float | None:
    """The prompt tokens the server has taken since it booted: the framework's counter on ``/metrics``, summed over its
    label sets. None when the framework has no such counter, or it cannot be read (no metrics served, no answer)."""
    name = frameworks.get(config).prompt_tokens_metric
    if not name:
        return None
    port = config.get("port", _DEFAULT_PORT)
    try:
        r = _curl(
            config,
            ["-s", "-f", "--max-time", "10", f"http://localhost:{port}/metrics"],
            _METRICS_CURL_S,
            capture_output=True,
            text=True,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        return None
    total, seen = 0.0, False
    for line in r.stdout.splitlines():
        if line.startswith(name) and line[len(name) : len(name) + 1] in ("{", " "):
            try:
                total += float(line.rsplit(None, 1)[-1])
                seen = True
            except ValueError:
                continue
    return total if seen else None


def _cold_cache(config: dict, container: str, gpu_ids) -> tuple[str, str]:
    """Before the measured replay: the server's prefix cache emptied, so the bench measures what a fresh server does
    (a host's gate boots one for each test), not what the agent's probes on this server left warm. A server that has
    taken fewer than ``FRESH_PROMPT_TOKENS`` prompt tokens since it booted is left as it is; else a flush where the
    framework has one, else a restart of the same tree, under the server phase. ``(mode, why)``: ``fresh``,
    ``flushed``, ``restarted``, or ``warm`` (the config's ``bench_cache: warm`` keeps the server as the server turn
    left it). A counter that cannot be read counts as a server that served: the cache is emptied.

    A restart that brings no server back reads what S4's serve reads, with ours stopped: ``node_busy`` when another
    process holds the cards, ``deadline`` or ``handoff`` when that bound of the host's cut the wait, else ``lost``."""
    if str(config.get("bench_cache") or "cold").lower() == "warm":
        return "warm", "bench_cache: warm"
    served = _served_prompt_tokens(config)
    limit = int(config.get("bench_cache_fresh_tokens") or FRESH_PROMPT_TOKENS)
    if served is not None and served < limit:
        return "fresh", f"the server has taken {served:.0f} prompt tokens since it booted, fewer than {limit}"
    if _flush_cache(config):
        return "flushed", f"POST {frameworks.get(config).flush_cache_path}"
    cut = component.bound_name(config, _SERVER)
    held = ""
    if component.server_on_host(config):
        ok = _relaunch_own_server(config)  # marks the server phase itself
    else:
        cap = component.phase_seconds(config, _SERVER)
        wait = int(cap if cap is not None else component.server_boot_s(config))
        component.phase(_SERVER, wait)
        _stop_server(config, container, gpu_ids, graceful_wait=_GRACEFUL_STOP_S, vram_check_timeout=_VRAM_FREE_S)
        held = _lease_held_after_stop(config, container, gpu_ids)
        _starting("cold_bench")
        ok = not held and bool(_start_server(config)) and _wait_healthy(config, timeout=wait)
    if ok:
        return "restarted", "no cache-flush endpoint answered, so the same tree was started again"
    if not held:
        _stop_server(config, container, gpu_ids)
        held = _lease_held_after_stop(config, container, gpu_ids)
    stuck = _stuck(config, container, held) if held else None
    if stuck:
        return _STUCK, stuck
    if held:
        return _NODE_BUSY, (
            f"the server could not be started again for a cold cache: {held} (another process, not this change)"
        )
    if cut:
        return cut, f"{_bound_says(cut)} cut the wait for the server started again for a cold cache"
    return "lost", "the server did not come back after a restart for a cold cache"


#: How long Step 5c waits for the server to answer before it counts it gone.
AFTER_BENCH_HEALTH_S = _HALF_MINUTE_S


def _after_bench(state, config: dict, container: str, iter_dir, arm: dict | None) -> tuple[dict | None, bool, str]:
    """After a bench that measured something: the server the checks after it need, and whether it is the arm.

    - **The arm, if the bench turn restarted the server** (its PID is not the one read after the server turn): read
      again. A server that was the arm before the bench and is not now measured something else (its agent may have
      changed a flag to get it up): NOT MEASURED, whatever the arm-check mode. Not read with ``arm_check: off``.
    - **A server that is gone** (crashed, or stopped by a turn): relaunched from the live config, as the short-prompt
      check relaunches it, so correctness does not fail for want of a server and book the change as broken. One that
      does not come back: NOT MEASURED.

    ``(arm, relaunched, why)``: the arm read to keep, whether the harness relaunched the server, and the NOT MEASURED
    reason or "".
    """
    after = arm
    if arm is not None:
        read = _arm_check(state, config, iter_dir, prior=None)
        if (
            read
            and read.get("status") != _ARM_UNKNOWN
            and read.get("pid")
            and arm.get("pid")
            and read["pid"] != arm["pid"]
        ):
            print(
                f"[arbor] The bench turn restarted the server (pid {arm['pid']} -> {read['pid']})",
                file=sys.stderr,
                flush=True,
            )
            if arm.get("status") == "ok" and read.get("status") == "mismatch":
                return (
                    read,
                    False,
                    (
                        f"the bench turn restarted the server, and the restarted server is not the arm "
                        f"the bench was to measure: {read.get('reason', '')}"[:600]
                    ),
                )
        if read and read.get("status") != _ARM_UNKNOWN:
            after = read
    _starting("after_bench")
    if _wait_healthy(config, timeout=AFTER_BENCH_HEALTH_S):
        return after, False, ""
    print(
        "[arbor] The server is gone after the bench: relaunching it from the live config for the checks after it",
        file=sys.stderr,
        flush=True,
    )
    if component.server_on_host(config):
        back = _relaunch_own_server(config)
    else:
        _stop_server(config, container, config.get("gpu_ids"))
        wait = component.server_boot_s(config)
        component.phase(_SERVER, wait)  # the heartbeat's: a server start, with its bound
        _starting("after_bench")
        back = bool(_start_server(config)) and _wait_healthy(config, timeout=wait)
    if not back:
        return after, True, "the server was gone after the bench and did not come back for the checks after it"
    return after, True, ""
