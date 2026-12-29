# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run validator scripts inside a Docker container and read their JSON output.

The pack's validator defines what to measure. This module is the generic mechanism:
docker exec → run script → read JSON. No config globals, no domain knowledge.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from arbor import secret_env

#: How an error from a correctness check that could not judge begins: the gate's marker for no evidence about the change
#: (arbor/measure/gate.py), which a pack's script also writes itself (an eval dataset it cannot load).
INCONCLUSIVE = "correctness inconclusive"
#: A result's status when the bench or the check gave no reading.
FAILED = "failed"
#: A bench's bound in seconds when the config names none (``bench_timeout``).
BENCH_TIMEOUT_S = 600


def _docker_exec(
    container: str,
    script: str,
    env: dict[str, str],
    timeout: int,
    inherit=(),
) -> subprocess.CompletedProcess:
    """``script`` with ``env``, in the container (or on this host). ``inherit``: variables passed by name, whose value
    the script takes from Arbor's own environment and no command line carries (arbor/secret_env.py)."""
    from arbor.execute.workspace import HOST

    if container == HOST:
        # A host workspace: the script runs here, with the same variables. Of Arbor's own environment it gets all
        # but what names a credential (arbor/secret_env.py ``host_drops``): a container gets only what is named.
        return subprocess.run(
            ["bash", script],
            env={**secret_env.host_environ(inherit), **env},
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    env_args = []
    for k, v in env.items():
        env_args += ["-e", f"{k}={v}"]
    return subprocess.run(
        ["docker", "exec"] + env_args + secret_env.docker_flags(inherit) + [container, "bash", script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _read_output(path: Path, container: str, container_path: str) -> tuple[bool, str]:
    """Read JSON from host path, falling back to docker cp if not bind-mounted."""
    from arbor.execute.workspace import HOST

    if path.exists():
        return True, path.read_text()
    if container == HOST:
        return False, ""
    try:
        r = subprocess.run(
            ["docker", "cp", f"{container}:{container_path}", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode == 0 and path.exists():
            return True, path.read_text()
    except (OSError, subprocess.SubprocessError, ValueError):
        pass  # no docker, a copy that ran out of time, a file that does not read: the output is not there
    return False, ""


def _live_flags(config: dict) -> str:
    """Return the effective server_flags: workspace arbor/config.json wins.

    THE ASYMMETRY THIS FIXES.
    ``workspace.py`` seeds arbor/config.json with BOTH ``server_env`` and
    ``server_flags``, and the packs tell the agent that file is how you change
    the operating point. But only the env half was ever merged: ``_live_env``
    below applies "workspace values win", while ``_start_server`` read
    ``config["server_flags"]`` straight off the STATIC campaign config. So an
    agent editing server_env changed the server, and an agent editing
    server_flags changed nothing — silently, with the file on disk showing the
    edit it believed had landed.

    The symptom: a KEEP booked for landing a flag such as ``--profiler-config``
    while /proc/<pid>/cmdline holds no such flag and the workspace config holds
    the correct string.

    The consequence is larger than one KEEP: every flag-valued lever was
    unreachable. That includes ``--max-cudagraph-capture-size``, which is the
    named fix for graph eviction at the capture ceiling. A campaign cannot land
    a flag fix through a path that
    discards flags.
    """
    from arbor.execute.workspace import read_workspace_config

    static = str(config.get("server_flags", "") or "")
    container = config.get("docker_container", "")
    workspace = config.get("workspace_root", "")
    if container and workspace:
        ws_cfg = read_workspace_config(container, workspace)
        ws_flags = ws_cfg.get("server_flags")
        # An ABSENT key means "no opinion" and keeps the static flags. An
        # explicit empty string means the agent deliberately cleared them, and
        # is honoured — the same distinction read_workspace_config already
        # makes for env.
        if ws_flags is not None:
            return str(ws_flags)
    return static


def _live_env(config: dict) -> dict[str, str]:
    """Return the effective server_env: static config merged with workspace arbor/config.json.

    KernelForge pattern: arbor/config.json lives inside workspace_root and is
    git-tracked alongside source patches. Whatever Claude last committed there
    is what the server actually runs with — both are rolled back together on REVERT.
    Static config values are the baseline; workspace values override them.

    A redacted value (``{"sha256": ...}``, arbor/secret_env.py) is not here: no command line carries it, and the
    process takes it from Arbor's environment.
    """
    from arbor.execute.workspace import read_workspace_config

    static = secret_env.plain(config.get("server_env", {}))
    container = config.get("docker_container", "")
    workspace = config.get("workspace_root", "")
    if container and workspace:
        ws_cfg = read_workspace_config(container, workspace)
        ws_raw = ws_cfg.get("server_env", {}) or {}
        for k in secret_env.names(ws_raw):
            static.pop(k, None)
        static.update(secret_env.plain(ws_raw))  # workspace values win
    return static


#: The variables a pack's bench reads its operating point from.
POINT_VARS = ("ISL", "OSL", "CONCURRENCY", "NUM_PROMPTS")
#: What a bench is told where neither the config nor the server's env says: the iteration's own defaults. A bench
#: script has its own default for the lengths, so none is given here.
POINT_DEFAULTS = {"CONCURRENCY": 14, "NUM_PROMPTS": 640}


def point_env(config: dict, server_env: dict | None = None) -> dict[str, str]:
    """The operating point every bench of a campaign is told, by one rule: the config's own keys (``concurrency``,
    ``num_prompts``, ``isl``, ``osl``) where it states them, and the server's env over them.

    An iteration's bench (arbor/policy/claude_loop/ ``_bench_env``) and the bench of an A/B's arm or of a round
    end's reading (``run_bench``) both take it. They did not: the A/B's set the lengths and the concurrency from
    the config's top-level keys AFTER the server's env, with defaults of its own (1024, 1024, 64), so a campaign
    that states its point in ``server_env``, as the shipped templates do, had its iterations at one input length
    and its A/Bs at 1024. A round end's reading taken that way was averaged into the bar, which nothing could
    then reach."""
    out = {var: str(config.get(var.lower(), default)) for var, default in POINT_DEFAULTS.items()}
    for key in ("isl", "osl"):
        if config.get(key) is not None:
            out[key.upper()] = str(config[key])
    for var in POINT_VARS:
        if (server_env or {}).get(var) is not None:
            out[var] = str(server_env[var])
    return out


def read_result(raw) -> dict:
    """A bench's JSON as Arbor reads it, wherever it is read (``run_bench``, an iteration's ``bench_output.json``, the
    root baseline, the gate pipeline's reader). A bench says how it ended in ``status``; one that writes none:

    - with a non-empty ``error``: ``failed``, with that error as the reason. Read as ``ok``, an errored bench with any
      positive metric was a reading, booked as a gain by the gate and the A/B alike;
    - otherwise ``ok``, as before.

    A JSON that is not an object holds no reading: ``failed``. A ``status`` the bench wrote is kept as it is."""
    if not isinstance(raw, dict):
        return {"status": FAILED, "error": f"the bench's JSON is not an object ({type(raw).__name__})"}
    if "status" not in raw:
        raw["status"] = FAILED if raw.get("error") else "ok"
    return raw


def _campaign_only(config: dict, *keys: str) -> dict[str, str]:
    """``keys`` as the CAMPAIGN's ``server_env`` gives them, for settings the workspace must not move.

    ``_live_env`` lets the workspace win, which is right for what a change is allowed to tune and
    wrong for what decides whether the change is measured at all.
    """
    env = secret_env.plain(config.get("server_env", {}) or {})
    return {k: str(env[k]) for k in keys if env.get(k) not in (None, "")}


def _gpu_ids_env(config: dict) -> str:
    """The campaign's cards as the cards' own numbers, comma-joined; ``""`` when they cannot be mapped.

    ``gpu_ids`` may be a list, and a host may lease process-relative numbers under device masks
    (``watch.physical_gpu_ids``). ``str()`` of a list reaches the bench as ``"[0, 1]"``, which the
    sampler cannot parse; process-relative numbers read as the cards' own would sample another
    lease's cards. Either way the reading would be of the wrong thing, so an unmappable lease
    gives nothing and the bench samples no card rather than the wrong one.
    """
    raw = config.get("gpu_ids")
    if raw in (None, ""):
        return ""
    from arbor.execute import watch

    try:
        ids = watch.campaign_cards(raw)
    except (TypeError, ValueError):
        return ""  # unreadable is unmappable: sample no card rather than the wrong one
    return ",".join(str(i) for i in ids) if ids else ""


def run_bench(
    config: dict,
    session_dir: str | Path,
    extra_env: dict[str, str] | None = None,
) -> dict:
    """Run the pack's bench script. Returns the JSON it writes. The operating point is the one an iteration's
    bench is told (``point_env``)."""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    out = session_dir / "bench_output.json"

    container = config.get("docker_container") or ""
    script = config.get("bench_script") or ""
    if not container or not script:
        return {"status": FAILED, "error": "config missing docker_container or bench_script"}
    timeout = int(config.get("bench_timeout", BENCH_TIMEOUT_S))

    live = _live_env(config)
    env = {
        **live,
        "PORT": str(config.get("port", 8888)),
        "MODEL_PATH": config.get("model_path", ""),
        "MODEL_NAME": config.get("model_name", ""),
        **point_env(config, live),
        "BENCH_OUTPUT": str(out),
        "BENCH_SERVING": config.get("bench_serving_script", ""),
        # The campaign's cards. A bench that measures the node rather than the campaign (power,
        # say) must select them: amd-smi and rocm-smi list every card whatever the visibility
        # masks, so a campaign on one card of eight would otherwise average in seven idle ones.
        "GPU_IDS": _gpu_ids_env(config),
        # Whether the cards are measured at all, and how often, is the CAMPAIGN's to say -- after
        # `_live_env`, where the workspace wins. The workspace is the agent's: a change that set
        # POWER_SAMPLE to 0 there would get a bench with no reading, so the power guard it broke
        # would go unchecked and its KEEP would stand. That is the one thing the guard is for.
        # `run_correctness` keeps EVAL_KEYS out of the agent's hands the same way.
        **_campaign_only(config, "POWER_SAMPLE", "POWER_INTERVAL"),
        **(extra_env or {}),
    }

    # The layout the bench divides by is the live config's (the workspace wins, above), which the agent edits: one the
    # served launch does not make is not run (arbor/measure/scope.py), here for an A/B's arms and a round's benches as
    # for an iteration's.
    from arbor.measure import scope as _scope

    # A campaign whose own config is off (refused at a start, arbor/master/) gets no bench here either.
    own_off = _scope.own_config_off(config)
    off = own_off or _scope.layout_mismatch(env, _scope.served_layout(config, _scope.effective_in(session_dir)))
    if off:
        return {
            "status": FAILED,
            "cause": "bench_divisor",
            "layout": off,
            "error": _scope.layout_said(off, own=bool(own_off)),
        }

    try:
        r = _docker_exec(container, script, env, timeout, secret_env.config_names(config))
    except subprocess.TimeoutExpired:
        return {"status": FAILED, "error": "bench script timed out"}
    except FileNotFoundError:
        return {"status": FAILED, "error": "docker not found on PATH"}
    if r.returncode != 0:
        return {"status": FAILED, "error": _said(r)}

    ok, text = _read_output(out, container, str(out))
    if not ok:
        return {"status": FAILED, "error": "bench script did not write output"}
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        return {"status": FAILED, "error": f"invalid JSON: {e}"}

    return read_result(raw)


#: How much of a failed bench's stdout its row keeps beside its stderr (the end, where a tool says why it stopped).
STDOUT_TAIL = 6000


def _said(r) -> str:
    """What a bench script that failed said: its stderr, and the end of its stdout when that says anything too. A bench
    that writes its progress to stderr (``set -x``, a package install) leaves the failing tool's own words in stdout;
    with stderr alone, the row never said why the bench failed."""
    err, out = (r.stderr or "").strip(), (r.stdout or "").strip()
    if err and out:
        return f"{err}\n--- stdout (its end) ---\n{out[-STDOUT_TAIL:]}"
    return r.stderr if err else r.stdout


def correctness_seconds(config: dict, cap: float | None = None) -> int:
    """How long ``run_correctness`` lets the check run: the pack's ``bench_timeout``, or ``cap`` when it is less. The
    heartbeat's correctness phase is bounded by it too (arbor/component.py ``phase``)."""
    timeout = int(config.get("bench_timeout", BENCH_TIMEOUT_S))
    return max(1, int(cap)) if cap is not None and cap < timeout else timeout


def run_correctness(
    config: dict,
    session_dir: str | Path,
    extra_env: dict[str, str] | None = None,
    cap: float | None = None,
) -> dict:
    """Run the pack's correctness script. Returns {passed, score}.

    ``cap`` (seconds) bounds it below the pack's ``bench_timeout``: component mode's
    phase cap or the time left before the host's deadline. A run that cap cuts off says
    ``capped``, so the caller books nothing instead of a failed check.

    A pack's script always exits 0 and writes its verdict, a wrong answer included. So a check that could not run, exited
    non-zero, wrote nothing, wrote no JSON or ran out of time says nothing about the change: its error starts with
    ``INCONCLUSIVE``, which the gate reads as no evidence (and, after a server it saw healthy, asks that server for one
    token before it blames the harness).
    """
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    out = session_dir / "correctness_output.json"

    container = config.get("docker_container") or ""
    script = config.get("correctness_script") or ""
    if not container or not script:
        return {
            "passed": False,
            "score": 0.0,
            "error": f"{INCONCLUSIVE}: the config names no docker_container or correctness_script",
        }
    timeout = correctness_seconds(config, cap)
    capped = cap is not None and cap < int(config.get("bench_timeout", BENCH_TIMEOUT_S))

    # The pack's eval size and floor (GSM8K_LIMIT, GSM8K_MIN) are campaign settings
    # and were dropped here, so the script ran its own defaults whatever the config
    # said. Read from the campaign config, never the workspace: the agent does not
    # get to move its own floor.
    from arbor.measure.accuracy import EVAL_KEYS

    static_env = config.get("server_env") or {}
    env = {
        "PORT": str(config.get("port", 8888)),
        "MODEL_PATH": config.get("model_path", ""),
        "MODEL_NAME": config.get("model_name", ""),
        "CORRECTNESS_OUTPUT": str(out),
        **{k: str(static_env[k]) for k in EVAL_KEYS if k in static_env},
        **(extra_env or {}),
    }

    try:
        r = _docker_exec(container, script, env, timeout, secret_env.config_names(config))
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "score": 0.0,
            "error": f"{INCONCLUSIVE}: the correctness script timed out after {timeout} s",
            **({"capped": timeout} if capped else {}),
        }
    except FileNotFoundError:
        return {"passed": False, "score": 0.0, "error": f"{INCONCLUSIVE}: docker not found on PATH"}
    if r.returncode != 0:
        said = (r.stderr or r.stdout or "").strip()[-400:]
        return {
            "passed": False,
            "score": 0.0,
            "error": f"{INCONCLUSIVE}: the correctness script exited {r.returncode}: {said}",
        }

    ok, text = _read_output(out, container, str(out))
    if not ok:
        return {"passed": False, "score": 0.0, "error": f"{INCONCLUSIVE}: the correctness script wrote no output"}
    try:
        result = json.loads(text)
    except json.JSONDecodeError as e:
        return {"passed": False, "score": 0.0, "error": f"{INCONCLUSIVE}: the correctness output is not JSON: {e}"}

    result.setdefault("passed", False)
    result.setdefault("score", 0.0)
    return result
