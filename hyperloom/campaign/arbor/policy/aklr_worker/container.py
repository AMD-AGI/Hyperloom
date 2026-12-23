# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Aklr_worker: what the AKLR worker runs in the container: the search for a kernel manifest, the plugin's files, the server's restart, the evidence that a kernel fires, and the bench with its gate.

A part of ``arbor.policy.aklr_worker``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from arbor.policy.aklr_worker.base import (
    _AVG,
    _BASH,
    _CMD_S,
    _CURL,
    _CURL_QUIET_FAIL,
    _DEFAULT_NUM_PROMPTS,
    _DOCKER,
    _EXEC,
    _HEALTH_POLL_S,
    _ITL,
    _KEEP,
    _PERCENT,
    _PORT_KEY,
    _PROBE_MAX_TOKENS,
    _QUICK_CMD_S,
    _REVERT,
    _RM_CMD_S,
    _SERVER_LOG_KEY,
    _TPUT_PER_USER,
    _UTF8,
    _cfg,
    _log,
    _parse_manifest_from_text,
)


def _find_manifest(sd: Path, container: str, output: str) -> list[dict]:
    """The kernel manifest of a discovery: the session folder's file, else the container's, else the agent's words."""
    # Agent writes manifest to /tmp/aklr_native_discovery.json in container
    # or to the session directory (accessible from both host and container)
    manifest: list[dict] = []

    # Try session directory first (most reliable — no quoting issues)
    nfs_manifest = sd / "aklr_native_discovery.json"
    if nfs_manifest.exists():
        try:
            manifest = json.loads(nfs_manifest.read_text()).get("kernels", [])
            _log(f"loaded manifest from NFS: {nfs_manifest}")
        except (json.JSONDecodeError, KeyError):  # a file that is no manifest: the container's is tried next
            pass

    # Fallback: try container /tmp/
    if not manifest:
        raw = subprocess.run(
            [_DOCKER, _EXEC, container, "cat", "/tmp/aklr_native_discovery.json"],
            capture_output=True,
            text=True,
            timeout=_QUICK_CMD_S,
        )
        if raw.returncode == 0 and raw.stdout.strip():
            try:
                manifest = json.loads(raw.stdout).get("kernels", [])
            except json.JSONDecodeError:  # no manifest either: the agent's words are read below
                pass

    if not manifest:
        _log("no manifest from container or NFS — parsing agent output")
        manifest = _parse_manifest_from_text(output)

    return manifest


# ═══════════════════════════════════════════════════════════════════════════
# PLUGIN MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════


def _list_container_dir(container: str, directory: str) -> list[str]:
    r = subprocess.run(
        [_DOCKER, _EXEC, container, _BASH, "-c", f"ls -1 {directory} 2>/dev/null || true"],
        capture_output=True,
        text=True,
        timeout=_QUICK_CMD_S,
    )
    return [f for f in r.stdout.strip().splitlines() if f]


def _find_new_files(
    container: str,
    kernel: dict,
    config: dict | None = None,
) -> list[str]:
    name = kernel["name"].replace("-", "_")
    source_root = (config or {}).get("source_root", "/")
    server_log = _cfg(config or {}, _SERVER_LOG_KEY)
    r = subprocess.run(
        [
            _DOCKER,
            _EXEC,
            container,
            _BASH,
            "-c",
            f"find {source_root} -name '*{name}*' -newer {server_log} -type f 2>/dev/null | head -20",
        ],
        capture_output=True,
        text=True,
        timeout=_QUICK_CMD_S,
    )
    return [f for f in r.stdout.strip().splitlines() if f]


def _verify_plugin_loads(
    container: str,
    plugin_dir: str,
    files: list[str],
) -> tuple[bool, str]:
    for f in files:
        if not f.endswith(".py"):
            continue
        path = f if f.startswith("/") else f"{plugin_dir.rstrip('/')}/{f}"
        r = subprocess.run(
            [
                _DOCKER,
                _EXEC,
                container,
                "python3",
                "-c",
                f"import importlib.util; "
                f"s = importlib.util.spec_from_file_location('t', '{path}'); "
                f"m = importlib.util.module_from_spec(s); "
                f"s.loader.exec_module(m); print('OK')",
            ],
            capture_output=True,
            text=True,
            timeout=_CMD_S,
        )
        if r.returncode != 0 or "OK" not in r.stdout:
            return False, r.stderr.strip()[-500:]
    return True, ""


def _commit_kept_plugin(
    container: str,
    plugin_dir: str,
    files: list[str],
    kernel_name: str,
    config: dict,
) -> bool:
    from arbor.execute.trees import _git

    workspace = config.get("workspace_root", "")
    if not workspace:
        _log("WARNING: no workspace_root — cannot commit kept plugin")
        return False

    added = False
    for f in files:
        path = f if f.startswith("/") else f"{plugin_dir.rstrip('/')}/{f}"
        if not path.startswith(workspace.rstrip("/") + "/"):
            _log(f"WARNING: {path} is outside workspace_root {workspace} — skipping")
            continue
        try:
            _git(container, workspace, "add", "--force", path)
            added = True
        except RuntimeError as e:
            _log(f"WARNING: git add failed for {path}: {e}")

    if not added:
        _log(f"WARNING: no files staged for {kernel_name}")
        return False

    try:
        _git(container, workspace, "commit", "-q", "-m", f"aklr: keep {kernel_name}")
    except RuntimeError as e:
        _log(f"WARNING: commit failed for {kernel_name}: {e}")
        return False
    return True


def _revert_plugins(
    container: str,
    plugin_dir: str,
    files: list[str],
) -> None:
    for f in files:
        path = f if f.startswith("/") else f"{plugin_dir.rstrip('/')}/{f}"
        subprocess.run(
            [_DOCKER, _EXEC, container, "rm", "-f", path],
            capture_output=True,
            text=True,
            timeout=_RM_CMD_S,
        )
        _log(f"removed: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# SERVER MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════


def _restart_server(config: dict, container: str) -> bool:
    port = int(_cfg(config, _PORT_KEY))
    timeout = int(_cfg(config, "server_health_timeout"))
    stop_pattern = _cfg(config, "server_stop_pattern")
    server_log = _cfg(config, _SERVER_LOG_KEY)
    health_path = _cfg(config, "health_path")

    _log("stopping server...")
    subprocess.run(
        [_DOCKER, _EXEC, container, _BASH, "-c", f"pkill -f {stop_pattern} || true"],
        capture_output=True,
        text=True,
        timeout=_CMD_S,
    )
    time.sleep(5)

    # server_start_cmd is the preferred way to specify how to start the server.
    # If not provided, we can't construct one generically — log an error.
    start_cmd = config.get("server_start_cmd", "")
    if not start_cmd:
        _log("WARNING: no server_start_cmd in config — using legacy server_flags")
        flags = config.get("server_flags", "")
        model_path = config.get("model_path", "")
        served = config.get("served_model_name", config.get("model_name", ""))
        launch_module = config.get("server_launch_module", "sglang.launch_server")
        start_cmd = (
            f"python3 -m {launch_module} "
            f"--model-path {model_path} --served-model-name {served} "
            f"--port {port} --host 0.0.0.0 {flags}"
        )

    env = dict(config.get("server_env", {}))
    env_str = " ".join(f"export {k}={v};" for k, v in env.items())
    full_cmd = f"{env_str} {start_cmd} > {server_log} 2>&1"

    _log("starting server...")
    subprocess.run(
        [_DOCKER, _EXEC, "-d", container, _BASH, "-c", full_cmd],
        capture_output=True,
        text=True,
        timeout=_QUICK_CMD_S,
    )

    _log(f"waiting for health (up to {timeout}s)...")
    for i in range(timeout // _HEALTH_POLL_S):
        try:
            h = subprocess.run(
                [_DOCKER, _EXEC, container, _CURL, _CURL_QUIET_FAIL, f"http://localhost:{port}{health_path}"],
                capture_output=True,
                text=True,
                timeout=_CMD_S,
            )
            if h.returncode == 0:
                _log(f"healthy after {i * _HEALTH_POLL_S}s")
                return True
        except subprocess.TimeoutExpired:  # no answer yet: asked again until the timeout
            pass
        time.sleep(_HEALTH_POLL_S)

    _log(f"not healthy after {timeout}s")
    return False


# ═══════════════════════════════════════════════════════════════════════════
# FIRING VERIFICATION
# ═══════════════════════════════════════════════════════════════════════════


def _verify_firing(config: dict, container: str, kernel: dict) -> dict:
    port = int(_cfg(config, _PORT_KEY))
    model = config.get("served_model_name", config.get("model_name", ""))
    inference_path = _cfg(config, "inference_path")
    metrics_path = _cfg(config, "metrics_path")
    server_log = _cfg(config, _SERVER_LOG_KEY)
    kname = kernel["name"].replace("-", "_")
    hook_target = kernel.get("hook_target", "").split(".")[-1]

    _log(f"verifying {kname} fires...")

    offset = _log_size(container, server_log)
    infer = _probe_request(container, port, inference_path, model)
    if infer.returncode != 0:
        return {"fired": False, "error": "inference failed", "inference_ok": False}

    lines = _new_log_lines(container, server_log, offset)
    evidence = _log_evidence(lines, kname, hook_target)

    # CUDA-graph-baked kernels don't log during replay — check startup log
    # for build success as evidence the kernel is captured in the graph.
    if not evidence:
        evidence = _startup_evidence(container, server_log, offset, kname)

    met_ev = _metric_evidence(container, port, metrics_path, kname)

    fired = bool(evidence or met_ev)
    return {
        "fired": fired,
        "inference_ok": True,
        "trace_lines": evidence[-10:],
        "metric_lines": met_ev[:10],
        "n_trace_lines": len(evidence),
        "total_new_lines": len(lines),
    }


def _log_size(container: str, server_log: str) -> int:
    """The server log's size in bytes: read before the probe request, it tells the lines that come after it."""
    # Log offset before inference
    sz = subprocess.run(
        [_DOCKER, _EXEC, container, _BASH, "-c", f"wc -c < {server_log} 2>/dev/null || echo 0"],
        capture_output=True,
        text=True,
        timeout=_CMD_S,
    )
    return int(sz.stdout.strip() or "0")


def _probe_request(container: str, port: int, inference_path: str, model: str) -> subprocess.CompletedProcess:
    """Send the server the one probe request from inside the container; the finished command is the answer."""
    # Send inference request
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Count from 1 to 20."}],
            "max_tokens": _PROBE_MAX_TOKENS,
            "temperature": 0,
        }
    )
    return subprocess.run(
        [
            _DOCKER,
            _EXEC,
            container,
            _CURL,
            _CURL_QUIET_FAIL,
            f"http://localhost:{port}{inference_path}",
            "-H",
            "Content-Type: application/json",
            "-d",
            payload,
            "--max-time",
            "120",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )


def _new_log_lines(container: str, server_log: str, offset: int) -> list[str]:
    """The last hundred of the lines the server's log gained after ``offset``, its size before the request."""
    # Check new log lines (after inference)
    logs = subprocess.run(
        [_DOCKER, _EXEC, container, _BASH, "-c", f"tail -c +{offset + 1} {server_log} 2>/dev/null | tail -100"],
        capture_output=True,
        text=True,
        timeout=_CMD_S,
    )
    return logs.stdout.strip().splitlines() if logs.stdout.strip() else []


def _log_evidence(lines: list[str], kname: str, hook_target: str) -> list[str]:
    """The log lines that show the kernel at work: they name it or its hook target, or a plugin's dispatch."""
    evidence = []
    for line in lines:
        lo = line.lower()
        if kname.lower() in lo or (hook_target and hook_target.lower() in lo):
            evidence.append(line)
        elif ("plugin" in lo or "native" in lo) and ("dispatch" in lo or "hook" in lo or "fire" in lo):
            evidence.append(line)

    return evidence


def _startup_evidence(container: str, server_log: str, offset: int, kname: str) -> list[str]:
    """The startup log's lines that show the kernel built: one captured in a CUDA graph logs nothing at replay."""
    evidence = []
    startup = subprocess.run(
        [
            _DOCKER,
            _EXEC,
            container,
            _BASH,
            "-c",
            f"head -c {offset} {server_log} 2>/dev/null | grep -i '{kname}\\|built.*success\\|dispatch.*mono' | tail -20",
        ],
        capture_output=True,
        text=True,
        timeout=_CMD_S,
    )
    for line in startup.stdout.strip().splitlines() if startup.stdout.strip() else []:
        lo = line.lower()
        if "built" in lo or "dispatch" in lo or "success" in lo or kname.lower() in lo:
            evidence.append(line)

    return evidence


def _metric_evidence(container: str, port: int, metrics_path: str, kname: str) -> list[str]:
    """The lines of the server's metrics page that name the kernel, comments left out; none when it has no page."""
    # Check metrics endpoint
    met = subprocess.run(
        [_DOCKER, _EXEC, container, _CURL, _CURL_QUIET_FAIL, f"http://localhost:{port}{metrics_path}"],
        capture_output=True,
        text=True,
        timeout=_CMD_S,
    )
    met_ev = []
    if met.returncode == 0:
        met_ev = [l for l in met.stdout.splitlines() if kname.lower() in l.lower() and not l.startswith("#")]

    return met_ev


# ═══════════════════════════════════════════════════════════════════════════
# BENCHMARKING
# ═══════════════════════════════════════════════════════════════════════════


def _run_bench(config: dict, container: str, iter_dir: Path) -> dict:
    timeout = config.get("bench_timeout", 4500)
    bench_output = str(iter_dir / "bench_output.json")
    cmd = _bench_command(config, container, bench_output)

    log_path = iter_dir / "bench_run.log"
    try:
        with open(log_path, "w") as logf:
            subprocess.run(cmd, capture_output=False, stdout=logf, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"completed": False, "error": f"timeout after {timeout}s"}
    except OSError as e:
        return {"completed": False, "error": str(e)}

    result = _read_bench_result(Path(bench_output), log_path)
    result.setdefault("completed", result.get("status") == "ok")
    _canonical_bench_keys(result)
    return result


def _bench_command(config: dict, container: str, bench_output: str) -> list[str]:
    """The bench's command in the container, the script with the server's settings in its environment; it says
    the concurrency and the duration the bench runs with."""
    port = config.get("port", 30000)
    model_path = config.get("model_path", "")
    served = config.get("served_model_name", config.get("model_name", ""))
    conc = config.get("concurrency", 8)
    duration = config.get("bench_duration", 900)
    bench_script = config.get("bench_script", "")

    num_prompts = config.get("num_prompts", _DEFAULT_NUM_PROMPTS)
    env_flags = [
        "-e",
        f"PORT={port}",
        "-e",
        f"MODEL_NAME={served}",
        "-e",
        f"MODEL_PATH={model_path}",
        "-e",
        f"CONCURRENCY={conc}",
        "-e",
        f"NUM_PROMPTS={num_prompts}",
        "-e",
        f"DURATION={duration}",
        "-e",
        f"BENCH_OUTPUT={bench_output}",
    ]
    for k, v in config.get("server_env", {}).items():
        env_flags += ["-e", f"{k}={v}"]
    cmd = [_DOCKER, _EXEC] + env_flags + [container, _BASH, bench_script]
    _log(f"bench: conc={conc} duration={duration}s")
    return cmd


def _read_bench_result(out: Path, log_path: Path) -> dict:
    """What the bench wrote to ``out``, waited for up to half a minute; a failed result when it is no JSON, or
    when there is none (then with the end of the bench's log)."""
    for _ in range(6):
        if out.exists():
            break
        time.sleep(5)

    if out.exists():
        try:
            result = json.loads(out.read_text(encoding=_UTF8))
            result.setdefault("status", "ok")
        except json.JSONDecodeError as e:
            result = {"status": "failed", "error": f"bad JSON: {e}"}
    else:
        tail = ""
        if log_path.exists():
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-10:])
        result = {"status": "failed", "error": f"no output\n{tail}"}

    return result


def _canonical_bench_keys(result: dict) -> None:
    """Add to a bench's result the canonical names of its metrics, from the nested form and from the flat one."""
    for key in ("e2e_normalized_interactivity_p90", "e2e_normalized_interactivity_p75", _TPUT_PER_USER, _ITL):
        val = result.get(key)
        if isinstance(val, dict):
            result.update(_extract_agentx_metrics({key: val}))

    # Flat-key format from bench scripts (e.g. bench_agentx.sh aiperf output)
    if "interactivity_p90" not in result:
        _flat = {
            "e2e_norm_intvty_p90": "interactivity_p90",
            "e2e_norm_intvty_p75": "interactivity_p75",
            "e2e_norm_intvty_p50": "interactivity_p50",
            "output_throughput": "output_tok_per_user_avg",
            "p90_tpot_s": "itl_p90",
        }
        for src, dst in _flat.items():
            if src in result and result[src] is not None:
                result[dst] = result[src]


def _extract_agentx_metrics(data: dict) -> dict:
    def _g(d, *keys):
        for k in keys:
            if isinstance(d, dict) and k in d:
                d = d[k]
            else:
                return None
        return d

    return {
        k: v
        for k, v in {
            "interactivity_p90": _g(data, "e2e_normalized_interactivity_p90", _AVG),
            "interactivity_p75": _g(data, "e2e_normalized_interactivity_p75", _AVG),
            "output_tok_per_user_avg": _g(data, _TPUT_PER_USER, _AVG),
            "output_tok_per_user_p50": _g(data, _TPUT_PER_USER, "p50"),
            "itl_avg": _g(data, _ITL, _AVG),
            "itl_p90": _g(data, _ITL, "p90"),
            "itl_p99": _g(data, _ITL, "p99"),
        }.items()
        if v is not None
    }


def _bench_gate(bench: dict, baseline: dict | None, config: dict) -> str:
    if not baseline:
        has_metrics = bench.get("interactivity_p90") or bench.get("output_tok_per_user_avg")
        if not has_metrics:
            bench["gate_reason"] = "no baseline and no readable metrics"
            return _REVERT
        bench["gate_reason"] = "no baseline — first measurement, keeping"
        return _KEEP

    has_metrics = bench.get("interactivity_p90") or bench.get("output_tok_per_user_avg")
    if not has_metrics:
        bench["gate_reason"] = "bench completed but produced no readable metrics"
        return _REVERT

    interact_thr = config.get("aklr_interactivity_threshold", -5.0)
    tput_thr = config.get("aklr_throughput_threshold", -3.0)
    reasons = []

    bl_i = baseline.get("interactivity_p90")
    cur_i = bench.get("interactivity_p90")
    if bl_i and cur_i and bl_i > 0:
        d = (cur_i - bl_i) / bl_i * _PERCENT
        if d < interact_thr:
            reasons.append(f"p90 intvty {d:+.1f}% ({bl_i:.1f}→{cur_i:.1f})")

    bl_t = baseline.get("output_tok_per_user_avg")
    cur_t = bench.get("output_tok_per_user_avg")
    if bl_t and cur_t and bl_t > 0:
        d = (cur_t - bl_t) / bl_t * _PERCENT
        if d < tput_thr:
            reasons.append(f"throughput {d:+.1f}% ({bl_t:.1f}→{cur_t:.1f})")

    if reasons:
        bench["gate_reason"] = "; ".join(reasons)
        return _REVERT
    bench["gate_reason"] = "no regression"
    return _KEEP


def _extract_bench_baseline(bench: dict) -> dict:
    return {
        k: bench[k]
        for k in (
            "interactivity_p90",
            "interactivity_p75",
            "output_tok_per_user_avg",
            "output_tok_per_user_p50",
            "itl_avg",
            "itl_p90",
            "itl_p99",
        )
        if k in bench
    }
