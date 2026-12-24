# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Aklr_worker: the AKLR worker's constants, its log line, its config reader, and the state it keeps between iterations: the kernel queue and the errors.

A part of ``arbor.policy.aklr_worker``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path


#: Ten seconds: two bounds below are each that long, and nothing else joins them.
_TEN_S = 10
#: The wait between two looks at the server's health.
_HEALTH_POLL_S = _TEN_S
#: The bound of the command that removes a file in the container.
_RM_CMD_S = _TEN_S
#: A hundred: three settings below are each that number, and nothing else joins them.
_HUNDRED = 100
_PERCENT = _HUNDRED
#: The most tokens the one probe request may answer with.
_PROBE_MAX_TOKENS = _HUNDRED
#: The prompts a bench sends when the config names no number.
_DEFAULT_NUM_PROMPTS = _HUNDRED
#: A quick command's bound in seconds: git, a cat, a listing, the server's start.
_QUICK_CMD_S = 30
#: A command's bound in the container, in seconds.
_CMD_S = 60
_UTF8 = "utf-8"
_DOCKER = "docker"
_EXEC = "exec"
_BASH = "bash"
_CURL = "curl"
_CURL_QUIET_FAIL = "-sf"
_QUEUED = "queued"
_ACTIVE = "active"
_PORT_KEY = "port"
_SERVER_LOG_KEY = "server_log"
_REVERT = "REVERT"
_KEEP = "KEEP"
_NOT_GIVEN = "N/A"
_TPUT_PER_USER = "output_token_throughput_per_user"
_ITL = "inter_token_latency"
_AVG = "avg"


def _log(msg: str) -> None:
    print(f"[arbor] aklr_native: {msg}", flush=True)


def _cfg(config: dict, key: str, default: str = "") -> str:
    """Get a config value with sensible defaults."""
    DEFAULTS = {
        "port": "30000",
        "server_stop_pattern": "launch_server",
        "server_log": "/tmp/server.log",
        "health_path": "/health",
        "inference_path": "/v1/chat/completions",
        "models_path": "/v1/models",
        "metrics_path": "/metrics",
        "max_attempts": "3",
        "bench_timeout": "4500",
        "concurrency": "8",
        "bench_duration": "900",
        "server_health_timeout": "1200",
    }
    val = config.get(key)
    if val is not None:
        return str(val)
    return DEFAULTS.get(key, default)


# ═══════════════════════════════════════════════════════════════════════════
# STATE MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════


def _state_dir(session_dir: str) -> Path:
    p = Path(session_dir) / "aklr_native"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_state(session_dir: str) -> dict | None:
    path = _state_dir(session_dir) / "state.json"
    if path.exists():
        return json.loads(path.read_text(encoding=_UTF8))
    return None


def _save_state(session_dir: str, state: dict) -> None:
    path = _state_dir(session_dir) / "state.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str) + "\n", encoding=_UTF8)
    os.replace(tmp, path)


def _active_kernel(state: dict, max_attempts: int) -> dict | None:
    """Pick the kernel to work on this iteration.

    Priority:
    1. A kernel with status "active" — still being worked on (prior attempt
       reverted but hasn't exhausted max_attempts yet)
    2. The next "queued" kernel in manifest order

    A kernel stays "active" across iterations until it either KEEPs or hits
    max_attempts, at which point it becomes "abandoned" and we move on.
    """
    # First: continue working on an active kernel (prior revert, retry).
    # "running" means the process crashed mid-iteration — treat it as active.
    for k in state.get("manifest", []):
        if k["status"] in (_ACTIVE, "running"):
            if k.get("attempt", 0) >= max_attempts:
                k["status"] = "abandoned"
                k["error"] = f"exhausted {max_attempts} attempts"
                state["kernels_reverted"] += 1
                _log(f"abandoning {k['name']} after {max_attempts} attempts")
                continue
            return k

    # Second: pick the next queued kernel
    for k in state.get("manifest", []):
        if k["status"] == _QUEUED:
            k["status"] = _ACTIVE
            k["attempt"] = 0
            k["attempts_history"] = []
            return k

    return None


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _error(iteration: int, msg: str, session_dir: str = "") -> dict:
    _log(f"ERROR: {msg}")
    if session_dir:
        (Path(session_dir) / "STOP").write_text(
            f"aklr error: {msg}\n",
            encoding=_UTF8,
        )
    return {"iteration": iteration, "decision": "STOPPED", "metric": None, "change": msg}


def _find_kernel_catalog(config: dict, arbor_root: str = "") -> str:
    for candidate in [
        config.get("kernel_catalog", ""),
        str(Path(arbor_root) / "packs" / "aklr-native" / "knowledge" / "kernel_catalog.md") if arbor_root else "",
        str(Path(config.get("session_root", "")) / "packs" / "aklr-native" / "knowledge" / "kernel_catalog.md"),
    ]:
        if candidate and Path(candidate).exists():
            return Path(candidate).read_text(encoding=_UTF8)
    return ""


def _parse_manifest_from_text(text: str) -> list[dict]:
    # Try full JSON block with "kernels" key
    for m in re.finditer(r'\{[^{}]*"kernels"\s*:\s*\[.*?\]\s*\}', text, re.DOTALL):
        try:
            data = json.loads(m.group())
            if "kernels" in data:
                return data["kernels"]
        except json.JSONDecodeError:
            continue
    # Try any JSON array of objects with "name" keys (no regex — avoids backtracking)
    start = 0
    while True:
        i = text.find("[", start)
        if i == -1:
            break
        j = text.find("]", i)
        if j == -1:
            break
        try:
            arr = json.loads(text[i : j + 1])
            if isinstance(arr, list) and all(isinstance(k, dict) and "name" in k for k in arr):
                return arr
        except (json.JSONDecodeError, ValueError):  # brackets that hold no manifest: the next ones are tried
            pass
        start = i + 1
    # Fallback: extract kernel names from markdown table rows
    rows = re.findall(r"\|\s*\*?\*?(?:high|medium|low)\*?\*?\s*\|\s*`([^`]+)`\s*\|\s*(\w+)\s*\|\s*([^|]+)\|", text)
    if rows:
        return [
            {
                "name": name,
                "difficulty": diff.strip(),
                "description": desc.strip(),
                "priority": "high",
                "status": _QUEUED,
            }
            for name, diff, desc in rows
        ]
    return []


def _save_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding=_UTF8)
    os.replace(tmp, path)
