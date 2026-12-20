# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""AKLR native worker — harness-owned, multi-iteration kernel integration.

Framework-agnostic: works with any inference framework (sglang, vllm, etc.),
any model, any speculation method. All framework-specific details come from
config — nothing is hardcoded.

The agent reads AKLR kernel sources as REFERENCE, then writes equivalent
native plugins for the target inference image. No AKLR runtime dependency,
no backporting, no version shims — every kernel is reimplemented fresh
using the target image's own APIs.

KEY DESIGN: Each kernel may take MULTIPLE iterations (each = a fresh agent
context window). The harness tracks attempts per kernel and feeds prior
attempt history into each new context window so the agent can learn from
failures without context window limits.

Iteration flow:
  0:         Discovery — identify model, scan AKLR catalog, build kernel manifest
  1..N:      Integration — each iter is one attempt at the ACTIVE kernel
             (a kernel may span multiple iters until it succeeds or hits max_attempts)
  N+1:       Summary — report what was kept/reverted

Arbor policy interface:
    ready(config, session_dir) -> bool
    options(config, cards) -> dict
    run_iteration(config_path, arbor_root, session_dir, iteration) -> dict

Config keys (required marked *):
    aklr_source         Path to AKLR source (sgl-amd-mono) for READ-ONLY reference.
                        Auto-cloned from GitHub into the session dir if absent.
    aklr_repo           Git URL for sgl-amd-mono (default: https://github.com/sgl-project/sgl-amd-mono.git)
    aklr_branch         Branch to clone (default: main)
    *docker_container   Container name
    *source_root        Framework source root inside container
                        (e.g. /sgl-workspace/sglang/python/sglang/)
    *plugin_dir         Where to write plugins inside container
    *server_start_cmd   Full command to start the server (run inside container)
    *model_path         Path to model weights

    port                Server port (default 30000)
    served_model_name   Served model name
    server_stop_pattern Process name pattern for pkill (default "launch_server")
    server_log          Server log path inside container (default /tmp/server.log)
    health_path         Health endpoint path (default /health)
    inference_path      Inference endpoint path (default /v1/chat/completions)
    models_path         Model listing endpoint path (default /v1/models)
    metrics_path        Metrics endpoint path (default /metrics)
    models_dir          Model code directory inside container (optional)
    bench_script        Benchmark script path (optional)
    bench_timeout       Benchmark timeout seconds (default 4500)
    concurrency         Benchmark concurrency (default 8)
    server_env          Env vars for server launch (dict)
    server_flags        Extra server launch flags (deprecated, use server_start_cmd)
    kernel_catalog      Path to kernel_catalog.md (auto-discovered if absent)
    max_attempts        Max iterations per kernel before giving up (default 3)
    hook_api_hint       Description of the hook/plugin API for the agent prompt
    reference_plugin    A working plugin in the container that uses the two-hook
                        CUDA graph pattern: a file name in plugin_dir, or an
                        absolute path. No default: the prompt points the agent
                        to a reference plugin only when this is set.
    spec_decoding_hint  Spec decoding info for the agent (e.g. "EAGLE with accept_len >= 3.0")
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import subprocess
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from arbor import checkpoints

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import os as os
import re as re

# Every name of every part, given back by an import: `arbor.policy.aklr_worker.<name>` is the part's own object.
from arbor.policy.aklr_worker.base import (
    _TEN_S as _TEN_S,
    _HEALTH_POLL_S as _HEALTH_POLL_S,
    _RM_CMD_S as _RM_CMD_S,
    _HUNDRED as _HUNDRED,
    _PERCENT as _PERCENT,
    _PROBE_MAX_TOKENS as _PROBE_MAX_TOKENS,
    _DEFAULT_NUM_PROMPTS as _DEFAULT_NUM_PROMPTS,
    _QUICK_CMD_S as _QUICK_CMD_S,
    _CMD_S as _CMD_S,
    _UTF8 as _UTF8,
    _DOCKER as _DOCKER,
    _EXEC as _EXEC,
    _BASH as _BASH,
    _CURL as _CURL,
    _CURL_QUIET_FAIL as _CURL_QUIET_FAIL,
    _QUEUED as _QUEUED,
    _ACTIVE as _ACTIVE,
    _PORT_KEY as _PORT_KEY,
    _SERVER_LOG_KEY as _SERVER_LOG_KEY,
    _REVERT as _REVERT,
    _KEEP as _KEEP,
    _NOT_GIVEN as _NOT_GIVEN,
    _TPUT_PER_USER as _TPUT_PER_USER,
    _ITL as _ITL,
    _AVG as _AVG,
    _log as _log,
    _cfg as _cfg,
    _state_dir as _state_dir,
    _load_state as _load_state,
    _save_state as _save_state,
    _active_kernel as _active_kernel,
    _error as _error,
    _find_kernel_catalog as _find_kernel_catalog,
    _parse_manifest_from_text as _parse_manifest_from_text,
    _save_json as _save_json,
)
from arbor.policy.aklr_worker.prompts import (
    _build_discovery_prompt as _build_discovery_prompt,
    _discovery_task_steps as _discovery_task_steps,
    _discovery_manifest_step as _discovery_manifest_step,
    _discovery_closing_sections as _discovery_closing_sections,
    _PromptFacts as _PromptFacts,
    _build_integration_prompt as _build_integration_prompt,
    _inspect_cmds as _inspect_cmds,
    _hook_target_cmd as _hook_target_cmd,
    _spec_block as _spec_block,
    _workspace_block as _workspace_block,
    _reference_block as _reference_block,
    _integration_pattern_sections as _integration_pattern_sections,
    _integration_assignment_sections as _integration_assignment_sections,
    _integration_write_sections as _integration_write_sections,
    _integration_closing_sections as _integration_closing_sections,
    _build_attempt_history as _build_attempt_history,
    _build_load_retry_prompt as _build_load_retry_prompt,
    _build_firing_retry_prompt as _build_firing_retry_prompt,
    _read_aklr_source as _read_aklr_source,
)
from arbor.policy.aklr_worker.container import (
    _find_manifest as _find_manifest,
    _list_container_dir as _list_container_dir,
    _find_new_files as _find_new_files,
    _verify_plugin_loads as _verify_plugin_loads,
    _commit_kept_plugin as _commit_kept_plugin,
    _revert_plugins as _revert_plugins,
    _restart_server as _restart_server,
    _verify_firing as _verify_firing,
    _log_size as _log_size,
    _probe_request as _probe_request,
    _new_log_lines as _new_log_lines,
    _log_evidence as _log_evidence,
    _startup_evidence as _startup_evidence,
    _metric_evidence as _metric_evidence,
    _run_bench as _run_bench,
    _bench_command as _bench_command,
    _read_bench_result as _read_bench_result,
    _canonical_bench_keys as _canonical_bench_keys,
    _extract_agentx_metrics as _extract_agentx_metrics,
    _bench_gate as _bench_gate,
    _extract_bench_baseline as _extract_bench_baseline,
)


_LOGGER = logging.getLogger("arbor.aklr_native")


# ── Arbor policy interface ─────────────────────────────────────────────────


def ready(config: dict, session_dir) -> bool:
    src = config.get("aklr_source") or config.get("aklr_root")
    if src and Path(src).is_dir():
        return True
    # Auto-clone is available — always ready
    return True


def options(config: dict, cards: list[int]) -> dict:
    return {
        "timeout_s": float(config.get("aklr_timeout_hours", 4)) * 3600,
    }


# ── Main entry point ──────────────────────────────────────────────────────


_AKLR_DEFAULT_REPO = "https://github.com/sgl-project/sgl-amd-mono.git"


def _ensure_aklr_source(config: dict, session_dir: str) -> str:
    """Return path to AKLR source, auto-cloning if not provided.

    After the initial clone, the sha is pinned so the reference code stays
    stable across iterations — no pull on subsequent passes.
    """
    src = config.get("aklr_source") or config.get("aklr_root", "")
    if src and Path(src).is_dir():
        return src
    repo = config.get("aklr_repo", _AKLR_DEFAULT_REPO)
    branch = config.get("aklr_branch", "main")
    clone_dir = Path(session_dir) / "aklr_source" / "sgl-amd-mono"
    sha_file = clone_dir.parent / ".pinned_sha"
    if clone_dir.is_dir() and (clone_dir / ".git").is_dir():
        if not sha_file.exists():
            _pin_aklr_sha(clone_dir, sha_file)
        _log(f"AKLR source pinned at {clone_dir} (sha {_read_pinned(sha_file)})")
        return str(clone_dir)
    _log(f"auto-cloning AKLR source from {repo} ({branch})...")
    clone_dir.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["git", "clone", "--depth=1", "--branch", branch, repo, str(clone_dir)],
        capture_output=True, text=True, timeout=300,
    )
    if result.returncode != 0:
        _log(f"AKLR clone failed: {result.stderr.strip()}")
        return ""
    _pin_aklr_sha(clone_dir, sha_file)
    _log(f"AKLR source cloned to {clone_dir}")
    return str(clone_dir)


def _pin_aklr_sha(clone_dir: Path, sha_file: Path) -> None:
    try:
        r = subprocess.run(
            ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=_QUICK_CMD_S,
        )
        if r.returncode == 0 and r.stdout.strip():
            sha_file.write_text(r.stdout.strip(), encoding=_UTF8)
            _log(f"pinned AKLR source at {r.stdout.strip()[:12]}")
    except Exception:  # a pin is a note: the worker goes on without it
        _LOGGER.debug("the AKLR source's commit was not pinned", exc_info=True)


def _read_pinned(sha_file: Path) -> str:
    try:
        return sha_file.read_text(encoding=_UTF8).strip()[:12]
    except OSError:
        return "unknown"


def run_iteration(
    config_path: str, arbor_root: str, session_dir: str, iteration: int,
) -> dict:
    config = json.loads(Path(config_path).read_text(encoding=_UTF8))
    config.setdefault("session_root", session_dir)
    config.setdefault("arbor_root", arbor_root)
    container = config.get("docker_container", "")
    aklr_src = _ensure_aklr_source(config, session_dir)

    if not container:
        return _error(iteration, "no docker_container in config", session_dir)
    if not aklr_src:
        return _error(iteration, "aklr_source not configured and auto-clone failed",
                      session_dir)

    max_attempts = config.get("max_attempts", 3)
    state = _load_state(session_dir)

    if state is None:
        _log("iteration 0: discovery")
        return _run_discovery(config, container, session_dir, iteration, aklr_src)

    kernel = _active_kernel(state, max_attempts)
    if kernel is None:
        _log("all kernels done — summary")
        return _run_summary(config, container, session_dir, state, iteration)

    attempt = kernel.get("attempt", 0) + 1
    kernel["attempt"] = attempt
    _log(f"kernel: {kernel['name']} (attempt {attempt}/{max_attempts}, "
         f"priority: {kernel.get('priority', '?')})")
    job = _IntegrationJob(config, container, session_dir, iteration, aklr_src)
    return _run_integration(job, state, kernel)


# ═══════════════════════════════════════════════════════════════════════════
# DISCOVERY (iteration 0)
# ═══════════════════════════════════════════════════════════════════════════


def _run_discovery(
    config: dict, container: str, session_dir: str, iteration: int,
    aklr_src: str,
) -> dict:
    sd = _state_dir(session_dir)

    prompt = _build_discovery_prompt(config, container, aklr_src, session_dir)
    (sd / "discovery_prompt.txt").write_text(prompt, encoding=_UTF8)

    _log("running discovery agent...")
    try:
        output = _invoke_agent(prompt, aklr_src)
    except Exception as e:  # noqa: BLE001 - a discovery that failed is this iteration's error
        _LOGGER.debug("the discovery agent failed: %s", checkpoints.redact(traceback.format_exc()))
        _log(f"discovery agent failed: {e}")
        return _error(iteration, f"discovery agent failed: {e}", session_dir)

    (sd / "discovery_output.txt").write_text(output, encoding=_UTF8)

    manifest = _find_manifest(sd, container, output)

    if not manifest:
        return _error(iteration, "discovery produced no kernel manifest",
                      session_dir)

    _save_json(sd / "discovery.json", {"kernels": manifest})
    _log(f"discovered {len(manifest)} kernels: {[k['name'] for k in manifest]}")

    _default_kernel_fields(manifest)

    baseline_bench = _baseline_bench(config, container, sd, manifest)

    state = {
        "phase": "integrating" if manifest else "complete",
        "manifest": manifest,
        "kernels_kept": 0,
        "kernels_reverted": 0,
        "baseline_bench": baseline_bench,
    }
    _save_state(session_dir, state)

    summary = f"Discovered {len(manifest)} kernels to integrate natively."
    _log(summary)
    return {"iteration": iteration, "decision": "DISCOVERY",
            "metric": None, "change": summary}


def _default_kernel_fields(manifest: list[dict]) -> None:
    """Give each kernel of a manifest the fields the worker keeps of it, where the manifest names none."""
    for k in manifest:
        k.setdefault("status", _QUEUED)
        k.setdefault("iteration", None)
        k.setdefault("attempt", 0)
        k.setdefault("attempts_history", [])
        k.setdefault("plugin_files", [])
        k.setdefault("agent_output", None)
        k.setdefault("bench_result", None)
        k.setdefault("error", None)


def _baseline_bench(config: dict, container: str, sd: Path, manifest: list[dict]) -> dict:
    """The bench before any plugin, when the config names a bench script: its metrics, or none when it failed."""
    # Baseline bench (before any plugins)
    baseline_bench = {}
    if config.get("bench_script") and manifest:
        _log("running baseline bench...")
        bl_dir = sd / "baseline"
        bl_dir.mkdir(parents=True, exist_ok=True)
        bl = _run_bench(config, container, bl_dir)
        if bl.get("completed"):
            baseline_bench = _extract_bench_baseline(bl)
            _log(f"baseline: {baseline_bench}")
            _save_json(bl_dir / "bench_result.json", bl)
        else:
            _log(f"baseline bench failed: {bl.get('error', '?')}")

    return baseline_bench


# ═══════════════════════════════════════════════════════════════════════════
# INTEGRATION (iteration 1..N)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class _IntegrationJob:
    """What an attempt at a kernel is given by its iteration: the config, the container's name, the session's
    folder, the iteration's number and the folder of the reference source."""

    config: dict
    container: str
    session_dir: str
    iteration: int
    aklr_src: str


@dataclass(frozen=True)
class _AttemptPlaces:
    """Where an attempt at a kernel works: its own folder of records, the plugin folder in the container, and
    the names in that folder before the agent's turn."""

    iter_dir: Path
    plugin_dir: str
    files_before: list[str]


def _run_integration(job: _IntegrationJob, state: dict, kernel: dict) -> dict:
    config, container = job.config, job.container
    session_dir, iteration = job.session_dir, job.iteration
    iter_dir = _state_dir(session_dir) / f"iter_{iteration}_{kernel['name']}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    plugin_dir = config.get("plugin_dir", "")
    if not plugin_dir:
        _log("WARNING: no plugin_dir in config — agent must discover it")
        plugin_dir = "/tmp/aklr_plugins/"

    kernel["status"] = "running"
    kernel["iteration"] = iteration
    _save_state(session_dir, state)

    # ── 1. Snapshot plugin dir before agent runs ──────────────────────────
    files_before = _list_container_dir(container, plugin_dir)
    places = _AttemptPlaces(iter_dir, plugin_dir, files_before)

    # A stage gives the attempt's result when it ends the attempt, else the new files, for the next stage
    got = _agent_stage(job, state, kernel, places)
    if not isinstance(got, dict):
        got = _load_stage(job, state, kernel, places, got)
    if not isinstance(got, dict):
        got = _firing_stage(job, state, kernel, places, got)
    if not isinstance(got, dict):
        got = _bench_stage(job, state, kernel, places, got)
    return got


def _agent_stage(job: _IntegrationJob, state: dict, kernel: dict, places: _AttemptPlaces) -> dict | list[str]:
    """An attempt's stages 2 to 5: the reference text, the prompt, the agent's turn and the files it left. The
    new files, or the attempt's result when there is none."""
    config, container, aklr_src = job.config, job.container, job.aklr_src
    session_dir, iteration = job.session_dir, job.iteration
    iter_dir, plugin_dir, files_before = places.iter_dir, places.plugin_dir, places.files_before
    # ── 2. Read AKLR source as reference ──────────────────────────────────
    _log(f"reading AKLR source for {kernel['name']}...")
    aklr_ref = _read_aklr_source(aklr_src, kernel)
    (iter_dir / "aklr_reference.txt").write_text(aklr_ref, encoding=_UTF8)

    # ── 3. Build the detailed integration prompt ──────────────────────────
    prompt = _build_integration_prompt(
        kernel, config, aklr_ref, container, plugin_dir,
    )
    (iter_dir / "agent_prompt.txt").write_text(prompt, encoding=_UTF8)

    # ── 4. Agent writes native plugin ─────────────────────────────────────
    attempt = kernel.get("attempt", 1)
    _log(f"agent: {kernel['name']} attempt {attempt}")
    try:
        output = _invoke_agent(prompt, aklr_src)
    except Exception as e:  # noqa: BLE001 - the failure is kept as the turn's output and judged below
        _LOGGER.debug("the agent's turn failed: %s", checkpoints.redact(traceback.format_exc()))
        output = f"AGENT ERROR: {e}"
        _log(f"agent failed: {e}")

    (iter_dir / "agent_output.txt").write_text(output, encoding=_UTF8)
    kernel["agent_output"] = output[:2000]

    # ── 5. Identify new files ─────────────────────────────────────────────
    files_after = _list_container_dir(container, plugin_dir)
    new_files = [f for f in files_after if f not in files_before]

    # Also check if agent wrote files elsewhere in the source tree
    if not new_files:
        new_files = _find_new_files(container, kernel, config)

    kernel["plugin_files"] = new_files
    _log(f"new files: {new_files}")

    if not new_files:
        return _revert_kernel(session_dir, state, kernel, iteration,
                              "agent created no plugin files")
    return new_files


def _load_stage(
    job: _IntegrationJob, state: dict, kernel: dict, places: _AttemptPlaces, new_files: list[str],
) -> dict | list[str]:
    """An attempt's stage 6: the new files must load, with one retry by the agent. The new files as that retry
    left them, or the attempt's result when they still do not load."""
    container, aklr_src = job.container, job.aklr_src
    session_dir, iteration = job.session_dir, job.iteration
    iter_dir, plugin_dir, files_before = places.iter_dir, places.plugin_dir, places.files_before
    # ── 6. Verify plugin loads ────────────────────────────────────────────
    ok, err = _verify_plugin_loads(container, plugin_dir, new_files)
    _save_json(iter_dir / "load_check.json", {"ok": ok, "error": err})

    if not ok:
        _log(f"plugin load failed: {err}")
        # One retry
        retry = _build_load_retry_prompt(kernel, container, plugin_dir, err)
        try:
            _invoke_agent(retry, aklr_src)
        except Exception:  # noqa: BLE001 - the retry is one attempt: the load check below decides
            _LOGGER.debug("the retry after a failed load failed: %s", checkpoints.redact(traceback.format_exc()))
        files_after = _list_container_dir(container, plugin_dir)
        new_files = [f for f in files_after if f not in files_before]
        kernel["plugin_files"] = new_files
        ok, err = _verify_plugin_loads(container, plugin_dir, new_files)
        if not ok:
            _revert_plugins(container, plugin_dir, new_files)
            return _revert_kernel(session_dir, state, kernel, iteration,
                                  f"plugin load error: {err[:200]}")

    return new_files


def _firing_stage(
    job: _IntegrationJob, state: dict, kernel: dict, places: _AttemptPlaces, new_files: list[str],
) -> dict | list[str]:
    """An attempt's stage 7: the server restarts with the plugin and the kernel must fire, with one retry by the
    agent. The new files as that retry left them, or the attempt's result when the server does not come up at
    the second try or the kernel never fires."""
    config, container, aklr_src = job.config, job.container, job.aklr_src
    session_dir, iteration = job.session_dir, job.iteration
    iter_dir, plugin_dir, files_before = places.iter_dir, places.plugin_dir, places.files_before
    # ── 7. Restart server & verify kernel fires ──────────────────────────
    for attempt in range(1, 3):
        _log(f"restart server (attempt {attempt}/2)...")
        if not _restart_server(config, container):
            if attempt == 2:
                _revert_plugins(container, plugin_dir, new_files)
                return _revert_kernel(session_dir, state, kernel, iteration,
                                      "server crash with plugin")
            continue

        firing = _verify_firing(config, container, kernel)
        _save_json(iter_dir / f"firing_{attempt}.json", firing)

        if firing.get("fired"):
            _log(f"kernel {kernel['name']} FIRING confirmed")
            break

        if attempt < 2:
            _log("not firing — agent retry")
            retry = _build_firing_retry_prompt(
                kernel, config, container, firing, plugin_dir,
            )
            try:
                out = _invoke_agent(retry, aklr_src)
                (iter_dir / "agent_retry_fire.txt").write_text(out, encoding=_UTF8)
            except Exception:  # noqa: BLE001 - the retry is one attempt: the firing check decides
                _LOGGER.debug("the retry for a kernel that did not fire failed: %s",
                              checkpoints.redact(traceback.format_exc()))
            files_after = _list_container_dir(container, plugin_dir)
            new_files = [f for f in files_after if f not in files_before]
            kernel["plugin_files"] = new_files
    else:
        _revert_plugins(container, plugin_dir, new_files)
        return _revert_kernel(session_dir, state, kernel, iteration,
                              f"kernel never fired ({firing.get('n_trace_lines', 0)} trace lines)")

    return new_files


def _bench_stage(
    job: _IntegrationJob, state: dict, kernel: dict, places: _AttemptPlaces, new_files: list[str],
) -> dict:
    """An attempt's stages 8 and 9: the bench, its gate and the decision, a kept plugin committed. The attempt's
    result."""
    config, container = job.config, job.container
    session_dir, iteration = job.session_dir, job.iteration
    iter_dir, plugin_dir = places.iter_dir, places.plugin_dir
    # ── 8. Benchmark ─────────────────────────────────────────────────────
    if not config.get("bench_script"):
        _log("no bench_script — reverting (cannot validate without measurement)")
        _revert_plugins(container, plugin_dir, new_files)
        return _revert_kernel(session_dir, state, kernel, iteration,
                              "no bench_script configured — cannot validate")

    _log("benchmarking...")
    bench = _run_bench(config, container, iter_dir)
    kernel["bench_result"] = {k: v for k, v in bench.items()
                              if k != "raw_output"}
    _save_json(iter_dir / "bench_result.json", bench)

    if bench.get("completed"):
        bench_decision = _bench_gate(bench, state.get("baseline_bench"), config)
        _log(f"bench: {bench_decision} — {bench.get('gate_reason', '')}")
    else:
        bench_decision = _REVERT
        bench["gate_reason"] = f"bench incomplete: {bench.get('error', '?')}"
        _log(f"bench incomplete, reverting: {bench.get('error', '?')}")

    # ── 9. Final decision ────────────────────────────────────────────────
    if bench_decision == _REVERT:
        _revert_plugins(container, plugin_dir, new_files)
        return _revert_kernel(session_dir, state, kernel, iteration,
                              bench.get("gate_reason", "bench regression"))

    # KEEP — but only if the commit succeeds (the plugin must be tracked)
    committed = _commit_kept_plugin(
        container, plugin_dir, new_files, kernel["name"], config,
    )
    if not committed:
        _revert_plugins(container, plugin_dir, new_files)
        return _revert_kernel(session_dir, state, kernel, iteration,
                              "commit failed — plugin would be lost on next revert")

    kernel["status"] = "kept"
    state["kernels_kept"] += 1
    if bench.get("completed"):
        state["baseline_bench"] = _extract_bench_baseline(bench)
    _save_state(session_dir, state)
    reason = f"{kernel['name']} fires and passed bench"
    _log(f"KEEP: {reason}")
    _record_lesson(session_dir, iteration, _KEEP, change=reason)
    return {"iteration": iteration, "decision": _KEEP,
            "metric": None, "change": reason}


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY (all kernels done)
# ═══════════════════════════════════════════════════════════════════════════


def _run_summary(
    config: dict, container: str, session_dir: str, state: dict,
    iteration: int,
) -> dict:
    state["phase"] = "complete"
    _save_state(session_dir, state)

    kept = [k for k in state["manifest"] if k["status"] == "kept"]
    abandoned = [k for k in state["manifest"] if k["status"] == "abandoned"]
    queued = [k for k in state["manifest"] if k["status"] == _QUEUED]
    total = len(state["manifest"])

    lines = [
        "AKLR Native Integration Complete",
        f"  kernels attempted: {total - len(queued)}",
        f"  kept: {len(kept)}",
        f"  abandoned: {len(abandoned)}",
        f"  not attempted: {len(queued)}",
        "",
    ]
    for k in kept:
        lines.append(f"  + {k['name']} (attempt {k.get('attempt', '?')}): "
                      f"{k.get('description', '')}")
    for k in abandoned:
        lines.append(f"  - {k['name']} ({k.get('attempt', '?')} attempts): "
                      f"{k.get('error', 'unknown')}")

    summary = "\n".join(lines)
    _log(summary)
    _save_json(_state_dir(session_dir) / "summary.json", {
        "kept": [k["name"] for k in kept],
        "abandoned": [k["name"] for k in abandoned],
        "kept_plugins": {k["name"]: k.get("plugin_files", []) for k in kept},
    })

    reason = f"Complete: {len(kept)}/{total} kernels kept."
    (Path(session_dir) / "STOP").write_text(f"aklr: {reason}\n", encoding=_UTF8)
    return {"iteration": iteration, "decision": "STOPPED",
            "metric": None, "change": reason}


# ═══════════════════════════════════════════════════════════════════════════
# AGENT INVOCATION
# ═══════════════════════════════════════════════════════════════════════════


def _invoke_agent(prompt: str, cwd: str) -> str:
    return asyncio.run(_invoke_agent_async(prompt, cwd))


async def _invoke_agent_async(prompt: str, cwd: str) -> str:
    from claude_agent_sdk import ClaudeAgentOptions, query

    text_parts: list[str] = []
    # The user's own settings only: cwd is a clone of another repository, whose settings, hooks, MCP servers and
    # CLAUDE.md must not apply to this agent (an SDK without the option gets the options as before).
    sources = ({"setting_sources": ["user"]}
               if "setting_sources" in inspect.signature(ClaudeAgentOptions).parameters else {})
    options = ClaudeAgentOptions(
        cwd=cwd,
        allowed_tools=["Bash", "Read", "Edit", "Write"],
        permission_mode="acceptEdits",
        **sources,
    )

    async for message in query(prompt=prompt, options=options):
        if hasattr(message, "content"):
            for block in message.content:
                if hasattr(block, "text") and block.text:
                    text_parts.append(block.text)
                    _log(f"agent: {block.text[:300]}")
                elif hasattr(block, "name"):
                    inp = getattr(block, "input", {})
                    detail = (inp.get("command") or inp.get("file_path")
                              or str(inp)[:120])
                    _log(f"agent TOOL: {block.name} — {str(detail)[:200]}")
                elif hasattr(block, "content") and block.content:
                    content = (block.content if isinstance(block.content, str)
                               else str(block.content))
                    _log(f"agent RESULT: {content[:200]}")

    return "\n".join(text_parts)


def _revert_kernel(
    session_dir: str, state: dict, kernel: dict,
    iteration: int, reason: str,
) -> dict:
    """Revert this attempt but keep the kernel ACTIVE for the next iteration.

    The kernel stays "active" so _active_kernel picks it up again next iter
    with the failure history. Only when max_attempts is exhausted does
    _active_kernel mark it "abandoned" and move on.
    """
    attempt = kernel.get("attempt", 1)

    # Record this attempt in history so the next iteration's prompt includes it
    kernel.setdefault("attempts_history", []).append({
        "attempt": attempt,
        "iteration": iteration,
        "outcome": _REVERT,
        "reason": reason,
        "plugin_files": kernel.get("plugin_files", []),
        "agent_output_snippet": (kernel.get("agent_output") or "")[:500],
    })

    # Keep status "active" — the kernel gets another chance next iteration
    kernel["status"] = _ACTIVE
    kernel["error"] = reason
    kernel["plugin_files"] = []  # clean slate for next attempt

    _save_state(session_dir, state)
    change = f"{kernel['name']}: REVERT attempt {attempt} — {reason}"
    _log(change)
    _record_lesson(session_dir, iteration, _REVERT, change=change)
    return {"iteration": iteration, "decision": _REVERT,
            "metric": None, "change": change}


def _record_lesson(
    session_dir: str, iteration: int, decision: str, **extra,
) -> None:
    path = Path(session_dir) / "session.json"
    try:
        sess = json.loads(path.read_text(encoding=_UTF8))
        sess.setdefault("lessons", []).append({
            "iteration": iteration, "decision": decision,
            "ts": time.time(), **extra,
        })
        sess["iteration"] = iteration
        path.write_text(json.dumps(sess, indent=2), encoding=_UTF8)
    except Exception as e:  # a lesson that cannot be written is said, and the worker goes on
        _LOGGER.debug("a lesson was not recorded", exc_info=True)
        _log(f"failed to record lesson: {e}")
