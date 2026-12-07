# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Utility functions for kernelforge gemm-tune: GPU detection, subprocess, constants."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from kernelforge.workflows.gemm_tune.profiler_env import without_inherited_profiler
from typing import Any

# Re-exported: callers and tests import them from this module.
from .aiter_script_map import resolve_aiter_csrc, resolve_aiter_root  # noqa: F401

log = logging.getLogger(__name__)


def sha256_file(path: str | Path | None) -> str:
    """Return the sha256 hex digest of a file, or ``\"\"`` on any I/O error."""
    if not path:
        return ""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


# Sentinel markers for stdout JSON output (Hyperloom parses between these)
RESULT_SENTINEL_BEGIN = "FORGE_GEMM_TUNE_RESULT_BEGIN"
RESULT_SENTINEL_END = "FORGE_GEMM_TUNE_RESULT_END"

# Environment variable names for tuned config outputs
TUNER_ENV_VARS = {
    "fmoe_ck": "AITER_CONFIG_FMOE",
    "a8w8": "AITER_CONFIG_GEMM_A8W8",
    "a8w8_blockscale": "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE",
    "a8w8_bpreshuffle": "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
    "a8w8_blockscale_bpreshuffle": "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE",
    # aiter reads the a4w4 (fp4/mxfp4, gfx950-only) config via AITER_CONFIG_GEMM_A4W4 (jit/core.py); the "_BLOCKSCALE"
    # suffix here was a dead key aiter never reads, which silently dropped all tuned fp4 GEMM configs at serving.
    "a4w4_blockscale": "AITER_CONFIG_GEMM_A4W4",
    "sglang_dense_bf16": "AITER_CONFIG_GEMM_BF16",
    "vllm_moe_triton": "VLLM_TUNED_CONFIG_FOLDER",
    "vllm_dense_tunableop": "PYTORCH_TUNABLEOP_FILENAME",
}


@dataclass
class GpuInfo:
    """GPU status from rocm-smi."""

    gpu_id: int
    utilization: str
    busy: bool


def find_tuner_script(tuner_name: str) -> Path | None:
    """Locate a specific aiter tuner script by name."""
    from .script_discovery import discover_tuner_script

    return discover_tuner_script(tuner_name)


def check_gpu_status() -> list[GpuInfo]:
    """Run rocm-smi and return GPU status list. Returns empty if rocm-smi is unavailable."""
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showuse", "--json"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            log.warning("rocm-smi returned %d", proc.returncode)
            return []
        data = json.loads(proc.stdout)
        gpus = []
        for key, info in data.items():
            if not key.startswith("card"):
                continue
            gpu_id = int(key.replace("card", ""))
            util_str = str(info.get("GPU use (%)", info.get("GPU Utilization (%)", "0")))
            util_val = float(util_str.replace("%", "").strip() or "0")
            gpus.append(
                GpuInfo(
                    gpu_id=gpu_id,
                    utilization=util_str,
                    busy=util_val > 50.0,
                )
            )
        return gpus
    except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError) as exc:
        log.warning("GPU check failed: %s", exc)
        return []


#: MI355X/ROCm 7.2 measured 1.64 GiB peak per hipcc job; round up to cover
#: heavier templates and prevent aiter's unconstrained parallel build from OOMing.
HIPCC_JOB_BYTES = 2 * 1024**3

#: How much of the container's memory allowance a build may claim. The rest is
#: the tuner process that launched it -- torch, a loaded model, GPU buffers --
#: all of it already resident and none of it accounted for by the compiler.
BUILD_MEMORY_SHARE = 0.7

#: Where the kernel publishes the container's memory ceiling, cgroup v2 first.
_CGROUP_MEMORY_LIMITS = (
    "/sys/fs/cgroup/memory.max",
    "/sys/fs/cgroup/memory/memory.limit_in_bytes",
)


def cgroup_memory_limit() -> int | None:
    """Return the cgroup memory ceiling, or None when absent or unlimited."""
    for path in _CGROUP_MEMORY_LIMITS:
        try:
            raw = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if raw == "max":
            return None
        try:
            value = int(raw)
        except ValueError:
            continue
        # v1's "no limit" is PAGE_COUNTER_MAX rounded to a page; anything past
        # a petabyte is that sentinel rather than a real allowance.
        return value if 0 < value < 2**50 else None
    return None


def build_job_limit(cpus: int | None = None, memory_bytes: int | None = None) -> int | None:
    """Return a cgroup-safe compile-job limit, or None when no cap is needed."""
    if cpus is None:
        # The affinity mask, not the host's core count: a container pinned to a
        # subset is the case where the two differ and the smaller one is true.
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if memory_bytes is None:
        memory_bytes = cgroup_memory_limit()
    if not memory_bytes:
        return None
    fits = int(memory_bytes * BUILD_MEMORY_SHARE) // HIPCC_JOB_BYTES
    capped = max(1, min(cpus, fits))
    return capped if capped < cpus else None


def cap_build_parallelism(env: dict[str, str]) -> dict[str, str]:
    """Set ``MAX_JOBS`` only when cgroup memory requires a lower default."""
    if env.get("MAX_JOBS"):
        return env
    limit = build_job_limit()
    if limit is None:
        return env
    log.info(
        "capping MAX_JOBS at %d: %d CPUs visible but the cgroup allows %.0f GiB, "
        "and one hipcc job holds about %.1f GiB",
        limit,
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1),
        (cgroup_memory_limit() or 0) / 1024**3,
        HIPCC_JOB_BYTES / 1024**3,
    )
    env["MAX_JOBS"] = str(limit)
    return env


def with_one_device_mask(env: dict[str, str]) -> dict[str, str]:
    """Give ``HIP_VISIBLE_DEVICES`` and ``CUDA_VISIBLE_DEVICES`` one value when either is set.

    The HIP runtime aborts a process whose two masks disagree, and a tuner script that defaults each one separately
    pairs an inherited mask with its own. HIP's mask wins a disagreement, as it does in the runtime.
    """
    mask = env.get("HIP_VISIBLE_DEVICES", "").strip() or env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if mask:
        env["HIP_VISIBLE_DEVICES"] = mask
        env["CUDA_VISIBLE_DEVICES"] = mask
    return env


def run_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout_s: int = 3600,
    log_file: Path | None = None,
    env_override: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a subprocess, optionally logging output to a file."""
    import signal

    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    # Every tuner here shells out to something that ends in an aiter JIT build.
    cap_build_parallelism(env)
    without_inherited_profiler(env)
    with_one_device_mask(env)

    log.info("Running: %s", " ".join(cmd))
    started = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        elapsed = time.time() - started
        log.info("Command finished in %.1fs with rc=%d", elapsed, proc.returncode)

        if log_file:
            head = (
                f"# Command: {' '.join(cmd)}\n# CWD: {cwd}\n# Elapsed: {elapsed:.1f}s\n# Exit code: {proc.returncode}"
            )
            _write_log(log_file, head, stdout, stderr)
        return proc.returncode, stdout or "", stderr or ""
    except subprocess.TimeoutExpired:
        elapsed = time.time() - started
        msg = f"TimeoutExpired after {timeout_s}s"
        log.error(msg)
        # Kill entire process group (child + all its descendants)
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        time.sleep(2)
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = _drain(proc)
        if log_file:
            head = f"# Command: {' '.join(cmd)}\n# CWD: {cwd}\n# Elapsed: {elapsed:.1f}s"
            _write_log(log_file, head, stdout, f"{stderr}\n# TIMEOUT after {elapsed:.1f}s")
        return 124, stdout, f"{stderr}\n{msg}" if stderr else msg


def _write_log(log_file: Path, head: str, stdout: str, stderr: str) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text(f"{head}\n\n=== STDOUT ===\n{stdout or ''}\n=== STDERR ===\n{stderr or ''}", encoding="utf-8")


def _drain(proc: subprocess.Popen) -> tuple[str, str]:
    """What a killed process wrote before it died; reaps it."""
    try:
        stdout, stderr = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        return "", ""
    return stdout or "", stderr or ""


def visible_gpu_count(gpu_ids: str = "") -> int:
    """The cards a tuner here can spread over: ``gpu_ids`` when given, else the innermost device mask, else what torch
    counts. A HIP-level mask narrows the ROCr one beneath it, so it is read first."""
    listed = [gpu for gpu in gpu_ids.split(",") if gpu.strip()]
    if listed:
        return len(listed)
    for variable in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        masked = [gpu for gpu in os.environ.get(variable, "").split(",") if gpu.strip()]
        if masked:
            return len(masked)
    try:
        import torch

        return max(1, torch.cuda.device_count())
    except (ImportError, RuntimeError) as exc:
        log.warning("could not count the GPUs (%s); tuning on one", exc)
        return 1


def emit_result_json(result: dict[str, Any]) -> None:
    """Print the sentinel-wrapped result JSON to stdout."""
    print(RESULT_SENTINEL_BEGIN)
    print(json.dumps(result, indent=2, sort_keys=True))
    print(RESULT_SENTINEL_END)
