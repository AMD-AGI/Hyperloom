# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The version of a serving framework: its operator pin, else the one installed in this interpreter."""

from __future__ import annotations

import subprocess  # nosec B404 - best-effort, guarded provenance probes only.
from importlib import metadata as _im
from pathlib import Path
from typing import Mapping

# Env var priority per stack component (operator pins beat auto-detect).
_STACK_FINGERPRINT_ENVS: dict[str, tuple[str, ...]] = {
    "rocm": ("ROCM_VERSION", "HIP_VERSION"),
    # ``AITER_REF`` is the tag ``install_baremetal.sh`` resolved and persisted to ``.env``; it is the only one of the
    # three anything in this repo actually writes, and it reaches the KB even on the isolated vLLM path, where aiter
    # lives in the framework venv and no in-process probe can see it.
    "aiter": ("AITER_COMMIT", "AITER_VERSION", "AITER_REF"),
    "sglang": ("SGLANG_VERSION", "SGL_VERSION"),
    "vllm": ("VLLM_VERSION",),
    # Probe-only: no env var pins torch, and inventing one nothing writes would be a pin that never fires.
    "torch": (),
}


def _env_first(env: Mapping[str, str], *names: str) -> str | None:
    """Return the first set, non-empty (stripped) env value among ``names``."""
    for n in names:
        v = (env.get(n) or "").strip()
        if v:
            return v
    return None


def pinned_framework_version(env: Mapping[str, str], framework: str) -> str:
    """The version pinned for ``framework``: ``FRAMEWORK_VERSION`` when it is the session's (``FRAMEWORK``), then its
    own ``<FW>_VERSION``; ``""`` for no pin."""
    name = framework.strip().lower()
    session = (_env_first(env, "FRAMEWORK") or "").strip().lower()
    names = ("FRAMEWORK_VERSION",) if name and session == name else ()
    return _env_first(env, *names, *_STACK_FINGERPRINT_ENVS.get(name, ())) or ""


def framework_distribution_version(component: str) -> str:
    """Installed version of a stack component in this process's interpreter; ``""`` when it has none."""
    # AITER renamed its distribution from ``aiter`` to ``amd-aiter`` at v0.1.8, so ``aiter`` was simply the wrong
    # name. It is not kept as a fallback: on PyPI that name belongs to an unrelated async-iterator library, and
    # recording its ``0.13.20191203`` as the AITER version would be worse than recording nothing, because it looks
    # like an answer. Installs older than v0.1.8 are covered by ``AITER_REF`` instead, which is exact.
    dist = {
        "rocm": "rocm-sdk-core",
        "sglang": "sglang",
        "vllm": "vllm",
        "aiter": "amd-aiter",
        "torch": "torch",
    }.get(component)
    if not dist:
        return ""
    try:
        return (_im.version(dist) or "").strip()
    except _im.PackageNotFoundError:
        return ""


def detect_code_revision(env: Mapping[str, str], *, probe: bool = True) -> str:
    """Short git SHA of the repo containing this file, else a baked env rev."""
    if probe:
        try:
            here = Path(__file__).resolve().parent
            out = subprocess.run(  # nosec B603 B607
                ["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (FileNotFoundError, PermissionError, OSError, subprocess.TimeoutExpired):
            pass
    return _env_first(env, "HYPERLOOM_CODE_REVISION") or ""


__all__ = [
    "framework_distribution_version",
    "pinned_framework_version",
    "detect_code_revision",
]
