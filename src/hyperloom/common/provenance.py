# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The version of a serving framework: its operator pin, else the one installed where it is served."""

from __future__ import annotations

import functools
import subprocess  # nosec B404 - best-effort, guarded provenance probes only.
import sys
from importlib import metadata as _im
from pathlib import Path
from typing import Mapping

from hyperloom_common.fs_utils import VENV_MARKER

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

# The interpreter preflight resolved for the serving framework. ``--framework-env
# isolated`` is the default for vLLM, whose ROCm wheel pins its own torch and so
# must not share the orchestrator's environment -- which also means
# ``importlib.metadata`` here cannot see it, and the version silently degraded to
# "unknown" on the default bare-metal vLLM path.
#
# Preflight already walks the candidate interpreters and locates the framework
# under one of them, so it describes the runtime this session resolved. The
# installer's ``$VLLM_VENV_ROOT`` is not read here directly: it is host
# state that is only ever written, never cleared, so on its own it cannot say
# whether the tree it names still holds the framework. It stays in play through
# preflight, which leads with it and probes it -- and that is the right answer
# either way, because ``derive_runtime_paths`` also puts that root at the head
# of ``PATH`` and vLLM starts as a bare ``vllm serve``, so a root that still
# holds a working vLLM *is* what serves. A root that no longer does fails the
# probe and the scan moves on, where reading it directly would have recorded a
# version from an environment the run never touched.
#
# Distinct from ``HYPERLOOM_FRAMEWORK_PYTHON``, the per-attempt YAML key a
# framework-agent attempt uses to force its own launch interpreter: that one is
# a per-benchmark override, this one is the session-wide resolution.
#: Published by preflight; read here. Public so the two stay in one place.
RESOLVED_FRAMEWORK_PYTHON_ENV: str = "HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON"

#: The framework that interpreter was resolved for. The scan answers for one
#: framework only, so the pair has to travel together: an SGLang session
#: publishes an interpreter that knows nothing about vLLM, and reading it as the
#: vLLM answer reports "unknown" for a vLLM this process can see.
RESOLVED_FRAMEWORK_ENV: str = "HYPERLOOM_RESOLVED_FRAMEWORK"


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


def _framework_site_packages(env: Mapping[str, str], component: str) -> list[str] | None:
    """``site-packages`` dirs of the interpreter preflight resolved, if any."""
    resolved_for = _env_first(env, RESOLVED_FRAMEWORK_ENV)
    resolved_for = resolved_for.strip().lower() if resolved_for else ""
    # torch rides whichever interpreter serves: the isolated vLLM overlay pins its own, and the orchestrator's answer
    # would name a build the run never executed on.
    rides_framework_venv = component == "torch" or (resolved_for == "vllm" and component == "aiter")
    if component != resolved_for and not rides_framework_venv:
        return None
    python_exe = _env_first(env, RESOLVED_FRAMEWORK_PYTHON_ENV)
    if not python_exe or python_exe == sys.executable:
        # This process already answers for its own interpreter, without a derivation that only holds for venv-shaped
        # prefixes.
        return None
    # ``<venv>/bin/python`` -> ``<venv>/lib/python*/site-packages``.
    exe_path = Path(python_exe)
    if not exe_path.is_absolute():
        return None
    venv_root = exe_path.parent.parent
    if (venv_root / VENV_MARKER).is_file():
        # A real venv's own sys.path also holds what the glob misses: ``.pth`` entries (a ``setup.py develop``
        # checkout) and the host site-packages a ``--system-site-packages`` overlay inherits.
        resolved = _interpreter_sys_path(python_exe)
        if resolved:
            return list(resolved)
    try:
        hits = [str(p) for p in sorted(venv_root.glob("lib/python*/site-packages"))]
    except OSError:
        return None
    # No match means the prefix is not venv-shaped (a system prefix keeps its packages in ``dist-packages``), so the
    # derivation failed and this process is the better answer.
    return hits or None


@functools.lru_cache(maxsize=None)
def _interpreter_sys_path(python_exe: str) -> tuple[str, ...]:
    """The import path ``python_exe`` starts with."""
    proc = subprocess.run(  # nosec B603 - fixed argv, no shell.
        [python_exe, "-c", "import sys; print('\\n'.join(sys.path))"], capture_output=True, text=True
    )
    return tuple(entry for entry in proc.stdout.splitlines() if entry)


def framework_distribution_version(env: Mapping[str, str], framework: str) -> str:
    """Installed version of ``framework`` in the interpreter that serves it: the venv preflight resolved, else this
    process's own (preflight resolved this interpreter, or none); ``""`` when that interpreter has none."""
    return _probe_pkg_version(framework, _framework_site_packages(env, framework))


def _probe_pkg_version(component: str, venv_path: list[str] | None = None) -> str:
    """Best-effort installed-package version for a stack component."""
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
    if venv_path is not None:
        try:
            for found in _im.distributions(path=list(venv_path)):
                name = (found.metadata["Name"] or "").strip().lower().replace("_", "-")
                if name == dist:
                    return (found.version or "").strip()
        except OSError:
            pass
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
    "RESOLVED_FRAMEWORK_ENV",
    "RESOLVED_FRAMEWORK_PYTHON_ENV",
    "framework_distribution_version",
    "pinned_framework_version",
    "detect_code_revision",
]
