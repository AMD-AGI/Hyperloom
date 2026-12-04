# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared provenance builder, and the probe that reads an interpreter's distribution closure."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import gzip
import re
import subprocess  # nosec B404 - best-effort, guarded provenance probes only.
import sys
from importlib import metadata as _im
from pathlib import Path
from typing import Any, Mapping

from hyperloom_common.coerce import to_int
from hyperloom_common.gpu_card import session_gfx

from hyperloom.common.outside_facts import ENV_CONC, ENV_EP, ENV_ISL, ENV_MAX_MODEL_LEN, ENV_OSL, ENV_TP

log = logging.getLogger(__name__)

PROVENANCE_VERSION = 1

# Env var priority per stack component (operator pins beat auto-detect).
_STACK_FINGERPRINT_ENVS: dict[str, tuple[str, ...]] = {
    "rocm": ("ROCM_VERSION", "HIP_VERSION"),
    # ``AITER_REF`` is the tag ``install_baremetal.sh`` resolved and persisted to ``.env``; it is the only one of the
    # three anything in this repo actually writes, and it reaches the KB even on the isolated vLLM path, where aiter
    # lives in the framework venv and no in-process probe can see it.
    "aiter": ("AITER_COMMIT", "AITER_VERSION", "AITER_REF"),
    "sglang": ("SGLANG_VERSION", "SGL_VERSION"),
    "vllm": ("VLLM_VERSION",),
    # Probe-only: no env var pins torch, and inventing one nothing writes would be a pin that never fires. It is
    # recorded because the torch build selects Kineto's GPU backend, which decides whether a trace has any kernel.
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
# either way, because ``_derive_runtime_paths`` also puts that root at the head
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

#: Runtime-arch overrides only. ``PYTORCH_ROCM_ARCH`` is deliberately absent:
#: it names the archs a wheel is *compiled* for, not the installed device, and
#: ``enablement/runtime/targeted_build.py`` sets it for exactly that purpose.
_GFX_ENVS = ("HYPERLOOM_GFX_ARCH", "GFX_ARCH")
_GRAPH_MODE_ENVS = ("HYPERLOOM_GRAPH_MODE", "GRAPH_MODE")
_SERVER_ARGS_ENVS = ("HYPERLOOM_SERVER_ARGS", "SERVER_ARGS")
_IMAGE_ENVS = ("HYPERLOOM_IMAGE", "CONTAINER_IMAGE", "IMAGE")
_CODE_REV_ENVS = ("HYPERLOOM_CODE_REVISION", "HYPERLOOM_GIT_SHA")

_GFX_RE = re.compile(r"gfx\d+[a-z0-9]*", re.IGNORECASE)
_CONTAINER_ID_RE = re.compile(r"[0-9a-f]{12,64}")
_PID1_CGROUP = Path("/proc/1/cgroup")


def _env_first(env: Mapping[str, str], *names: str) -> str | None:
    """Return the first set, non-empty (stripped) env value among ``names``."""
    for n in names:
        v = (env.get(n) or "").strip()
        if v:
            return v
    return None


def _arg_first(args: Any, *names: str) -> Any:
    """Return the first present, non-empty attribute of ``args`` among ``names``."""
    if args is None:
        return None
    for n in names:
        v = getattr(args, n, None)
        if v is not None and v != "":
            return v
    return None


def detect_gfx_arch(env: Mapping[str, str]) -> str | None:
    """The gfx arch (e.g. ``gfx950``) to record: an operator override, else the session card's; ``None`` for neither."""
    raw = _env_first(env, *_GFX_ENVS)
    if raw:
        m = _GFX_RE.search(raw)
        return m.group(0).lower() if m else raw
    return session_gfx(env) or None


def detect_graph_mode(env: Mapping[str, str]) -> str | None:
    """Return the graph-execution mode hint (``graph_capture``/``eager``/...)."""
    return _env_first(env, *_GRAPH_MODE_ENVS)


def _read_first_line(path: Path) -> str:
    """First non-empty stripped line of a file, or ``""`` when unreadable."""
    try:
        if not path.exists():
            return ""
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s:
                return s
    except OSError:
        return ""
    return ""


def detect_stack_fingerprint(env: Mapping[str, str], *, probe: bool = True) -> dict[str, str]:
    """Best-effort stack fingerprint: env -> rocm marker -> installed pkg."""
    out: dict[str, str] = {}
    for component, env_vars in _STACK_FINGERPRINT_ENVS.items():
        val = _env_first(env, *env_vars) or ""
        if not val and probe and component == "rocm":
            for marker in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-utils"):
                v = _read_first_line(Path(marker))
                if v:
                    val = v
                    break
        if not val and probe:
            val = _probe_pkg_version(component, _framework_site_packages(env, component))
        out[component] = val or "unknown"
    return out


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
    if (venv_root / "pyvenv.cfg").is_file():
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


_CLOSURE_PROBE_TIMEOUT_SEC = 120

#: One invocation returns both the closure and the assertion set; the adapters'
#: own helper makes the same shape of call one package at a time.
_CLOSURE_PROBE_SCRIPT = (
    "import json,sys\n"
    "import importlib.metadata as m\n"
    "d={}\n"
    "for dist in m.distributions():\n"
    "    name=(dist.metadata['Name'] if dist.metadata else '') or ''\n"
    "    if name:\n"
    "        d[name]=dist.version or ''\n"
    "print(json.dumps({'interpreter_tag': sys.version.split()[0], 'interpreter': sys.executable, "
    "'distributions': d}))\n"
)


def probe_environment_closure(
    interpreter: str,
    *,
    env: Mapping[str, str],
    packages: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, str]]:
    """Observe the distribution closure of ``interpreter`` and the versions of ``packages`` in it.

    Args:
        interpreter: The interpreter the server ran.
        env: The environment the server was launched into, composed by
            the caller. It is what the probe runs under, because a ``PYTHONPATH``
            the launch saw and the probe does not yields a closure that is
            missing distributions the server actually depended on.
        packages: Names to lift into the assertion map.

    Returns:
        ``(closure, versions of packages)``; both empty when
        the probe cannot run or returns nothing.
    """
    if not interpreter:
        return {}, {}
    env = dict(env)
    try:
        completed = subprocess.run(  # nosec B603 - argv-only, no shell.
            [interpreter, "-c", _CLOSURE_PROBE_SCRIPT],
            capture_output=True,
            text=True,
            env=env,
            timeout=_CLOSURE_PROBE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        log.debug("environment closure probe failed to spawn", exc_info=True)
        return {}, {}
    if completed.returncode != 0:
        return {}, {}
    try:
        payload = json.loads(completed.stdout or "{}")
    except ValueError:
        return {}, {}
    distributions = {str(k): str(v) for k, v in (payload.get("distributions") or {}).items()}
    if not distributions:
        return {}, {}
    closure = {
        "interpreter_tag": str(payload.get("interpreter_tag") or ""),
        "interpreter": str(payload.get("interpreter") or ""),
        "distributions": distributions,
    }
    lowered = {name.lower().replace("-", "_"): version for name, version in distributions.items()}
    assertions = {
        pkg: lowered[pkg.lower().replace("-", "_")] for pkg in packages if pkg.lower().replace("-", "_") in lowered
    }
    return closure, assertions


#: Kineto names its GPU backend in the trace's top-level metadata, which PyTorch writes ahead of ``traceEvents``, so
#: only the head of the file is read rather than the whole (often multi-hundred-MB) event array.
_KINETO_BACKEND_RE = re.compile(r"\"(rocprofiler-sdk|roctracer)_version\"\s*:\s*\"?([0-9][0-9.]*)\"?")
_TRACE_HEAD_BYTES = 65536


def detect_kineto_backend(trace_path: str | Path) -> str:
    """The GPU backend Kineto recorded a trace with, e.g. ``rocprofiler-sdk 1.3``, or ``""`` when unreadable.

    The torch build selects this backend and the trace is the only place that states it outright; an unreadable trace
    yields empty rather than a guess, because this is recorded as provenance.
    """
    path = Path(trace_path)
    if path.is_dir():
        # Profile executors record the workspace, not the file; the backend is named inside the trace.
        traces = sorted(path.glob("*.trace.json.gz")) or sorted(path.glob("*.trace.json"))
        if not traces:
            return ""
        path = traces[-1]
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as handle:
            head = handle.read(_TRACE_HEAD_BYTES)
    except (OSError, EOFError, gzip.BadGzipFile):
        return ""
    found = _KINETO_BACKEND_RE.search(head.decode("utf-8", errors="replace"))
    return f"{found.group(1)} {found.group(2)}" if found else ""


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
    return _env_first(env, *_CODE_REV_ENVS) or ""


def _cgroup_container_image() -> str | None:
    """``unknown@<12 hex>`` from the docker/containerd container id in PID 1's cgroup, else ``None``."""
    try:
        lines = _PID1_CGROUP.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        if "docker" in line or "containerd" in line:
            m = _CONTAINER_ID_RE.search(line)
            if m:
                return f"unknown@{m.group(0)[:12]}"
    return None


def detect_image(env: Mapping[str, str], *, probe: bool = True) -> str | None:
    """Container image from env vars or (when ``probe``) marker files, then the container id in PID 1's cgroup."""
    val = _env_first(env, *_IMAGE_ENVS)
    if val:
        return val
    if not probe:
        return None
    for marker in ("/etc/podinfo/image", "/etc/hyperloom-image"):
        v = _read_first_line(Path(marker))
        if v:
            return v
    return _cgroup_container_image()


def _server_args_list(args: Any, env: Mapping[str, str]) -> list[str]:
    """Normalize server args (from args attr or env) into a list of tokens."""
    raw = _arg_first(args, "server_args", "extra_server_args")
    if raw is None:
        raw = _env_first(env, *_SERVER_ARGS_ENVS)
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw]
    return str(raw).split()


def server_args_hash(server_args: list[str]) -> str:
    """Stable sha256 over the ordered server-arg tokens (``""`` when empty)."""
    if not server_args:
        return ""
    joined = "\n".join(str(x) for x in server_args)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def build_provenance(
    args: Any = None,
    *,
    env: Mapping[str, str] | None = None,
    probe: bool = True,
) -> dict[str, Any]:
    """Assemble the shared provenance block."""
    env = os.environ if env is None else env

    model_path = _arg_first(args, "model_path", "model")
    model_path = str(model_path) if model_path else None
    model_name = _arg_first(args, "model_display_name", "model_name")
    if not model_name and model_path:
        model_name = Path(model_path).name
    model_name = str(model_name) if model_name else None

    server_args = _server_args_list(args, env)
    gpu_type = _arg_first(args, "gpu_type") or _env_first(env, "TARGET_GPU_TYPE", "GPU_TYPE")

    return {
        "provenance_version": PROVENANCE_VERSION,
        # model identity
        "model_name": model_name,
        "model_path": model_path,
        "model_revision": _arg_first(args, "model_revision") or _env_first(env, "MODEL_REVISION"),
        # framework / stack
        "framework": (_arg_first(args, "framework") or _env_first(env, "FRAMEWORK")),
        "code_revision": detect_code_revision(env, probe=probe),
        "stack_fingerprint": detect_stack_fingerprint(env, probe=probe),
        "image": detect_image(env, probe=probe),
        # hardware / parallelism / graph
        "gpu_type": gpu_type,
        "gfx_arch": detect_gfx_arch(env),
        "tp": to_int(_arg_first(args, "tp") or _env_first(env, ENV_TP)),
        "ep": to_int(_arg_first(args, "ep") or _env_first(env, ENV_EP)),
        "graph_mode": (_arg_first(args, "graph_mode") or detect_graph_mode(env)),
        # dtype / workload
        "dtype": (_arg_first(args, "precision", "dtype") or _env_first(env, "PRECISION")),
        "concurrency": to_int(_arg_first(args, "conc", "concurrency") or _env_first(env, ENV_CONC, "CONCURRENCY")),
        "isl": to_int(_arg_first(args, "isl") or _env_first(env, ENV_ISL)),
        "osl": to_int(_arg_first(args, "osl") or _env_first(env, ENV_OSL)),
        "max_model_len": to_int(_arg_first(args, "max_model_len") or _env_first(env, ENV_MAX_MODEL_LEN)),
        # full server args + fingerprint
        "server_args": server_args,
        "server_args_hash": server_args_hash(server_args),
    }


__all__ = [
    "PROVENANCE_VERSION",
    "RESOLVED_FRAMEWORK_ENV",
    "RESOLVED_FRAMEWORK_PYTHON_ENV",
    "build_provenance",
    "server_args_hash",
    "detect_gfx_arch",
    "detect_graph_mode",
    "detect_stack_fingerprint",
    "framework_distribution_version",
    "detect_code_revision",
    "detect_image",
    "probe_environment_closure",
]
