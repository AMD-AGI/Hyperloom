# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolve and invalidate AITER runtime JIT caches without importing AITER.

Callers authorize backup roots. This stdlib-only module owns package discovery,
cache locations, module scope, and the moves into the backup, and can
also be shipped as a standalone file to inference workers.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any


#: What preflight publishes (``hyperloom.common.provenance``): the interpreter that serves the session's framework and
#: the framework it was resolved for. Spelled out here because this file is also shipped alone.
_RESOLVED_FRAMEWORK_ENV = "HYPERLOOM_RESOLVED_FRAMEWORK"
_RESOLVED_FRAMEWORK_PYTHON_ENV = "HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON"


def resolved_vllm_venv() -> Path | None:
    """The venv of the interpreter preflight resolved for vLLM, when it is not this process's: the isolated vLLM venv
    the session serves from, whose aiter is the one the server loads."""
    if os.environ.get(_RESOLVED_FRAMEWORK_ENV, "").strip().lower() != "vllm":
        return None
    python = os.environ.get(_RESOLVED_FRAMEWORK_PYTHON_ENV, "").strip()
    if not python or not Path(python).is_absolute() or python == sys.executable:
        return None
    return Path(python).parent.parent


def resolve_package_root() -> Path | None:
    """Locate AITER without importing it: in the isolated vLLM venv when the session serves from one
    (:func:`resolved_vllm_venv`), else where this process imports it from."""
    venv = resolved_vllm_venv()
    if venv is not None:
        lib = venv / "lib"
        for package_dir in ("site-packages", "dist-packages"):
            for package in sorted(lib.glob(f"python*/{package_dir}/aiter")):
                if package.is_dir():
                    return package
    try:
        spec = importlib.util.find_spec("aiter")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    return None


def resolve_jit_build_dir(package_root: str | Path | None) -> Path | None:
    """Return the runtime's build path, or None when its cache is unavailable.

    Explicit overrides retain whitespace and literal tildes, matching AITER.
    The readonly-package fallback must already exist: AITER's first import
    copies the package cache there, which can reintroduce invalidated modules.
    """
    if package_root is None:
        return None
    if "AITER_JIT_DIR" in os.environ:
        override = os.environ["AITER_JIT_DIR"]
        return Path(override).absolute() / "build" if override else None
    jit = Path(package_root) / "jit"
    if not os.access(jit, os.W_OK):
        jit = Path.home() / ".aiter" / "jit"
        if not jit.is_dir():
            return None
    return jit / "build"


def cpp_itfs_build_dir() -> Path:
    """aiter's cpp_itfs ``BUILD_DIR`` (``csrc/cpp_itfs/utils.py``): ``$AITER_ROOT_DIR/build``, else ``~/.aiter/build``."""
    root = os.environ.get("AITER_ROOT_DIR", "").strip()
    return Path(root) / "build" if root else Path.home() / ".aiter" / "build"


def resolve_serving_context(
    wrapper_override: str | Path | None = None, *, jit_probe_paths: tuple[str, ...] = ()
) -> tuple[Path, Path] | None:
    """Return the package/config root and runtime JIT build directory together.

    An existing wrapper override selects both configs and cache from that tree;
    legacy explicit ``jit/build`` paths are accepted. Otherwise runtime cache
    overrides never relocate package configs. Caller probes are a last resort
    for package discovery, not a fallback for an unavailable runtime cache.
    """
    override = str(wrapper_override).strip() if wrapper_override is not None else ""
    if override and Path(override).is_dir():
        jit = Path(override)
        if jit.name == "build":
            jit = jit.parent
        return jit.parent, jit / "build"
    package = resolve_package_root()
    if package is None:
        for raw in jit_probe_paths:
            jit = Path(raw)
            if jit.is_dir():
                package = jit.parent.parent if jit.name == "build" else jit.parent
                break
    build = resolve_jit_build_dir(package)
    return (package, build) if package is not None and build is not None else None


def _module_scope(modules: tuple[str, ...] | list[str] | None) -> list[str] | None:
    if modules is None:
        return None
    if not isinstance(modules, (tuple, list)) or any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) for name in modules
    ):
        raise ValueError("module scope must be None or a sequence of module stems")
    return list(dict.fromkeys(modules))


def _serving_modules(jit: Path, scope: list[str] | None) -> list[Path]:
    if scope == [] or not jit.exists():
        return []
    return sorted(path for path in jit.iterdir() if path.suffix == ".so" and (scope is None or path.stem in scope))


def _require_regular_modules(modules: list[Path]) -> None:
    if any(not module.is_file() or module.is_symlink() or module.suffix != ".so" for module in modules):
        raise ValueError("AITER serving modules must be regular .so files")


def _move_cache(jit_build: Path, backup_dir: Path, modules: list[Path], record: dict[str, Any]) -> list[str]:
    stamp = time.time_ns()
    backup_path = backup_dir / f"jit_build_{stamp}"
    modules_path = backup_dir / f"jit_modules_{stamp}"
    moved: list[tuple[Path, Path]] = []
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        if any(path.exists() or path.is_symlink() for path in (backup_path, modules_path)):
            raise FileExistsError(f"JIT backup already exists: {backup_path}")
        if record["build_existed"]:
            shutil.move(str(jit_build), str(backup_path))
            moved.append((jit_build, backup_path))
            record["backup_path"] = str(backup_path)
        if modules:
            modules_path.mkdir()
            record["modules_backup_path"] = str(modules_path)
            for module in modules:
                destination = modules_path / module.name
                shutil.move(str(module), str(destination))
                moved.append((module, destination))
    except (OSError, shutil.Error) as exc:
        rollback_errors = []
        for original, saved in reversed(moved):
            try:
                shutil.move(str(saved), str(original))
            except (OSError, shutil.Error) as restore_error:
                rollback_errors.append(str(restore_error))
        record.update(status="failed", error=f"JIT cache invalidation failed: {exc}")
        return rollback_errors
    return []


def invalidate_jit_cache(
    jit_build: str | Path,
    backup_dir: str | Path,
    modules: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Back up build/ and selected top-level .so files before recompilation.

    None selects every module; a tuple selects exact stems; () only moves
    build/. The JSON-compatible record separates module_scope (the requested
    stems) from module_names (the actual backed-up filenames). Expected I/O or
    validation errors return status=failed, including any rollback errors.
    """
    jit_build, backup_dir = Path(jit_build), Path(backup_dir)
    record: dict[str, Any] = {"src": str(jit_build)}
    try:
        # A build-leaf alias is refused: module cleanup works on the lexical parent, not the resolved leaf.
        if jit_build.name != "build" or jit_build.is_symlink():
            raise ValueError(f"JIT build leaf must be named build and must not be a symlink: {jit_build}")
        scope = _module_scope(modules)
        serving = _serving_modules(jit_build.parent, scope)
        _require_regular_modules(serving)
        build_existed = jit_build.exists()
        if build_existed and not jit_build.is_dir():
            raise ValueError(f"JIT build path must be a directory: {jit_build}")
        if backup_dir.resolve().is_relative_to(jit_build.resolve()):
            raise ValueError("JIT backup directory must not be inside the build directory")
        record.update(
            status="ok" if build_existed or serving else "clean",
            build_existed=build_existed,
            module_scope=scope,
            module_names=[module.name for module in serving],
        )
        if build_existed or serving:
            rollback_errors = _move_cache(jit_build, backup_dir, serving, record)
            if record["status"] == "failed":
                record["rollback_errors"] = rollback_errors
    except (OSError, shutil.Error, ValueError, RuntimeError) as exc:
        record.update(status="failed", error=f"JIT cache invalidation failed: {exc}", rollback_errors=[])
    return record
