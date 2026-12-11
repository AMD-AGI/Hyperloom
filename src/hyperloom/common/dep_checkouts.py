# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where install.sh put the open-source dependency checkouts (GEAK, TraceLens, the InferenceSuite tools)."""

from __future__ import annotations

import os
from pathlib import Path

ENV_CACHE_DIR = "HYPERLOOM_CACHE_DIR"
ENV_REPO_ROOT = "REPO_ROOT"


def repo_root() -> Path:
    """``$REPO_ROOT``, else the root ``runtime_env_repo_root`` in the installers' ``runtime_env.sh`` picks.

    A source checkout is the directory holding ``pyproject.toml`` above ``src/``; a packaged install (the wheel in
    site-packages) is the directory holding the ``hyperloom`` package. Deriving it from this file, not the working
    directory, makes a process started elsewhere (a hosted run's MB entry) find what install.sh made.
    """
    configured = os.environ.get(ENV_REPO_ROOT, "").strip()
    if configured:
        return Path(configured)
    package_parent = Path(__file__).resolve().parents[2]
    source_root = package_parent.parent
    return source_root if (source_root / "pyproject.toml").is_file() else package_parent


def deps_cache_root() -> Path:
    """Writable cache root for dependency checkouts: ``$HYPERLOOM_CACHE_DIR``, else ``<repo root>/.cache``."""
    configured = os.environ.get(ENV_CACHE_DIR, "").strip()
    return Path(configured) if configured else repo_root() / ".cache"


def _dir_mtime(p: Path) -> float:
    """``p``'s mtime, or ``0.0`` if it vanished mid-resolution (race-safe)."""
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def resolve_dep_dir(name: str, env_var: str | None = None) -> Path:
    """``$env_var``, else the newest per-revision ``<cache>/<name>@<sha>`` install.sh cloned, else ``<cache>/<name>``."""
    if env_var:
        override = os.environ.get(env_var, "").strip()
        if override:
            return Path(override)
    root = deps_cache_root()
    pinned = [p for p in root.glob(f"{name}@*") if p.is_dir()]
    if pinned:
        return max(pinned, key=_dir_mtime)
    return root / name


def resolve_e2e_runner() -> str:
    """GEAK's ``run_e2e.py``: ``$GEAK_E2E_RUNNER``, else ``interface/run_e2e.py`` in the GEAK checkout."""
    runner = os.environ.get("GEAK_E2E_RUNNER", "").strip()
    if runner and Path(runner).is_file():
        return runner
    candidate = resolve_dep_dir("GEAK", "GEAK_ROOT") / "interface" / "run_e2e.py"
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError(
        "e2e runner not found. Set GEAK_E2E_RUNNER to "
        "<GEAK checkout>/interface/run_e2e.py (the installer exports it), "
        "or set GEAK_ROOT/HYPERLOOM_CACHE_DIR."
    )


def tracelens_root() -> Path:
    """TraceLens checkout root, via :func:`resolve_dep_dir` (``$TRACELENS_ROOT`` else newest ``TraceLens@<sha>`` else bare)."""
    return resolve_dep_dir("TraceLens", "TRACELENS_ROOT")


def tracelens_arch_json(tracelens_root: Path, platform: str) -> Path:
    """The arch JSON a TraceLens checkout keeps for ``platform``, named by the upper-case GPU label."""
    return tracelens_root / "TraceLens" / "Agent" / "Analysis" / "utils" / "arch" / f"{platform.strip().upper()}.json"
