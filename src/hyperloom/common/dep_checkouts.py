# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where install.sh put the open-source dependency checkouts (the InferenceSuite tools)."""

from __future__ import annotations

import os
from pathlib import Path

ENV_CACHE_DIR = "HYPERLOOM_CACHE_DIR"
ENV_REPO_ROOT = "REPO_ROOT"


def repo_root() -> Path:
    """``$REPO_ROOT``, else the root ``runtime_env_repo_root`` in the installers' ``runtime_env.sh`` picks.

    A source checkout is the directory holding ``pyproject.toml`` above ``src/``; a packaged install (the wheel in
    site-packages) is the directory holding the ``hyperloom`` package. Deriving it from this file, not the working
    directory, makes a process started elsewhere (a hosted run's session entry) find what install.sh made.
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


def resolve_dep_dir(name: str, env_var: str) -> Path:
    """``$env_var``, else ``<cache>/<name>``, where install.sh put it."""
    override = os.environ.get(env_var, "").strip()
    return Path(override) if override else deps_cache_root() / name
