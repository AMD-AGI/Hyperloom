# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Filesystem roots the environment names for every package: the workspace root and the per-user cache root."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def user_data_path(env: Mapping[str, str] | None = None) -> Path | None:
    """``$USER_DATA_PATH`` with a leading ``~`` expanded; ``None`` when it is unset or blank."""
    raw = ((os.environ if env is None else env).get("USER_DATA_PATH") or "").strip()
    return Path(raw).expanduser() if raw else None


def user_cache_root(env: Mapping[str, str] | None = None) -> Path:
    """``$XDG_CACHE_HOME`` when it is an absolute path, else ``~/.cache`` (the XDG spec ignores a relative one)."""
    raw = ((os.environ if env is None else env).get("XDG_CACHE_HOME") or "").strip()
    return Path(raw) if os.path.isabs(raw) else Path("~/.cache").expanduser()


__all__ = ["user_cache_root", "user_data_path"]
