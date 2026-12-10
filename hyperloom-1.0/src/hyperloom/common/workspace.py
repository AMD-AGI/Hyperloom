# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a run keeps its files: the operator's workspace root and the current session directory."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from hyperloom_common.paths import user_data_path

log = logging.getLogger(__name__)

DEFAULT_SESSION_DIR = Path("/workspace/hyperloom")
ENV_USER_DATA_PATH = "USER_DATA_PATH"
POD_LOCAL_WORKSPACE = Path("/workspace")
ENV_CURRENT_SESSION_DIR = "INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR"

# One-shot guard so the "USER_DATA_PATH unset" fallback warning fires at most once per process (workspace_root() is on
# a hot path).
_WARNED_NO_USER_DATA = False


def default_workspace_root() -> Path:
    """The workspace to use when ``$USER_DATA_PATH`` is unset."""
    # The nearest *existing* ancestor decides: os.access is False for a path that does not exist yet, which would
    # divert root off a /workspace it can create.
    probe = POD_LOCAL_WORKSPACE
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if os.access(probe, os.W_OK):
        return DEFAULT_SESSION_DIR
    return Path.cwd() / "session"


def workspace_root() -> Path:
    """Operator-facing workspace root: ``$USER_DATA_PATH``, else :func:`default_workspace_root`."""
    global _WARNED_NO_USER_DATA
    user_data = user_data_path()
    if user_data:
        return user_data
    if not _WARNED_NO_USER_DATA:
        _WARNED_NO_USER_DATA = True
        log.warning(
            "%s is not set; falling back to %s. All session/run artefacts "
            "will be written there, NOT to an operator-chosen location. "
            "Export %s to the intended workspace root before launching to "
            "avoid silently writing to the default.",
            ENV_USER_DATA_PATH,
            default_workspace_root(),
            ENV_USER_DATA_PATH,
        )
    return default_workspace_root()


def session_dir() -> Path:
    """Absolute session directory for the current run."""
    pinned = os.environ.get(ENV_CURRENT_SESSION_DIR)
    if pinned:
        return Path(pinned)
    return workspace_root()


__all__ = [
    "DEFAULT_SESSION_DIR",
    "ENV_CURRENT_SESSION_DIR",
    "ENV_USER_DATA_PATH",
    "default_workspace_root",
    "session_dir",
    "workspace_root",
]
