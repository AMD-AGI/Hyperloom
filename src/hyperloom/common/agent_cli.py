# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolution of the Codex CLI executable a specialist runs."""

from __future__ import annotations

import shutil
from pathlib import Path

from hyperloom_common.llm.llm_config import AGENT_BACKEND_CODEX


def resolve_codex_executable(explicit: str = "") -> str:
    """Resolve the Codex CLI a specialist subprocess should spawn.

    Order: an explicit path, then ``codex`` on ``$PATH`` (what the runtime
    container installs), then the version-pinned runtime shipped with the Codex
    SDK. The SDK runtime is last so an operator's own installation still wins,
    but present at all so a pod that never ran the npm install can still start a
    specialist.

    Args:
        explicit: Operator-configured path; returned as-is when non-empty.

    Returns:
        The resolved executable path, or ``""`` when no Codex runtime exists —
        the caller reports that instead of spawning a name that cannot run.
    """
    pinned = (explicit or "").strip()
    if pinned:
        return pinned
    on_path = shutil.which(AGENT_BACKEND_CODEX)
    if on_path:
        return on_path
    try:
        # Installed as the ``openai-codex`` SDK's own runtime dependency.
        from codex_cli_bin import bundled_codex_path

        bundled = Path(bundled_codex_path())
    except ImportError:
        return ""
    return str(bundled) if bundled.exists() else ""
