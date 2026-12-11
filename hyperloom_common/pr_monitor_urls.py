# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Canonical PR Monitor URLs derived from the KB Store service endpoint."""

from __future__ import annotations

import os
from collections.abc import Mapping

from hyperloom_common.env import knowledge_store_mode


KB_STORE_URL_ENV = "KB_STORE_URL"
PR_MONITOR_MOUNT = "pr-monitor"
DEFAULT_KB_STORE_URL = "https://global.primus-safe.amd.com/knowledge-base"


def kb_store_url(
    value: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return the KB Service URL used by PR Monitor."""

    source = os.environ if env is None else env
    configured = str(value if value is not None else source.get(KB_STORE_URL_ENV, "")).strip().rstrip("/")
    if configured:
        return configured
    return DEFAULT_KB_STORE_URL if knowledge_store_mode(source) == "local" else ""


def pr_monitor_base_url(
    value: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return the co-hosted PR Monitor service root."""

    base = kb_store_url(value, env=env)
    return f"{base}/{PR_MONITOR_MOUNT}" if base else ""


def pr_monitor_mcp_url(
    value: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return ``<KB_STORE_URL>/pr-monitor/mcp/`` with the required slash."""

    base = pr_monitor_base_url(value, env=env)
    return f"{base}/mcp/" if base else ""


__all__ = [
    "DEFAULT_KB_STORE_URL",
    "KB_STORE_URL_ENV",
    "PR_MONITOR_MOUNT",
    "kb_store_url",
    "pr_monitor_base_url",
    "pr_monitor_mcp_url",
]
