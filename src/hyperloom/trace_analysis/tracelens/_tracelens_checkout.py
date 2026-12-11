# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The TraceLens checkout a run analyses with: where it lives, and the gateway and budget it is allowed."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path

import httpx

from hyperloom_common.llm.llm_config import (
    AGENT_BACKEND_CLAUDE,
    LLMConfigError,
    get_anthropic_client,
    resolve_forge_llm_model,
)

from ._io_utils import append_log

log = logging.getLogger(__name__)


#: Timeout in seconds of the GPU arch microbenchmark.
ARCH_BENCHMARK_TIMEOUT_S = 600


def _is_safe_litellm_gateway() -> bool:
    """True when the Claude SDK targets a strict LiteLLM-style gateway (#574).

    Detected via the SDK's ``ANTHROPIC_BASE_URL`` / ``OPENAI_BASE_URL`` host;
    other backends are left alone. A deployment fronting the gateway on a
    hostname with no protocol marker names it in
    ``HYPERLOOM_STRICT_GATEWAY_MARKERS``.
    """
    base_url = (os.environ.get("ANTHROPIC_BASE_URL", "") or os.environ.get("OPENAI_BASE_URL", "")).lower()
    # Generic protocol markers by default (no operator/brand strings shipped);
    # a specific deployment can add its own gateway host substrings via
    # HYPERLOOM_STRICT_GATEWAY_MARKERS (comma-separated).
    markers = tuple(
        m.strip().lower()
        for m in os.environ.get("HYPERLOOM_STRICT_GATEWAY_MARKERS", "litellm,llm-proxy").split(",")
        if m.strip()
    )
    return any(m in base_url for m in markers)


def _fetch_gateway_model_ids() -> set[str]:
    """The lower-cased model ids the gateway lists; empty, with a warning, when it cannot be asked.

    The request goes out through the same client as every other Anthropic call, so it carries the
    gateway's credential and its ``ANTHROPIC_CUSTOM_HEADERS``.
    """
    try:
        with get_anthropic_client(timeout=10.0) as client:  # type: ignore[attr-defined]
            response = client.get("v1/models")
            response.raise_for_status()
            rows = response.json().get("data", [])
    except (LLMConfigError, httpx.HTTPError, ValueError, AttributeError) as exc:
        log.warning("tracelens: could not read the gateway's model list (%r); the model id is sent unchanged", exc)
        return set()
    return {str(row["id"]).lower() for row in rows if isinstance(row, dict) and row.get("id")}


def _resolve_tracelens_model() -> str:
    """Resolve the Claude model (:func:`resolve_forge_llm_model`) to the id the gateway serves (#574).

    A Claude id on a strict SAFE/LiteLLM gateway must match an id the gateway
    lists exactly, and the gateway mixes forms (``claude-opus-5.5`` beside
    ``claude-opus-4-7``). The id is sent as given when listed; otherwise its
    dash form and its dot form are tried, and an id in none of them, or from a
    gateway that lists nothing, is sent unchanged. Other families keep the raw
    id.

    Returns:
        The model id to pass to the SDK.
    """
    raw = resolve_forge_llm_model(AGENT_BACKEND_CLAUDE)
    if not _is_safe_litellm_gateway() or not raw.lower().startswith("claude"):
        return raw
    listed = _fetch_gateway_model_ids()
    lowered = raw.lower()
    for candidate in (lowered, lowered.replace(".", "-"), re.sub(r"(?<=\d)-(?=\d)", ".", lowered)):
        if candidate in listed:
            return candidate
    return raw


def run_command(
    cmd: list[str],
    *,
    cwd: Path | None,
    log_path: Path,
    timeout_s: int,
    env: dict[str, str] | None = None,
) -> int:
    """Run a subprocess, tee its output to a log, and return the exit code.

    Args:
        cmd: Command and arguments to execute.
        cwd: Working directory, or ``None`` to inherit the current one.
        log_path: Log file the command line and output are appended to.
        timeout_s: Subprocess timeout in seconds.
        env: Optional environment for the child process.

    Returns:
        The process return code.
    """
    append_log(log_path, f"$ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
    )
    append_log(log_path, proc.stdout or "")
    append_log(log_path, f"[exit_code] {proc.returncode}")
    return proc.returncode


def _tracelens_checkout_complete(tl_root: Path) -> bool:
    """A checkout is usable when it has TraceLens metadata or the skill tree.

    A real checkout normally has ``.git`` (which may be a file in worktrees),
    but tests and copied source bundles can be valid without VCS metadata. The
    TraceLens skill file is the runtime contract this wrapper needs before pip
    install and analysis, so accept that layout too.
    """
    if (tl_root / ".git").exists():
        return True
    return (tl_root / "TraceLens/Agent/Analysis/skills/analysis-orchestrator/SKILL.md").exists()
