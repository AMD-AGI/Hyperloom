# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Codex Agent SDK loading and gateway settings for Hyperloom's OpenAI-side runners."""

from __future__ import annotations

import importlib.metadata
import json
import os
from collections.abc import Mapping
from typing import Any

from hyperloom_common.llm.codex_provider import CodexProviderConfig, codex_provider_config
from hyperloom_common.llm.llm_config import LLMConfigError
from hyperloom_common.llm.reasoning_effort import gateway_reasoning_effort, resolve_reasoning_effort

# Name Codex records the gateway under in its own TOML config.
CODEX_PROVIDER_NAME = "hyperloom"

# Config overrides every Codex run carries. ``features.memories=false`` keeps a run from carrying state between
# tasks. ``web_search="disabled"`` withholds Codex's hosted web_search tool: a gateway cannot replay its server-side
# tool results, so the request after a search fails with a 400 and the run crashes.
CODEX_BASE_OVERRIDES = ("features.memories=false", 'web_search="disabled"')


class CodexSessionUnavailableError(RuntimeError):
    """Raised when the Codex SDK is missing or its configuration is unusable."""


def load_codex_sdk() -> Any:
    """Import ``openai_codex`` lazily and return the module."""
    try:
        import openai_codex
    except ImportError as exc:
        raise CodexSessionUnavailableError(
            "openai_codex is not installed; install the Codex SDK "
            "(pip install 'hyperloom-inference_optimizer[llm]') before running a Codex session"
        ) from exc
    return openai_codex


def codex_sdk_version() -> str:
    """The installed Codex SDK's version, whose app-server binary ships with it; empty when it is not installed."""
    try:
        return importlib.metadata.version("openai-codex")
    except importlib.metadata.PackageNotFoundError:
        return ""


def resolve_codex_provider_config(*, env: dict[str, str] | None = None) -> CodexProviderConfig:
    """Resolve env-backed ``model_providers`` settings for the Codex gateway, ``env`` overlaid on the process's."""
    source = {**os.environ, **(env or {})}
    try:
        return codex_provider_config(source, provider=CODEX_PROVIDER_NAME)
    except LLMConfigError as exc:
        raise CodexSessionUnavailableError(f"Codex gateway is not configured: {exc}") from exc


def reasoning_effort_overrides(source: Mapping[str, str]) -> tuple[str, ...]:
    """Run at the operator's effort, as the gateway can name it (``xhigh`` for ``max``); unset leaves Codex's own."""
    effort = gateway_reasoning_effort(resolve_reasoning_effort(source, default=""))
    return (f"model_reasoning_effort={json.dumps(effort)}",) if effort else ()


__all__ = [
    "CODEX_BASE_OVERRIDES",
    "CODEX_PROVIDER_NAME",
    "CodexSessionUnavailableError",
    "codex_sdk_version",
    "load_codex_sdk",
    "reasoning_effort_overrides",
    "resolve_codex_provider_config",
]
