# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``model_providers`` overrides that point a Codex app-server at the OpenAI-compatible gateway.

Hyperloom's and Forge's Codex sessions both build them here, from :func:`llm_config.resolve_openai_client_config`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from hyperloom_common.llm.llm_config import LLMConfigError, resolve_openai_client_config
from hyperloom_common.llm.llm_headers import parse_unexpanded_headers

# TOML bare-key charset.
_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_EXACT_ENV_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
#: The prefix of the child-only variables that hold the header values of a Codex provider.
PRIVATE_HEADER_ENV_PREFIX = "HYPERLOOM_CODEX_HTTP_HEADER_"


@dataclass(frozen=True)
class CodexProviderConfig:
    """Secret-safe provider settings for one Codex child process: its config overrides name variables, and
    ``env_additions`` are the child-only variables holding header values the operator's environment does not."""

    overrides: tuple[str, ...]
    env_additions: tuple[tuple[str, str], ...] = field(default=(), repr=False)


def toml_string(value: str) -> str:
    """``value`` as a TOML basic string, for a Codex ``-c key=value`` override or its ``config.toml``: JSON's string
    syntax with every character past ASCII kept as it is, since JSON escapes one past the Basic Multilingual Plane as
    a surrogate pair, which TOML refuses."""
    return json.dumps(value, ensure_ascii=False)


def _private_header_env_name(index: int, *, source: Mapping[str, str], additions: Mapping[str, str]) -> str:
    """Return a generated child-only variable name that cannot overwrite input."""
    base = f"{PRIVATE_HEADER_ENV_PREFIX}{index}"
    candidate = base
    suffix = 1
    while candidate in source or candidate in additions:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def codex_provider_config(source: Mapping[str, str], *, provider: str) -> CodexProviderConfig:
    """Point Codex's ``provider`` at the gateway ``source`` configures with ``OPENAI_BASE_URL``, ``OPENAI_API_KEY``
    and ``OPENAI_CUSTOM_HEADERS``.

    No secret is copied into the overrides: the key is read from ``OPENAI_API_KEY`` and each header from a variable
    (``env_http_headers``), the one its value references when it is exactly ``${NAME}``.

    Raises:
        LLMConfigError: When the base URL or the key is unset, or a header name is not a TOML bare key.
    """
    config = resolve_openai_client_config(env=source)
    if not config.base_url:
        raise LLMConfigError("OPENAI_BASE_URL is not set; Codex needs an explicit OpenAI-compatible gateway")
    overrides = [
        f"model_provider={toml_string(provider)}",
        f"model_providers.{provider}.name={toml_string(provider)}",
        f"model_providers.{provider}.base_url={toml_string(config.base_url)}",
        f"model_providers.{provider}.wire_api={toml_string('responses')}",
        f"model_providers.{provider}.env_key={toml_string('OPENAI_API_KEY')}",
    ]
    raw_headers = parse_unexpanded_headers(source.get("OPENAI_CUSTOM_HEADERS"))
    env_additions: dict[str, str] = {}
    for index, (header, value) in enumerate(config.default_headers.items()):
        if not _TOML_BARE_KEY_RE.match(header):
            raise LLMConfigError(f"gateway header name {header!r} is not a valid Codex config key")
        env_reference = _EXACT_ENV_REF_RE.fullmatch(raw_headers.get(header, ""))
        referenced_name = env_reference.group(1) if env_reference is not None else ""
        if referenced_name and source.get(referenced_name) == value:
            header_env_name = referenced_name
        else:
            header_env_name = _private_header_env_name(index, source=source, additions=env_additions)
            env_additions[header_env_name] = value
        overrides.append(f"model_providers.{provider}.env_http_headers.{header}={toml_string(header_env_name)}")
    return CodexProviderConfig(overrides=tuple(overrides), env_additions=tuple(env_additions.items()))


__all__ = ["PRIVATE_HEADER_ENV_PREFIX", "CodexProviderConfig", "codex_provider_config", "toml_string"]
