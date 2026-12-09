# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pre-launch LLM credential and endpoint validation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from hyperloom.common.preflight import PreflightRefused, exit_on_refusal
from hyperloom_common.llm.llm_config import (
    ANTHROPIC_SYNTHESIZABLE_KEY_ENVS,
    CLAUDE_OAUTH_TOKEN_ENV,
    DEFAULT_ANTHROPIC_BASE_URL,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    anthropic_synthesizable_key,
    credential_shape_conflict,
    has_anthropic_credential,
    has_usable_provider_side,
    normalize_anthropic_base_url,
)

from .preflight_env import _resolve_dotenv_file

# AMD Claude allowlist, ordered best-first: on a catalog miss preflight walks this tuple and takes the first id the
# gateway actually serves, so the order is the fallback ladder.
_CLAUDE_ALLOWED_MODELS = (
    DEFAULT_CLAUDE_MODEL,
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
)

# Codex-side counterpart, also ordered best-first.
_CODEX_FALLBACK_MODELS = (
    DEFAULT_CODEX_MODEL,
    "gpt-5.6-sol",
    "gpt-5.5",
    "gpt-5.4",
)

# Catalog probe retry delays: sleep N seconds before attempt i+1; the length is the retry count after the initial
# attempt.
_CATALOG_RETRY_DELAYS_SEC = (1.0, 3.0, 5.0)


def _has_claude_oauth_token() -> bool:
    """True when a ``claude setup-token`` subscription credential is exported."""
    return bool(os.environ.get(CLAUDE_OAUTH_TOKEN_ENV, "").strip())


def resolve_llm_endpoints() -> tuple[str, str]:
    """Resolve ``(anthropic_base_url, openai_base_url)`` for split entrypoints."""
    openai_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    anthropic_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip()

    if not anthropic_url and has_anthropic_credential():
        anthropic_url = DEFAULT_ANTHROPIC_BASE_URL
    if not openai_url and os.environ.get("OPENAI_API_KEY"):
        openai_url = DEFAULT_OPENAI_BASE_URL
    return anthropic_url, openai_url


def write_claude_config() -> None:
    """Point ``~/.claude/config.json`` at the Anthropic side this environment configures.

    The one writer of that file: preflight runs it, and so does ``install_kernel_tools.sh``.
    """
    _reset_claude_config_to_upstream(anthropic_synthesizable_key(), resolve_llm_endpoints()[0])


def _reset_claude_config_to_upstream(primary_api_key: str, anthropic_base_url: str) -> None:
    """Point ``~/.claude/config.json`` ``customApiUrl`` at the upstream gateway."""
    import json as _json

    anthropic_base_url = normalize_anthropic_base_url(anthropic_base_url)
    if not anthropic_base_url:
        return
    oauth_token = os.environ.get(CLAUDE_OAUTH_TOKEN_ENV, "").strip()
    if oauth_token and primary_api_key.strip() == oauth_token:
        # primaryApiKey is an API-credits credential; persisting the subscription token here would move the run off
        # the Max/Pro plan onto API billing.
        print(
            "Refusing to write CLAUDE_CODE_OAUTH_TOKEN into "
            "~/.claude/config.json primaryApiKey (subscription credential)"
        )
        primary_api_key = ""
    if oauth_token and not anthropic_synthesizable_key():
        # Subscription mode: the token is only valid against Anthropic itself, so writing customApiUrl would point the
        # CLI away from the endpoint that accepts it.
        print("Subscription token in use; ~/.claude/config.json left alone")
        return
    claude_config_path = Path.home() / ".claude" / "config.json"
    config_data: dict = {}
    if claude_config_path.exists():
        try:
            config_data = _json.loads(claude_config_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            config_data = {}
        current_url = config_data.get("customApiUrl", "")
        if current_url == anthropic_base_url:
            print("~/.claude/config.json already points at upstream")
            return

    config_data.setdefault("theme", "dark")
    config_data.setdefault("hasCompletedOnboarding", True)
    if primary_api_key:
        config_data["primaryApiKey"] = primary_api_key
    elif "primaryApiKey" not in config_data:
        config_data["primaryApiKey"] = ""
    config_data["customApiUrl"] = anthropic_base_url
    claude_config_path.parent.mkdir(parents=True, exist_ok=True)
    claude_config_path.write_text(
        _json.dumps(config_data, indent=2) + "\n",
        encoding="utf-8",
    )
    claude_config_path.chmod(0o600)
    print(f"Updated ~/.claude/config.json customApiUrl -> {anthropic_base_url}")


def _reject_cross_provider_pairing() -> None:
    """Raise :class:`PreflightRefused` unless the credentials form one of the three legal shapes."""
    offender = credential_shape_conflict()
    if not offender:
        return
    raise PreflightRefused(
        f"\nERROR: Conflicting LLM credentials: {offender}.\n\n"
        "Hyperloom never borrows one provider's key or endpoint for the other. "
        "Configure exactly ONE of:\n"
        "  1. Anthropic side only:\n"
        "       export ANTHROPIC_BASE_URL=...  ANTHROPIC_API_KEY=...\n"
        "  2. OpenAI side only:\n"
        "       export OPENAI_BASE_URL=...     OPENAI_API_KEY=...\n"
        "  3. Both sides, each with its own base URL and key.\n"
        "Leaving a side unset simply disables the features that speak its "
        "protocol.\n\n"
        "Values are read from the shell AND from the repo .env, so a variable "
        "you did not export yourself may come from there; remove the stale "
        "entry or complete that side."
    )


def _warn_on_shadowed_oauth_token() -> None:
    """Warn when an API key will silently outrank the subscription token."""
    if not _has_claude_oauth_token():
        return
    shadowing = [name for name in ANTHROPIC_SYNTHESIZABLE_KEY_ENVS if os.environ.get(name, "").strip()]
    if not shadowing:
        return
    names = " and ".join(shadowing)
    print(
        f"Preflight: WARNING — CLAUDE_CODE_OAUTH_TOKEN is set alongside {names}; "
        "the Claude CLI prefers the API key, so this run bills API credits rather "
        f"than your subscription. Unset {names} to use the subscription.",
        file=sys.stderr,
    )


def _warn_on_oauth_against_a_foreign_endpoint() -> None:
    """Warn when a subscription token is pointed at a non-Anthropic endpoint."""
    if not _has_claude_oauth_token() or anthropic_synthesizable_key():
        return
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip()
    if not base_url or base_url.rstrip("/") == DEFAULT_ANTHROPIC_BASE_URL:
        return
    print(
        "Preflight: WARNING — CLAUDE_CODE_OAUTH_TOKEN is set with "
        f"ANTHROPIC_BASE_URL={base_url}. A subscription token is only valid against "
        f"{DEFAULT_ANTHROPIC_BASE_URL}, so this run cannot authenticate, and the "
        "token would be sent to that endpoint. Unset ANTHROPIC_BASE_URL to use the "
        "subscription, or supply an API key that endpoint accepts.",
        file=sys.stderr,
    )


def _warn_on_oauth_widened_provider_shape() -> None:
    """Warn when a subscription token turns an OpenAI-only deploy dual-sided."""
    if not _has_claude_oauth_token():
        return
    if anthropic_synthesizable_key():
        return
    if os.environ.get("ANTHROPIC_BASE_URL", "").strip():
        return
    if not (os.environ.get("OPENAI_BASE_URL", "").strip() and os.environ.get("OPENAI_API_KEY", "").strip()):
        return
    print(
        "Preflight: WARNING — CLAUDE_CODE_OAUTH_TOKEN is set alongside a fully "
        "configured OpenAI side, so orchestration runs on the Claude subscription "
        "rather than OPENAI_BASE_URL. Unset CLAUDE_CODE_OAUTH_TOKEN for an "
        "OpenAI-only run.",
        file=sys.stderr,
    )


def validate_credentials() -> None:
    """:func:`check_credentials`, exiting 2 with why when it refuses, as ``hyperloom optimize``'s preflight does."""
    with exit_on_refusal():
        check_credentials()


def check_credentials() -> None:
    """Raise :class:`PreflightRefused` when the credentials pair one provider's key with the other's endpoint, or no
    usable endpoint/key pair is configured; warn on stderr about a subscription token another credential overrides."""
    _reject_cross_provider_pairing()
    _warn_on_shadowed_oauth_token()
    _warn_on_oauth_against_a_foreign_endpoint()
    _warn_on_oauth_widened_provider_shape()
    if has_usable_provider_side():
        return

    env_file = _resolve_dotenv_file()
    env_status = f"present: {env_file}" if env_file else "not found"
    raise PreflightRefused(
        "\nERROR: Missing required credential(s): a usable endpoint/key pair "
        "(OPENAI_API_KEY / ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / CLAUDE_CODE_OAUTH_TOKEN)\n\n"
        "Tried loading from:\n"
        "  - shell environment\n"
        f"  - $REPO_ROOT/.env, else the checkout's .env  ({env_status})\n\n"
        "Each provider side needs BOTH its own base URL and its own key; a side\n"
        "you leave unset just disables the features that speak its protocol.\n"
        "Configure ONE of:\n"
        "  1. OpenAI side only (Codex / GEAK; Claude-side features disabled):\n"
        "       export OPENAI_BASE_URL=https://gateway.example.com/v1  OPENAI_API_KEY=ak-your-key\n"
        "  2. Anthropic side only (Claude; Codex / GEAK disabled):\n"
        "       export ANTHROPIC_BASE_URL=https://api.anthropic.com  ANTHROPIC_API_KEY=sk-ant-xxx\n"
        "  3. Both sides, each with its own base URL and key. One gateway serving\n"
        "     both providers is this shape: point both URLs at it and set both\n"
        "     keys, even when the key value is the same.\n"
        "     Official provider keys may omit the matching *_BASE_URL.\n"
        "     A dual-protocol gateway such as DeepSeek is exactly this shape:\n"
        "       export ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic  ANTHROPIC_API_KEY=sk-xxx\n"
        "       export OPENAI_BASE_URL=https://api.deepseek.com/v1            OPENAI_API_KEY=sk-xxx\n"
        "     A gateway serving only its own models also needs the model ids;\n"
        "     known hosts default themselves, otherwise set CLAUDE_MODEL (the\n"
        "     Anthropic side) and CODEX_MODEL (the OpenAI side) yourself.\n"
        "  4. Claude Max/Pro subscription (no API credits; run `claude setup-token`):\n"
        "       export CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat01-xxx\n"
        "       # leave ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN unset: either one\n"
        "       # switches the Claude CLI off subscription mode."
    )
