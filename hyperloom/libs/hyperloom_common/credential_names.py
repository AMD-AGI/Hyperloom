# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which environment-variable names hold a credential, so a record that leaves the process keeps none in the clear."""

from __future__ import annotations

import re

from hyperloom_common.secret_values import is_secret_value

__all__ = [
    "CONTROL_PLANE_CREDENTIAL_ENV_NAMES",
    "CREDENTIAL_PLACE",
    "KNOWN_CREDENTIAL_ENV_NAMES",
    "LENT_CREDENTIAL_ENV_NAMES",
    "SECRET_KEY_NAMES",
    "env_name_spelled_by",
    "is_credential_env_name",
    "is_credential_flag",
    "is_declared_credential",
    "is_secret_key",
]

#: Hyperloom's own credentials, named whole because some carry no marker (``HYPERLOOM_SANDBOX_KEY_DEV``).
CONTROL_PLANE_CREDENTIAL_ENV_NAMES: frozenset[str] = frozenset(
    {
        "AMD_API_KEY",
        "AMD_LLM_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_CUSTOM_HEADERS",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAW_API_KEY",
        "DEEPSEEK_API_KEY",
        "KB_STORE_TOKEN",
        "LLM_API_KEY",
        "LLM_GATEWAY_KEY",
        "LLM_PROXY_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_CUSTOM_HEADERS",
        # A sandbox service's API key per role, an application's MCP token, which a hosting platform may still set in
        # the environment Hyperloom runs in, and the path of a sealed runner's signing key.
        "HYPERLOOM_MCP_TOKEN",
        "HYPERLOOM_SANDBOX_KEY_DEV",
        "HYPERLOOM_SANDBOX_KEY_MEASUREMENT",
        "HYPERLOOM_SANDBOX_KEY_SUBRUN",
        "HYPERLOOM_SIGNING_KEY_FILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        # Legacy: nothing reads it, but it is scrubbed if present.
        "SAFE_API_KEY",
    }
)

#: The one credential a measured child is lent: a gated model's download needs it. A launch env of one of these names
#: is recorded as its sha256 and filled from the runner host, so the names frozen are exactly the names a runner holds.
LENT_CREDENTIAL_ENV_NAMES: frozenset[str] = frozenset({"HF_TOKEN"})

#: The names known to hold a credential. An env a session declares is a credential under one of these or by its value;
#: :func:`is_credential_env_name` guesses, and is for names nothing declared.
KNOWN_CREDENTIAL_ENV_NAMES: frozenset[str] = CONTROL_PLANE_CREDENTIAL_ENV_NAMES | LENT_CREDENTIAL_ENV_NAMES

#: Where the operator is told to keep a credential a declared env was refused for. Only a Hyperloom session loads a
#: workspace ``.env``; the standalone ``inference-suite`` command reads the shell alone.
CREDENTIAL_PLACE = (
    "keep a credential in the shell, or in the workspace .env where a Hyperloom session loads one, never in a launch "
    f"source; a measured server is lent {', '.join(sorted(LENT_CREDENTIAL_ENV_NAMES))} alone, from its runner host's "
    "environment"
)

_MARKERS: tuple[str, ...] = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "PRIVATEKEY",
    "API_KEY",
    "APIKEY",
    "ACCESS_KEY",
    "SECRET_KEY",
    "AUTH",
    "SIGNATURE",
    "HEADERS",
    "CUSTOM_HEADERS",
)

# Knobs whose names carry a credential marker in a phrase that can also name one (an auth token's cache, a header that
# carries Authorization, AUTH in AUTHOR), matched whole in the form :func:`env_name_spelled_by` gives.
_CREDENTIAL_MARKED_KNOBS: frozenset[str] = frozenset(
    {
        "ALLOWED_HEADERS",
        "GIT_AUTHOR_DATE",
        "GIT_AUTHOR_EMAIL",
        "GIT_AUTHOR_NAME",
        "HYPERLOOM_SETUP_ENV_AUTHORITATIVE",
        "NODE_TLS_REJECT_UNAUTHORIZED",
        "SGLANG_CHAT_SEGMENT_TOKEN_CACHE",
        "SGLANG_CHAT_SEGMENT_TOKEN_CACHE_MAX_TOKENS",
    }
)
# As a substring TOKEN also hits counts and tokenizers (``MAX_NUM_BATCHED_TOKENS``, ``TOKENIZERS_PARALLELISM``), so it
# names a credential only where a word ends in it (``HF_TOKEN``, ``HFTOKEN``, ``GITHUB_TOKEN_BACKUP``), and never in a
# phrase that sizes, selects or balances tokens (``SGLANG_USE_AITER_FP8_PER_TOKEN``, ``--long-prefill-token-threshold``,
# ``SGLANG_SIMULATE_ACC_TOKEN_MODE``, ``--prefill-delayer-token-usage-low-watermark``, ``DEEPEP_COMBINE_TOKEN_BALANCED``).
_SUBSTRING_MARKERS_EXCEPT_TOKEN: tuple[str, ...] = tuple(m for m in _MARKERS if m != "TOKEN")
_TOKEN_WORD_END_RE = re.compile(r"TOKEN(?=_|$)")
_TOKEN_KNOB_PHRASE_RE = re.compile(
    r"(?:^|_)(?:PER_TOKEN|TOKEN_(?:THRESHOLD|NUM|BUDGETS?|PROB|IDS|MAP|MODE|REUSE|USAGE|BALANCED))(?=_|$)"
)
_KEY_LAST_SEGMENT_RE = re.compile(r"(?:^|_)KEY$")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

# What names a secret as a key of a document. Matched against the *end* of a key, so ``HF_TOKEN`` / ``api_key`` are
# secrets and counters such as ``input_tokens`` are not. A name starts the key, follows ``_``, ``-`` or ``.``, or
# starts at a step from a lower-case letter or a digit to an upper-case one, so a camel-case key is one too
# (``peerToken``, ``clientSecret``, ``dbPassword``) while ``maxTokens`` and ``tokenLimit`` are not. Only the
# names are matched without regard to case: the step is a matter of case.
SECRET_KEY_NAMES = (
    r"api[_\-]?key|(?:secret|private|access)[_\-]?key|token|secret|password|passwd|credentials?"
    r"|authorization|custom[_\-]?headers"
)
_SECRET_KEY_RE = re.compile(rf"(?:^|[_\-.]|(?<=[a-z0-9])(?=[A-Z]))(?i:{SECRET_KEY_NAMES})$")


def env_name_spelled_by(name: object) -> str:
    """The env name an env name or a flag spells: ``--hf-auth`` and ``--hfAuth`` as ``HF_AUTH``."""
    text = str(name or "").strip().lstrip("-")
    return _CAMEL_BOUNDARY_RE.sub("_", text).replace("-", "_").upper()


def is_credential_env_name(name: object) -> bool:
    """Whether an env name, or the flag spelling one, holds a credential rather than a launch knob.

    A flag is compared as the env name it spells, so an env and a flag of the same name are never classified apart.
    """
    upper = env_name_spelled_by(name)
    if upper in CONTROL_PLANE_CREDENTIAL_ENV_NAMES:
        return True
    if upper in _CREDENTIAL_MARKED_KNOBS:
        return False
    if any(marker in upper for marker in _SUBSTRING_MARKERS_EXCEPT_TOKEN) or _KEY_LAST_SEGMENT_RE.search(upper):
        return True
    return bool(_TOKEN_WORD_END_RE.search(_TOKEN_KNOB_PHRASE_RE.sub("", upper)))


def is_credential_flag(flag: str) -> bool:
    """Whether the command-line option ``flag`` (``--api-key``, ``--hf-token=...``) is named like a credential."""
    return is_credential_env_name(flag.partition("=")[0])


def is_declared_credential(name: str, value: str) -> bool:
    """Whether a ``NAME=VALUE`` a session declares (a launch source, a recipe, an operator pin) is a credential: a name
    of :data:`KNOWN_CREDENTIAL_ENV_NAMES`, or a value :func:`~hyperloom_common.secret_values.is_secret_value` recognises.
    No other name is guessed at."""
    return name in KNOWN_CREDENTIAL_ENV_NAMES or is_secret_value(value)


def is_secret_key(key: str) -> bool:
    """Whether a dict key names a secret anywhere in a document: a credential-shaped key or one of Hyperloom's own
    secret environment names."""
    return bool(_SECRET_KEY_RE.search(key)) or key.upper() in CONTROL_PLANE_CREDENTIAL_ENV_NAMES
