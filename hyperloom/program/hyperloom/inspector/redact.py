# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Secret masking applied to every value the Inspector serves.

The session directory holds prompts, server command lines and env snapshots;
any of them may carry a credential. Masking is structural (dict keys that
name a secret) and textual (token shapes and ``KEY=value`` pairs in strings).

It masks what Hyperloom masks before it writes (:mod:`hyperloom.common.env_safety`):
every shape :func:`redact_secret_values` masks, and every name
:func:`~hyperloom_common.credential_names.is_credential_env_name` calls a credential
as ``NAME=value``, as a ``--flag value`` and as a key of an environment mapping,
whose value is masked whatever it is but ``None`` and empty text, which hold none;
plus the Inspector's own (URL credentials, ``x-api-key``). Outside an environment
mapping a key that names a secret keeps a flag, and a number when the key ends in
``token`` (a round's ``joules_per_output_token``), visible: those are figures.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from hyperloom_common.credential_names import CONTROL_PLANE_CREDENTIAL_ENV_NAMES, is_credential_env_name

from hyperloom.common.env_safety import is_env_field, redact_secret_values

MASK = "<redacted>"
# The marker redact_secret_values writes in place of a secret; the Inspector shows its own.
_HYPERLOOM_MASK = "[REDACTED]"

# Matched against the *end* of a dict key, so ``HF_TOKEN`` / ``api_key`` mask
# while counters such as ``input_tokens`` stay visible. A name starts the key, follows ``_``, ``-`` or ``.``, or
# starts at a step from a lower-case letter or a digit to an upper-case one, so a camel-case key masks too
# (``peerToken``, ``clientSecret``, ``dbPassword``) while ``maxTokens`` and ``tokenLimit`` stay visible. Only the
# names are matched without regard to case: the step is a matter of case.
_SECRET_NAMES = (
    r"api[_\-]?key|(?:secret|private|access)[_\-]?key|token|secret|password|passwd|credentials?"
    r"|authorization|custom[_\-]?headers"
)
_NAME_START = r"(?:^|[_\-.]|(?<=[a-z0-9])(?=[A-Z]))"
_SECRET_KEY = re.compile(rf"{_NAME_START}(?i:{_SECRET_NAMES})$")
# A token is never a bare number, so a number under a key ending in it is a figure (``time_to_first_token``,
# ``joules_per_output_token``); a number under any other secret name may be a password YAML read as one.
_TOKEN_KEY = re.compile(rf"{_NAME_START}(?i:token)$")

_TEXT_PATTERNS = [
    # Anthropic / OpenAI style keys.
    re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_\-]{16,}"),
    # HuggingFace tokens.
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    # GitHub tokens.
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
]
# ``Bearer xyz`` / ``x-api-key: xyz``: keep the label, mask the value.
_LABELLED = re.compile(r"(?i)(bearer\s+|x-api-key[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9._\-~+/=]{8,})")
# ``FOO_TOKEN=value`` / ``"api_key": "value"`` inside free text.
_ASSIGN = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD)[\"']?\s*[:=]\s*[\"']?)"
    r"((?=[^\s\"',;]*[A-Za-z])[^\s\"',;]{4,})"
)
# A quoted value under a key that names a secret (:data:`_SECRET_NAMES`) in text that is not parsed (a torn JSON file,
# YAML): the structural masking of :func:`redact` cannot reach it. The lookbehind starts a match only at the start of a
# key, so a long run of key characters is scanned once, not once per position.
_KEYED_STRING = re.compile(
    rf"(?i)((?<![\w.\-])[\w.\-]*(?:{_SECRET_NAMES})[\"']?\s*[:=]\s*)"
    r"(\"(?:[^\"\\\n]|\\.)*\"|'[^'\n]*')"
)
# ``NAME=value`` / ``"NAME": "value"`` for an upper-case environment name, masked when Hyperloom calls the name a
# credential (``AWS_ACCESS_KEY_ID``, ``HYPERLOOM_SANDBOX_KEY_DEV``, ``LLM_GATEWAY_KEY``).
_ENV_ASSIGN = re.compile(r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]*)([\"']?\s*[:=]\s*[\"']?)([^\s\"',;]+)")
# ``--api-key value`` / ``--hf-token=value``, masked when Hyperloom calls the flag a credential.
_FLAG = re.compile(r"(?<!\S)(--?[A-Za-z][A-Za-z0-9_\-]*)(=|[ \t]+)(?!-)([^\s\"',;]+)")
# Credentials embedded in URLs: scheme://user:pass@host. The scheme is bounded so that a long run of letters costs a
# constant per start position, not a scan to the end of the run (quadratic in the run's length).
_URL_CRED = re.compile(r"([a-z][a-z0-9+.\-]{0,30}://)([^/\s:@]+):([^/\s@]+)@", re.IGNORECASE)


def _mask_named(match: re.Match) -> str:
    """The ``name``, separator and value of *match*, the value masked when the name is a credential's."""
    name, sep, value = match.groups()
    return name + sep + (MASK if is_credential_env_name(name) else value)


def redact_text(text: str) -> str:
    """Mask secret-shaped substrings in *text*."""
    if not text:
        return text
    for pat in _TEXT_PATTERNS:
        text = pat.sub(MASK, text)
    text = _LABELLED.sub(lambda m: m.group(1) + MASK, text)
    text = _ASSIGN.sub(lambda m: m.group(1) + MASK, text)
    text = _KEYED_STRING.sub(lambda m: m.group(1) + m.group(2)[0] + MASK + m.group(2)[0], text)
    # After the Inspector's own, which mask a whole key (``sk-...``) where Hyperloom keeps its prefix.
    text = redact_secret_values(text).replace(_HYPERLOOM_MASK, MASK)
    text = _ENV_ASSIGN.sub(_mask_named, text)
    text = _FLAG.sub(_mask_named, text)
    return _URL_CRED.sub(lambda m: f"{m.group(1)}{m.group(2)}:{MASK}@", text)


def redact_lines(text: str) -> str:
    """Mask *text* that may hold JSON lines, as a log or a specialist's ``process.log`` does: a line that is a JSON
    object is masked by key and its strings after decoding, since JSON escaping (a line break written ``\\n``, a quote
    written ``\\"``) hides a credential from the patterns; each run of other lines is masked by pattern as one block,
    so a pattern that spans a line break still matches."""
    out: list[str] = []
    plain: list[str] = []
    for line in text.splitlines(keepends=True):
        obj = _json_object(line)
        if obj is None:
            plain.append(line)
            continue
        out.append(redact_text("".join(plain)))
        plain = []
        ending = line[len(line.rstrip("\r\n")) :]
        out.append(json.dumps(redact(obj), ensure_ascii=False) + ending)
    out.append(redact_text("".join(plain)))
    return "".join(out)


def _json_object(line: str) -> dict | None:
    if not line.lstrip().startswith("{"):
        return None
    try:
        value = json.loads(line)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def is_secret_key(key: str) -> bool:
    """Whether a dict key names a secret anywhere in a document: a credential-shaped key or one of Hyperloom's own
    secret environment names."""
    return bool(_SECRET_KEY.search(key)) or key.upper() in CONTROL_PLANE_CREDENTIAL_ENV_NAMES


def redact(value: Any) -> Any:
    """Return a copy of *value* with secrets masked, recursing into dicts and lists."""
    return _redact(value, _masks_in_a_document)


def _redact(value: Any, masks: Callable[[str, Any], bool]) -> Any:
    """:func:`redact`, with *masks* telling which values of a dict here are masked whole, by key and value."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if isinstance(k, str) and masks(k, v):
                # A list or dict under a secret key is credentials as a whole, not a document.
                out[k] = MASK
            else:
                out[k] = _redact(v, _masks_in_an_environment if is_env_field(k) else _masks_in_a_document)
        return out
    if isinstance(value, (list, tuple)):
        return [_redact(v, masks) for v in value]
    return value


def _masks_in_a_document(key: str, value: Any) -> bool:
    """Whether *value* under *key* outside an environment mapping is masked: under a key that names a secret, any text
    but empty text, any list or dict (an empty one too), and a number unless the key ends in ``token``; never ``None``,
    nor a flag, which says only whether something is there."""
    if not is_secret_key(key) or value is None or value == "" or isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return not _TOKEN_KEY.search(key)
    return True


def _masks_in_an_environment(key: str, value: Any) -> bool:
    """Whether *value* under *key* of an environment mapping (``env``, ``extra_envs``, ``launch_env``) is masked: under
    a key that names a secret or any name Hyperloom masks in one, whatever it is, numbers and flags included, as
    :func:`~hyperloom.common.env_safety.redact_secret_env_values` masks it; but ``None`` and empty text, which hold no
    credential and which that function masks too."""
    return (is_secret_key(key) or is_credential_env_name(key)) and value is not None and value != ""
