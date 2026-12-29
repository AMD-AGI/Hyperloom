# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which text is recognisably a secret value, so a record that leaves the process keeps none in the clear."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["is_secret_value", "redact_secret_values"]

_MASK = "[REDACTED]"
#: The replacement that keeps what identifies the secret's kind (the scheme, the token prefix) and masks the rest.
_PREFIX_KEPT = rf"\1{_MASK}"
_QUOTE_KEPT = rf"\1\2{_MASK}"


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    replacement: str


_AUTHORIZATION_VALUE = r"[^\s,;'\"\\]+"

#: What makes a value a session declares (a launch source's or a base's env and args, an ``--extra-env`` pin) a
#: credential: a token format, or an assignment of a credential-named key.
_DECLARED_VALUE_RULES: tuple[_Rule, ...] = (
    _Rule(
        re.compile(
            r"(?i)\b(authorization\s*:\s*)"
            r"(?:(?P<authorization_scheme>[A-Za-z][A-Za-z0-9._~+/-]*[ \t]+)"
            r"(?=[^\s,;'\"\\]+))?"
            r"[^\s,;'\"\\]+"
        ),
        rf"\1\g<authorization_scheme>{_MASK}",
    ),
    _Rule(re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), _PREFIX_KEPT),
    _Rule(re.compile(r"\b((?:ak|sk|pk)-(?:lf-)?)[A-Za-z0-9_-]{6,}"), _PREFIX_KEPT),
    _Rule(re.compile(r"\b(gh[pousr]_)[A-Za-z0-9_]{3,}"), _PREFIX_KEPT),
    _Rule(re.compile(r"\b(github_pat_)[A-Za-z0-9_]{10,}"), _PREFIX_KEPT),
    _Rule(re.compile(r"\b(hf_)[A-Za-z0-9]{30,}"), _PREFIX_KEPT),
    _Rule(re.compile(r"\bAKIA[0-9A-Z]{16}\b"), _MASK),
    _Rule(re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"), _MASK),
    _Rule(
        re.compile(rf"(?i)(ocp-apim-subscription-key\s*:\s*){_AUTHORIZATION_VALUE}"),
        _PREFIX_KEPT,
    ),
    _Rule(
        re.compile(rf"(?i)(?<![A-Z0-9_./-])(authorization\s*=\s*){_AUTHORIZATION_VALUE}"),
        _PREFIX_KEPT,
    ),
    _Rule(
        re.compile(
            r"(?i)\b([A-Z0-9_]*CUSTOM_HEADERS\s*[=:]\s*)"
            r"(\\?[\"'])?"
            r"(?:[A-Z0-9_-]+:[ \t]*[^\r\n,;'\"\\]+"
            r"(?:,[ \t]*[A-Z0-9_-]+:[ \t]*[^\r\n,;'\"\\]+)*|"
            r"[^\s,;'\"\\]+)"
        ),
        _QUOTE_KEPT,
    ),
    # Shell commands quote the value (``PASSWORD="x"``), and a command that has been through ``json.dumps`` carries an
    # escaped quote (``PASSWORD=\"x\"``).
    _Rule(
        re.compile(
            r"(?i)(?<![A-Z0-9_./-])("
            r"(?:[A-Z0-9_]*(?:API_?KEY|SECRET|PASSWORD|CREDENTIAL|HEADERS)[A-Z0-9_]*|"
            r"AUTH(?:_[A-Z0-9_]+)?|"
            r"[A-Z0-9_]+_AUTH(?:ORIZATION)?(?:_[A-Z0-9_]+)?|"
            r"(?:[A-Z0-9_]+_)?TOKEN(?:_\d+)?)"
            r"\s*[=:]\s*)"
            r"(\\?[\"'])?(?:\\(?![\"'])|[^\s,;'\"\\])+"
        ),
        _QUOTE_KEPT,
    ),
)

#: What text that leaves the process (a persisted diagnostic) is screened for: the declared rules and more shapes, which
#: a session does not refuse a declared value for because a launch env or pin may hold one as an ordinary value -- a
#: signed URL, the argument of a ``--*-token`` flag (``--image-token 32000``).
_PERSISTED_TEXT_RULES: tuple[_Rule, ...] = (
    _Rule(
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----[\s\S]*?"
            r"(?:-----END (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----|\Z)"
        ),
        _MASK,
    ),
    *_DECLARED_VALUE_RULES,
    _Rule(re.compile(r"\bASIA[0-9A-Z]{16}\b"), _MASK),
    _Rule(
        re.compile(r"(?i)(https?://\S+?[?&](?:X-Amz-Signature|Signature|sig)=)[^\s&'\"\\]+"),
        _PREFIX_KEPT,
    ),
    _Rule(
        re.compile(rf"(?i)(ocp-apim-subscription-key\s*=\s*){_AUTHORIZATION_VALUE}"),
        _PREFIX_KEPT,
    ),
    _Rule(re.compile(rf"(?i)(?<=[./-])(authorization\s*=\s*){_AUTHORIZATION_VALUE}"), _PREFIX_KEPT),
    # The value sits on the flag's own line and is not the next flag; a tokenizer's special-token flag
    # (``--eos-token </s>``) names no secret.
    _Rule(
        re.compile(
            r"(?i)((?:^|[\s\"'=])--?[^\s=\"']*"
            r"(?:api[-_]?key|(?<![-_](?:eos|bos|pad|unk)[-_])token|secret|password|credential)(?:=|[ \t]+))"
            r"(\\?[\"'])?(?!-)[^\s\"'\\]+"
        ),
        _QUOTE_KEPT,
    ),
)


def _redacted(text: str, rules: tuple[_Rule, ...]) -> str:
    """``text`` with each rule's matches masked in order: an earlier rule's mask is not a value a later one matches."""
    out = str(text or "")
    for rule in rules:
        out = rule.pattern.sub(rule.replacement, out)
    return out


def is_secret_value(value: str) -> bool:
    """Whether a value a session declares is recognisably a credential, by :data:`_DECLARED_VALUE_RULES`."""
    return _redacted(value, _DECLARED_VALUE_RULES) != value


def redact_secret_values(text: str) -> str:
    """Mask recognizable credential values before diagnostic text is persisted."""
    return _redacted(text, _PERSISTED_TEXT_RULES)
