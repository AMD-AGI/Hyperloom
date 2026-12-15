# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which text is recognisably a secret value, so a record that leaves the process keeps none in the clear."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["find_secret_value", "redact_secret_values"]

_MASK = "[REDACTED]"
#: The replacement that keeps what identifies the secret's kind (the scheme, the token prefix) and masks the rest.
_PREFIX_KEPT = rf"\1{_MASK}"
_QUOTE_KEPT = rf"\1\2{_MASK}"


@dataclass(frozen=True)
class _Rule:
    kind: str
    pattern: re.Pattern[str]
    replacement: str
    #: A token format is recognisable even in prose; an assignment rule only in configuration text, since prose such
    #: as "per token: ..." reads like one.
    in_prose: bool


_AUTHORIZATION = "authorization header"
_GITHUB = "github token"

#: Applied in order: an earlier rule's mask is not a value a later one matches.
_RULES: tuple[_Rule, ...] = (
    _Rule(
        "private key block",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----[\s\S]*?"
            r"(?:-----END (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----|\Z)"
        ),
        _MASK,
        True,
    ),
    _Rule(
        _AUTHORIZATION,
        re.compile(
            r"(?i)\b(authorization\s*:\s*)"
            r"(?:(?P<authorization_scheme>[A-Za-z][A-Za-z0-9._~+/-]*[ \t]+)"
            r"(?=[^\s,;'\"\\]+))?"
            r"[^\s,;'\"\\]+"
        ),
        rf"\1\g<authorization_scheme>{_MASK}",
        False,
    ),
    _Rule("bearer token", re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), _PREFIX_KEPT, True),
    _Rule("api key", re.compile(r"\b((?:ak|sk|pk)-(?:lf-)?)[A-Za-z0-9_-]{6,}"), _PREFIX_KEPT, True),
    _Rule(_GITHUB, re.compile(r"\b(gh[pousr]_)[A-Za-z0-9_]{3,}"), _PREFIX_KEPT, True),
    _Rule(_GITHUB, re.compile(r"\b(github_pat_)[A-Za-z0-9_]{10,}"), _PREFIX_KEPT, True),
    _Rule("hugging face token", re.compile(r"\b(hf_)[A-Za-z0-9]{30,}"), _PREFIX_KEPT, True),
    _Rule("aws access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), _MASK, True),
    _Rule("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"), _MASK, True),
    _Rule(
        "presigned url",
        re.compile(r"(?i)(https?://\S+?[?&](?:X-Amz-Signature|Signature|sig)=)[^\s&'\"\\]+"),
        _PREFIX_KEPT,
        True,
    ),
    _Rule(
        _AUTHORIZATION,
        re.compile(r"(?i)(ocp-apim-subscription-key\s*[:=]\s*)[^\s,;'\"\\]+"),
        _PREFIX_KEPT,
        False,
    ),
    _Rule(_AUTHORIZATION, re.compile(r"(?i)\b(authorization\s*=\s*)[^\s,;'\"\\]+"), _PREFIX_KEPT, False),
    _Rule(
        "custom headers",
        re.compile(
            r"(?i)\b([A-Z0-9_]*CUSTOM_HEADERS\s*[=:]\s*)"
            r"(\\?[\"'])?"
            r"(?:[A-Z0-9_-]+:[ \t]*[^\r\n,;'\"\\]+"
            r"(?:,[ \t]*[A-Z0-9_-]+:[ \t]*[^\r\n,;'\"\\]+)*|"
            r"[^\s,;'\"\\]+)"
        ),
        _QUOTE_KEPT,
        False,
    ),
    # Shell commands quote the value (``PASSWORD="x"``), and a command that has been through ``json.dumps`` carries an
    # escaped quote (``PASSWORD=\"x\"``).
    _Rule(
        "credential assignment",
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
        False,
    ),
    # The value sits on the flag's own line and is not the next flag; a tokenizer's special-token flag
    # (``--eos-token </s>``) names no secret.
    _Rule(
        "credential flag",
        re.compile(
            r"(?i)((?:^|[\s\"'=])--?[^\s=\"']*"
            r"(?:api[-_]?key|(?<![-_](?:eos|bos|pad|unk)[-_])token|secret|password|credential)(?:=|[ \t]+))"
            r"(\\?[\"'])?(?!-)[^\s\"'\\]+"
        ),
        _QUOTE_KEPT,
        False,
    ),
)


def redact_secret_values(text: str) -> str:
    """Mask recognizable credential values before diagnostic text is persisted."""
    out = str(text or "")
    for rule in _RULES:
        out = rule.pattern.sub(rule.replacement, out)
    return out


def find_secret_value(text: str, *, prose: bool = False) -> str | None:
    """The kind of the first credential value in ``text``, token formats first; in prose only the token formats count."""
    for in_prose in (True, False)[: 1 if prose else 2]:
        for rule in _RULES:
            if rule.in_prose is in_prose and rule.pattern.search(text):
                return rule.kind
    return None
