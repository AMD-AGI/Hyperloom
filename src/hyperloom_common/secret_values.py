# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which text is recognisably a secret value, so a record that leaves the process keeps none in the clear."""

from __future__ import annotations

import re

__all__ = ["redact_secret_values"]

#: The replacement that keeps what identifies the secret's kind (the scheme, the token prefix) and masks the rest.
_PREFIX_KEPT = r"\1[REDACTED]"

_SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\b(authorization\s*:\s*)"
            r"(?:(?P<authorization_scheme>[A-Za-z][A-Za-z0-9._~+/-]*[ \t]+)"
            r"(?=[^\s,;'\"\\]+))?"
            r"[^\s,;'\"\\]+"
        ),
        r"\1\g<authorization_scheme>[REDACTED]",
    ),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), _PREFIX_KEPT),
    (re.compile(r"\b((?:ak|sk|pk)-(?:lf-)?)[A-Za-z0-9\-_]{6,}"), _PREFIX_KEPT),
    (re.compile(r"\b(gh[pousr]_)[A-Za-z0-9_]{3,}"), _PREFIX_KEPT),
    (re.compile(r"\b(github_pat_)[A-Za-z0-9_]{10,}"), _PREFIX_KEPT),
    (re.compile(r"\b(hf_)[A-Za-z0-9]{30,}"), _PREFIX_KEPT),
    # AWS access-key id and compact JWT.
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"), "[REDACTED]"),
    (
        re.compile(r"(?i)(ocp-apim-subscription-key\s*:\s*)[^\s,;'\"\\]+"),
        _PREFIX_KEPT,
    ),
    (
        re.compile(r"(?i)(?<![A-Z0-9_./-])(authorization\s*=\s*)[^\s,;'\"\\]+"),
        _PREFIX_KEPT,
    ),
    (
        re.compile(
            r"(?i)\b([A-Z0-9_]*CUSTOM_HEADERS\s*[=:]\s*)"
            r"(\\?[\"'])?"
            r"(?:[A-Z0-9_-]+:[ \t]*[^\r\n,;'\"\\]+"
            r"(?:,[ \t]*[A-Z0-9_-]+:[ \t]*[^\r\n,;'\"\\]+)*|"
            r"[^\s,;'\"\\]+)"
        ),
        r"\1\2[REDACTED]",
    ),
    # Shell commands quote the value (``PASSWORD="x"``), and a command that has been through ``json.dumps`` carries an
    # escaped quote (``PASSWORD=\"x\"``).
    (
        re.compile(
            r"(?i)(?<![A-Z0-9_./-])("
            r"(?:[A-Z0-9_]*(?:API_?KEY|SECRET|PASSWORD|CREDENTIAL|HEADERS)[A-Z0-9_]*|"
            r"AUTH(?:_[A-Z0-9_]+)?|"
            r"[A-Z0-9_]+_AUTH(?:ORIZATION)?(?:_[A-Z0-9_]+)?|"
            r"(?:[A-Z0-9_]+_)?TOKEN(?:_\d+)?)"
            r"\s*[=:]\s*)"
            r"(\\?[\"'])?(?:\\(?![\"'])|[^\s,;'\"\\])+"
        ),
        r"\1\2[REDACTED]",
    ),
)


def redact_secret_values(text: str) -> str:
    """Mask recognizable credential values before diagnostic text is persisted."""
    out = str(text or "")
    for pattern, replacement in _SECRET_REDACTION_PATTERNS:
        out = pattern.sub(replacement, out)
    return out
