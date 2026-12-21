# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: credential-shaped values.

A part of ``arbor.checkpoints``, which gives every name here back; import from there.
"""

from __future__ import annotations

import re


# ── secrets ───────────────────────────────────────────────────────────────────────────────────────────────────────────

#: A key whose value is a credential: redacted from the captured config.
SECRET_KEY = re.compile(
    r"(?i)(^|[_\-.])(api[_-]?key|access[_-]?key|secret|token|password|passwd|credentials?|"
    r"auth[_-]?token|subscription[_-]?key)($|[_\-.])|^anthropic_|^ocp[_-]apim"
)
#: A value shaped like a credential, wherever it appears: what kind it is, and its pattern.
SECRET_VALUE = (
    ("an Anthropic key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}")),
    ("a Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("a GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("a Slack token", re.compile(r"\bxox[abpr]-[A-Za-z0-9-]{10,}")),
    # After ``bearer`` the value is read as after the other schemes (below): eight characters or more of an encoded
    # value's own, ``+``, ``/`` and ``=`` among them, with the same two marks of a value. Else the rule as it was:
    # sixteen or more of a key's characters, with or without the scheme.
    (
        "a key assigned to an API-key name",
        re.compile(
            r"(?i)(ocp-apim-subscription-key|x-api-key|anthropic_api_key|anthropic_auth_token|authorization|"
            r"api[_-]?key)"
            r"[\"']?\s*[:=]\s*[\"']?(?:bearer\s+(?!<redacted>)(?=(?-i:[A-Za-z0-9._~+/=\-]*[a-z]))"
            r"(?=(?-i:.[A-Za-z0-9._~+/=\-]*[A-Z0-9+=]))[A-Za-z0-9._~+/=\-]{8,}|"
            r"(bearer\s+)?(?!<redacted>)[A-Za-z0-9_\-.]{16,})"
        ),
    ),
    ("a 32-hex key beside a key name", re.compile(r"(?i)(key|token|secret)[^\n]{0,24}\b[0-9a-f]{32}\b")),
    # A URL's own two places for a credential. A value that is a variable's reference or a template's field
    # (``${TOKEN}``, ``{token}``, ``%s``) is a name, not a value, and neither is a value already redacted. The user
    # may be empty (``redis://:password@host``). An image named by its tag and its digest (``name:tag@sha256:...``)
    # holds neither. A query's token holds a lower-case letter or a digit: a placeholder in capitals does not.
    ("a user and password in a URL", re.compile(r"(?<=://)[^\s/:@]*:(?![${%<])[^\s/@]+(?=@(?!sha(?:256|512):))")),
    (
        "a token in a URL's query",
        re.compile(r"(?i)(?<=[?&])(access_|refresh_|id_)?token=(?![${%<])(?=(?-i:[^\s&#\"']*[a-z0-9]))[^\s&#\"']{8,}"),
    ),
    # An authorization header's value after a scheme other than ``bearer`` (which the API-key pattern reads, by the
    # same rule): the header's name, the scheme and the value go. The value holds a lower-case letter and, after its
    # first character, a capital, a digit, ``+`` or ``=``: an encoded or a random value does; a word of a sentence
    # ("basic understanding", "auth-over-https", "input/output"), a placeholder ("your-token-here") and a
    # variable's name in capitals do not. ``digest`` is not read: its value is a list of fields.
    (
        "a credential after an authorization header's scheme",
        re.compile(
            r"(?i)authorization[\"']?\s*[:=]\s*[\"']?(?:basic|token|negotiate|ntlm)\s+"
            r"(?=(?-i:[A-Za-z0-9._~+/=\-]*[a-z]))(?=(?-i:.[A-Za-z0-9._~+/=\-]*[A-Z0-9+=]))"
            r"[A-Za-z0-9._~+/=\-]{8,}"
        ),
    ),
)
#: Known lines that look like a credential and are not one, each matched exactly: inside one, a SECRET_VALUE match is
#: neither reported nor redacted. aiperf, the AgentX bench client, logs its dataset cache's key, a 32-hex hash of the
#: dataset's settings (`Memory-mapped dataset cache HIT (key=<32 hex>)`); a bench agent that reads its log carries
#: the line into the hook trace, and a KB export would then withhold the whole trace slice.
NOT_SECRETS = (
    re.compile(r"\bdataset cache (?:HIT|MISS) \(key=[0-9a-f]{32}\)"),
    # The key vLLM's own pages start a server with (``--api-key token-abc123``) and send in this header: a public
    # page's value, which a serving campaign's agent types as documented. That value alone, and no longer one.
    re.compile(r"(?i)\bauthorization[\"']?\s*[:=]\s*[\"']?bearer\s+(?-i:token-abc123)(?![A-Za-z0-9._~+/=\-])"),
)
REDACTED = "<redacted>"


def _not_secret_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for pat in NOT_SECRETS for m in pat.finditer(text)]


def _inside(match: re.Match, spans: list[tuple[int, int]]) -> bool:
    return any(a <= match.start() and match.end() <= b for a, b in spans)


def redact(value, key: str = ""):
    """``value`` with every credential taken out: a secret key's value, and any credential-shaped string."""
    if key and SECRET_KEY.search(str(key)) and isinstance(value, (str, int, float)) and str(value):
        return REDACTED
    if isinstance(value, dict):
        return {k: redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        for _, pat in SECRET_VALUE:
            spans = _not_secret_spans(value)
            value = pat.sub(lambda m: m.group(0) if _inside(m, spans) else REDACTED, value)
    return value


def secret_spans(text: str) -> list[tuple[str, int, int]]:
    """Where the credential-shaped values of ``text`` are: (kind, start, end) of each match, by pattern. A match
    inside a known look-alike (``NOT_SECRETS``) is not one."""
    spans = _not_secret_spans(text)
    return [
        (kind, m.start(), m.end())
        for kind, pat in SECRET_VALUE
        for m in pat.finditer(text)
        if REDACTED not in m.group(0) and not _inside(m, spans)
    ]


def secrets_in(text: str) -> list[str]:
    """What kinds of credential-shaped values ``text`` holds, with the line of each: never any of the value. A match
    inside a known look-alike (``NOT_SECRETS``) is not one."""
    return [f"{kind} on line {text.count(chr(10), 0, start) + 1}" for kind, start, _end in secret_spans(text)]
