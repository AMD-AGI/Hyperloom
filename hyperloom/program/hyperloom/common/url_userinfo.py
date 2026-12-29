# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Split the ``user[:password]@`` part off URLs (stdlib only)."""

from __future__ import annotations

import re
from typing import NamedTuple
from urllib.parse import urlsplit, urlunsplit

VCS_SCHEME_PREFIXES: tuple[str, ...] = ("git+", "hg+", "svn+")
#: Schemes whose URL user is a login name rather than a credential; any other scheme's user, or a password, is one.
SSH_SCHEMES = frozenset({"ssh", "git+ssh", "svn+ssh"})

CREDENTIALED_URL_RE = re.compile(
    r"(?P<scheme>(?:(?:git|hg|svn)\+)?[A-Za-z][A-Za-z0-9+.-]*://)"
    r"(?P<userinfo>[^\s/?#\"']+)@(?P<location>[^\s\"']+)"
)


class SplitUrl(NamedTuple):
    """A URL's userinfo component (``""`` for none) and the URL without it."""

    userinfo: str
    url: str


def split_url_userinfo(url: str) -> SplitUrl:
    """Split any userinfo component off ``url``.

    A ``git+``/``hg+``/``svn+`` prefix is stepped over first: without that the scheme parse sees ``git+https`` and the
    userinfo is never reached. A URL :func:`urlsplit` cannot place the userinfo of falls back to
    :data:`CREDENTIALED_URL_RE`.
    """
    text = str(url or "")
    prefix = next((candidate for candidate in VCS_SCHEME_PREFIXES if text.startswith(candidate)), "")
    text = text[len(prefix) :]
    if "://" not in text:
        return SplitUrl("", str(url or ""))
    try:
        parts = urlsplit(text)
    except ValueError:
        parts = None
    if parts is not None and "@" in parts.netloc:
        userinfo, host = parts.netloc.rsplit("@", 1)
        return SplitUrl(userinfo, prefix + urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment)))
    match = CREDENTIALED_URL_RE.search(text)
    return SplitUrl(
        match.group("userinfo") if match else "", prefix + CREDENTIALED_URL_RE.sub(r"\g<scheme>\g<location>", text)
    )


def url_signs_in(url: str) -> bool:
    """Whether ``url`` carries what signs a client in: a password, or a user that is no login name
    (:data:`SSH_SCHEMES`), as a token in the user's place is."""

    found = CREDENTIALED_URL_RE.match(url)
    if found is None:
        return False
    return ":" in found["userinfo"] or found["scheme"].removesuffix("://").lower() not in SSH_SCHEMES
