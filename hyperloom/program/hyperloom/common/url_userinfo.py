# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Split the ``user[:password]@`` part off URLs (stdlib only)."""

from __future__ import annotations

import re
from typing import NamedTuple
from urllib.parse import urlsplit, urlunsplit

VCS_SCHEME_PREFIXES: tuple[str, ...] = ("git+", "hg+", "svn+")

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
