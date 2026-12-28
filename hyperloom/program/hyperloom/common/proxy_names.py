# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The environment variables that name a process's HTTP proxy, in both the spellings tools read."""

from __future__ import annotations

__all__ = ["PROXY_ENV_NAMES"]

#: Upper and lower case alike: a host may set either, and curl reads only the lower-case ``http_proxy``.
PROXY_ENV_NAMES: tuple[str, ...] = ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy")
