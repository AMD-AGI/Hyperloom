# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which catalogue domain a specialist dispatch works in.

Orchestration names a fresh gap for each dispatch, so the domain, not the gap, is what identifies repeated work.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .domains import dispatch_domain, is_custom_specialist_dispatch
from .profile import SCOPE_DOMAIN, resolve_specialist_profile

__all__ = ["held_domain"]


def held_domain(params: Mapping[str, Any]) -> str:
    """The catalogue domain a specialist dispatch holds, or ``""`` when it holds none.

    Only a dispatch whose profile scope is ``domain`` holds one. The Coordinator-owned custom specialist holds none
    either: Orchestration cannot delegate it.
    """
    p = dict(params)
    domain = dispatch_domain(p)
    if domain is None or is_custom_specialist_dispatch(p):
        return ""
    return domain.key if resolve_specialist_profile(p, domain=domain).scope == SCOPE_DOMAIN else ""
