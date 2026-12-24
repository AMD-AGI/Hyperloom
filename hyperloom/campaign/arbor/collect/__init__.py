# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Collectors: campaign data, local first, then on the shared volume.

``python3 -m arbor.collect check|project|realtime|knowledge|records|kb`` (``__main__``).
The skills that drive them: ``.claude/skills/realtime-collector/`` and
``.claude/skills/knowledge-collector/``; ``arbor/dashboard/`` reads what they
write (``.claude/skills/dashboard/``). Standard library only, so they run
wherever a campaign runs.
"""

from __future__ import annotations

from datetime import datetime, timezone


def now_iso() -> str:
    """The time now, in UTC to the second: what a collector stamps its output with. ``realtime.py`` keeps one of
    its own, since that file is also sent to a host as a script, with no package beside it."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
