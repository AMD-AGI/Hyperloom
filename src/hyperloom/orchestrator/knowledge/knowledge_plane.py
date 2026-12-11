# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Phase 1 KnowledgePlane facade for Recipe KB and PR Monitor."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from kernelforge.config import KnowledgeConfig, KnowledgeStoreMode


log = logging.getLogger(__name__)


@dataclass
class KnowledgePlane:
    """Single facade for the knowledge sources."""

    pr_monitor_enabled: bool = False
    recipe_kb: Any = None
    config: KnowledgeConfig | None = None
    kb_disabled: bool = False

    @classmethod
    def from_clients(
        cls,
        *,
        pr_monitor_enabled: bool = False,
        recipe_kb: Any = None,
        config: KnowledgeConfig | None = None,
        kb_disabled: bool = False,
    ) -> "KnowledgePlane":
        """Construct a plane from injected clients and config."""
        return cls(
            pr_monitor_enabled=pr_monitor_enabled,
            recipe_kb=recipe_kb,
            config=config or KnowledgeConfig.from_env(),
            kb_disabled=kb_disabled,
        )


__all__ = [
    "KnowledgeConfig",
    "KnowledgePlane",
    "KnowledgeStoreMode",
]
