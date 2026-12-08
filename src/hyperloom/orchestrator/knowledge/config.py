# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared Phase 1 KnowledgePlane configuration contract."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from hyperloom_common.env import knowledge_local_root, knowledge_store_env


class KnowledgeStoreMode(str, Enum):
    """The selected knowledge backend."""

    LOCAL = "local"
    REMOTE = "remote"


@dataclass(frozen=True)
class KnowledgeConfig:
    """Validated shared configuration consumed by Hyperloom and KernelForge."""

    mode: KnowledgeStoreMode
    local_root: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "KnowledgeConfig":
        """Resolve and strictly validate the shared environment contract."""

        source = os.environ if env is None else env
        mode = KnowledgeStoreMode(knowledge_store_env(source)[0])
        local_root = str(knowledge_local_root(source))
        if mode is KnowledgeStoreMode.REMOTE:
            missing = [name for name in ("KB_STORE_URL", "KB_STORE_TOKEN") if not str(source.get(name) or "").strip()]
            if missing:
                raise ValueError("KNOWLEDGE_STORE_MODE=remote requires " + " and ".join(missing))
        return cls(mode=mode, local_root=local_root)


__all__ = [
    "KnowledgeConfig",
    "KnowledgeStoreMode",
]
