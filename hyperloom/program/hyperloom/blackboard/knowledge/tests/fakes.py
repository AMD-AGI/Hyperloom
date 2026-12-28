# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An in-memory Recipe KB Store with the calls the multi-branch write-back and warm start make."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SEARCH_PAGE = 2


@dataclass
class FakeRecipeStore:
    """Holds one partition's champion and the identities and Views a search finds; records every write."""

    champion: dict[str, Any] | None = None
    identities: list[dict[str, Any]] = field(default_factory=list)
    views: dict[str, dict[str, Any]] = field(default_factory=dict)
    uploads: dict[str, bytes] = field(default_factory=dict)
    knowledge: dict[str, Any] | None = None
    objective_schema: str = ""
    promoted: tuple[str, str, float] | None = None
    scopes: list[dict[str, Any] | None] = field(default_factory=list)
    searches: list[dict[str, Any]] = field(default_factory=list)

    def search_identities(
        self,
        *,
        scheme: str,
        match: dict[str, str] | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        self.searches.append({"scheme": scheme, "match": dict(match or {}), "offset": offset})
        end = offset + SEARCH_PAGE
        return {"items": self.identities[offset:end], "next_offset": end if end < len(self.identities) else None}

    def get_hyperloom_recipe_view(
        self, canonical_id: str, *, scope: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        view = self.views.get(canonical_id)
        return copy.deepcopy(view) if view is not None else None

    def get_rollup(self, canonical_id: str, *, scope: dict[str, Any] | None = None) -> dict[str, Any] | None:
        self.scopes.append(scope)
        if self.champion is None:
            return None
        return {"champion": self.champion, "sessions": [{"session_id": self.champion["session_id"]}]}

    def put_dir(self, canonical_id: str, session_id: str, local_dir: str | Path, **_: Any) -> dict[str, str]:
        root = Path(local_dir)
        self.uploads = {
            path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()
        }
        return {rel: f"kb://{canonical_id}/{session_id}/{rel}" for rel in self.uploads}

    def replace_knowledge(
        self,
        canonical_id: str,
        session_id: str,
        knowledge: dict[str, Any],
        *,
        scope: dict[str, Any] | None = None,
        objective_schema: str = "",
    ) -> dict[str, Any]:
        self.knowledge, self.objective_schema = knowledge, objective_schema
        return {"ok": True}

    def set_champion(
        self, canonical_id: str, session_id: str, *, metric: str, value: float, scope: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.promoted = (session_id, metric, value)
        return {"ok": True}
