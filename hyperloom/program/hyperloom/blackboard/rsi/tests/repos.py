# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The experiment repository as the briefing reads it, in memory: each branch's head, the recipe of each commit and
the text of each patch."""

from __future__ import annotations

import dataclasses

from hyperloom.contracts.recipe import Recipe


@dataclasses.dataclass
class FakeRepo:
    """Each branch's head, each commit's recipe and each patch's text by its path; ``reads`` lists the commits whose
    recipe was read, in order, and ``patch_reads`` the paths of the patches read."""

    heads: dict[str, str]
    recipes: dict[str, Recipe]
    reads: list[str] = dataclasses.field(default_factory=list)
    patches: dict[str, str] = dataclasses.field(default_factory=dict)
    patch_reads: list[str] = dataclasses.field(default_factory=list)

    async def head(self, branch: str) -> str:
        return self.heads[branch]

    async def read_recipe(self, commit: str) -> Recipe:
        self.reads.append(commit)
        return self.recipes[commit]

    async def patch_text(self, commit: str, path: str) -> str:
        self.patch_reads.append(path)
        return self.patches[path]
