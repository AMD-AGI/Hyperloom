# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The specialist's worktree as tools on the session's MCP service: reset it to the branch head, check its change on
the CPU, and turn the change into a patch a test can carry.

The branch is the caller's token's, as for every specialist tool. The service reads the worktree where the specialist
left it and stores the patch in the session's blob store, so a test measures the bytes the worktree had when the patch
was taken, whatever the specialist edits afterwards.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from hyperloom.contracts.recipe import ComponentChange, RecipeDelta
from hyperloom.mcp.server import CallContext, InvalidParamsError, McpServer, ToolError
from hyperloom.common.outside_facts.component_layout import CHECKOUT_BASE, TREE_BASE
from hyperloom.frameworks.framework_registry import serves_model_package
from hyperloom.measure.compile import COMPONENT_LAYOUTS, UnsupportedComponentError, locate_source
from hyperloom.measure.user_tree import UserTreeError, session_tree
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.specialist.loom import check_loom_worktree
from hyperloom.specialist.precheck import CheckFailed, check_change, compile_change
from hyperloom.specialist.worktree import BranchWorktree, component_upstream

_T = TypeVar("_T")

#: The worktree of a branch; the runtime adds it before the branch's specialist first runs.
WorktreeFor = Callable[[str], BranchWorktree]

_NO_ARGUMENTS: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
_PATCH: dict[str, Any] = {
    "type": "object",
    "properties": {"component": {"type": "string", "minLength": 1, "description": "The component the change is to."}},
    "required": ["component"],
    "additionalProperties": False,
}


async def sync_to_head(repo: ExperimentRepo, branch: str, worktree: BranchWorktree) -> str:
    """Reset ``worktree`` to ``branch``'s head and return that head."""
    head = await repo.head(branch)
    await sync_to_commit(repo, head, worktree)
    return head


async def sync_to_commit(repo: ExperimentRepo, commit: str, worktree: BranchWorktree) -> tuple[str, ...]:
    """Reset ``worktree`` to ``commit``: the installed packages with its recipe's patches applied; returns the commits
    made in the worktree that the reset dropped."""
    recipe = await repo.read_recipe(commit)
    patches = [
        (await repo.patch_text(commit, patch.path)).encode()
        for component in recipe.components
        if worktree.holds(component.component)
        for patch in component.patches
    ]
    return await asyncio.to_thread(_holding, worktree, lambda: worktree.sync(commit, patches))


def _holding(worktree: BranchWorktree, work: Callable[[], _T]) -> _T:
    """``work`` run with ``worktree``'s lock held; taken in the worker thread, so a cancelled call cannot release it
    while its git is still running."""
    with worktree.lock:
        return work()


@dataclass(frozen=True)
class _Change:
    """A worktree's change to a component and the head it is against, read under one hold of its lock."""

    head: str | None
    patch: str


def register_worktree_tools(
    server: McpServer,
    *,
    repo: ExperimentRepo,
    worktrees: WorktreeFor,
) -> None:
    server.register(
        "worktree_sync",
        description=(
            "Reset your worktree to your branch's head, dropping uncommitted edits and the commits you made in it since "
            "the last reset (listed in dropped_commits; take their patch first to keep them); do it before each change."
        ),
        schema=_NO_ARGUMENTS,
        handler=_sync(repo, worktrees),
    )
    server.register(
        "worktree_check",
        description=(
            "Check a worktree on CPU: compile changed Python and import installed packages, or check a Loom package's "
            "model.json and deployment.json (only tunable capacities changed from the session's snapshot, every file "
            "they name in the package) and list declared presets and generator choices. Loom programs pass uncompiled: "
            "only a server test compiles them."
        ),
        schema=_PATCH,
        handler=_check(worktrees),
    )
    server.register(
        "worktree_patch",
        description=(
            "Store your worktree's change to one component, committed or not, as a patch; returns the delta and parent "
            "to test. A component new on your head gets the upstream commit its installed package was built from."
        ),
        schema=_PATCH,
        handler=_patch(repo, worktrees),
    )


def _sync(repo: ExperimentRepo, worktrees: WorktreeFor) -> Callable[[dict[str, Any], CallContext], Any]:
    async def handle(arguments: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        worktree = worktrees(ctx.principal.branch)
        head = await repo.head(ctx.principal.branch)
        dropped = await sync_to_commit(repo, head, worktree)
        return {"head": head, "worktree": str(worktree.path), "dropped_commits": list(dropped)}

    return handle


def _check(worktrees: WorktreeFor) -> Callable[[dict[str, Any], CallContext], Any]:
    async def handle(arguments: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        component = arguments["component"]
        worktree = worktrees(ctx.principal.branch)
        _require_held(worktree, component)
        layout = COMPONENT_LAYOUTS[component]
        if layout.source_base == CHECKOUT_BASE:
            raise ToolError(
                f"{component} is compiled from its checkout, not imported: submit_test builds your change before the "
                "test, and a change that does not compile ends the test as compile_error with the compiler's lines"
            )
        try:
            if layout.source_base == TREE_BASE:
                if serves_model_package(component):
                    facts = await asyncio.to_thread(
                        _holding, worktree, lambda: check_loom_worktree(worktree.path, session_tree().path)
                    )
                    return {"component": component, "loom": facts}
                compiled = await asyncio.to_thread(_holding, worktree, lambda: compile_change(worktree, component))
                return {"component": component, "compiled": compiled}
            package = locate_source(layout)
            compiled = await asyncio.to_thread(
                _holding, worktree, lambda: check_change(worktree, component, layout, package)
            )
        except (CheckFailed, UnsupportedComponentError, UserTreeError) as error:
            raise ToolError(str(error)) from error
        return {"component": component, "compiled": compiled, "imported": layout.import_name}

    return handle


def _require_held(worktree: BranchWorktree, component: str) -> None:
    """Refuse a component ``worktree`` holds no source of, naming those it holds."""
    if not worktree.holds(component):
        held = [name for name in COMPONENT_LAYOUTS if worktree.holds(name)]
        raise InvalidParamsError(f"your worktree holds no source of {component}; it holds {', '.join(held) or 'none'}")


def _patch(repo: ExperimentRepo, worktrees: WorktreeFor) -> Callable[[dict[str, Any], CallContext], Any]:
    async def handle(arguments: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        branch, component = ctx.principal.branch, arguments["component"]
        worktree = worktrees(branch)
        _require_held(worktree, component)
        head = await repo.head(branch)
        read = await asyncio.to_thread(_holding, worktree, lambda: _Change(worktree.head(), worktree.diff(component)))
        if read.head != head:
            raise ToolError(
                f"your branch is at {head} and your worktree at {read.head}; call worktree_sync and redo it"
            )
        if not read.patch:
            raise ToolError(f"your worktree has no change to {component}")
        ref = await repo.store_patch(component, read.patch)
        change = ComponentChange(component, add_patches=(ref,))
        taken: dict[str, Any] = {"parent_commit": head, "patch": ref.to_document()}
        if all(present.component != component for present in (await repo.read_recipe(head)).components):
            upstream = worktree.native_upstream(component) or await asyncio.to_thread(component_upstream, component)
            if upstream is None:
                taken["note"] = (
                    f"{component} is new on your head and its installed package names no commit it was built from: "
                    "set upstream_repo and upstream_ref in the delta to the repository and full commit it came from"
                )
            else:
                change = replace(change, upstream_repo=upstream.repo, upstream_ref=upstream.commit)
        return {**taken, "delta": RecipeDelta(components=(change,)).to_document()}

    return handle


__all__ = ["WorktreeFor", "register_worktree_tools", "sync_to_commit", "sync_to_head"]
